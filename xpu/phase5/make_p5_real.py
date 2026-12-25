#!/usr/bin/env python3
"""Phase 5: build the inputs and torch fp32 references for the multi-layer DiT
forward + final layer (real pruned INT8 checkpoint).  Driven by the owner's
.venv-xpu python (read-only; torch 2.15.0+xpu).  Outputs go to $P5_DIR.

  P5_DIR=/tmp/xuan-xpu-p5/real64   P5_S=64   P5_NLAYERS=50 -> x, seg, tvals,
        cos/sin, ref_layer{L}.f32 (L=0..2 and 49), ref_final_{video,audio}.f32
  P5_DIR=/tmp/xuan-xpu-p5/real1024 P5_S=1024 P5_NLAYERS=3  same but fewer layers

Data layout (same shape conventions as phase 3 make_p3_real.py):
  x bf16 [S, 5376] random (std 0.6, seed 20261221)
  segments (start, stop, mod_row): (0,8,1) text@t0 | (8,S/2,0) video@t0 |
            (S/2,S,5) audio@t1   (mod_row = t_row*3 + tag; tag 0=video,1=text,2=audio)
  t_vals = [0.37, 0.83]  (M=2 unique timesteps)
  cos/sin [S,48] from the phase-3 synthetic positions (rope.inv_freq)
Reference (fp32 torch, per layer): RMSNorm fp32 + mod (shift/scale from the
per-layer F16 adaln GEMV done in fp32) -> fp32 matmul -> QK RMSNorm + split-half
RoPE (rot_dim 96) -> fp32 SDPA -> fp32 out_proj + gate_msa -> norm2 -> fc1 ->
silu*up -> fc2 + gate_mlp.  The same fp32 math is used on the checkpoint's
dequantised weights (int8 * weight_scale, unrotated basis), as phase 3 did.
The per-layer adaln tables are derived from the same curve-form interpolation
as the XPU path (adaln_t_table lerp, no silu).
"""
import os, sys, json, struct as _s, time
import numpy as np
import torch
import torch.nn.functional as F

OUT = os.environ.get("P5_DIR", "/tmp/xuan-xpu-p5/real64")
os.makedirs(OUT, exist_ok=True)
P = os.environ.get("P5_CKPT", "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors")
S = int(os.environ.get("P5_S", "64"))
NLAYERS = int(os.environ.get("P5_NLAYERS", "50"))
N_REF = int(os.environ.get("P5_N_REF", "50"))   # how many layers to actually run (fp32 ref)
SEED = 20261221
HIDDEN, HEADS, DIM, FFN = 5376, 56, 128, 14336
INNER = HEADS * DIM
EPS = 1e-5

with open(P, "rb") as f:
    n = _s.unpack("<Q", f.read(8))[0]
    HDR = json.loads(f.read(n))
    BASE = 8 + n
DATA = None
def raw(name):
    h = HDR[name]; o = h["data_offsets"]
    with open(P, "rb") as f:
        f.seek(BASE + o[0]); return f.read(o[1] - o[0])

_dt = {"I8": torch.int8, "F32": torch.float32, "BF16": torch.uint16, "F16": torch.float16, "U8": torch.uint8}
def read(name):
    h = HDR[name]; b = raw(name)
    if h["dtype"] == "BF16":
        return torch.frombuffer(bytearray(b), dtype=torch.uint16).view(torch.bfloat16).reshape(h["shape"])
    return torch.frombuffer(bytearray(b), dtype=_dt[h["dtype"]]).reshape(h["shape"])

def wf(name, arr):
    arr = np.ascontiguousarray(arr)
    arr.tofile(os.path.join(OUT, name))

print("dtype/shape adaln:", HDR["blocks.0.adaln_proj.linear.weight"]["dtype"], HDR["blocks.0.adaln_proj.linear.weight"]["shape"])

# ---------------- inputs ----------------
g = torch.Generator().manual_seed(SEED)
t_vals = torch.tensor([0.37, 0.83], dtype=torch.float32)
x = (torch.randn((S, HIDDEN), generator=g, dtype=torch.float32) * 0.6).to(torch.bfloat16)
seg = [(0, 8, 1), (8, S // 2, 0), (S // 2, S, 5)]
seg = [s for s in seg if s[0] < s[1]]
pos = torch.zeros((S, 3), dtype=torch.float64)
idx = torch.arange(S, dtype=torch.float64)
pos[:, 0] = (idx * 0.07)
pos[:, 1] = (idx % 8) - 3.5
pos[:, 2] = ((idx // 8) % 8) - 3.5
inv = read("rope.inv_freq").float()
per_axis = pos.float().unsqueeze(-1) * inv.view(1, 1, -1)
t_f, h_f, w_f = per_axis.unbind(dim=1)
half = torch.cat((t_f, h_f, w_f), dim=-1)
cos = torch.cos(half).float(); sin = torch.sin(half).float()
ttable = read("adaln_t_table").float()

with open(os.path.join(OUT, "meta.txt"), "w") as f:
    f.write(f"{S} {len(t_vals)} {len(seg)}\n")
wf("x.bf16", x.view(torch.uint16).numpy())
wf("seg.i32", np.array(seg, dtype=np.int32))
wf("tvals.f32", t_vals.numpy())
wf("ttable.f32", ttable.numpy())
wf("cos.f32", cos.numpy()); wf("sin.f32", sin.numpy())

def curve_temb(tv):
    pos = tv.clamp(0.0, 1.0) * (ttable.shape[0] - 1)
    i0 = pos.floor().long().clamp(max=ttable.shape[0] - 2)
    frac = (pos - i0.float()).unsqueeze(1)
    return torch.lerp(ttable[i0], ttable[i0 + 1], frac)
t_emb = curve_temb(t_vals)  # [M, 8]

# ---------------- reference helpers ----------------
def rmsnorm_f32(xf, w):
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w

def rmsrope(t, w):
    r = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + EPS) * w
    out = r.clone()
    a = r[..., :48]; b = r[..., 48:96]
    out[..., :48] = a * cos[:, None, :] - b * sin[:, None, :]
    out[..., 48:96] = a * sin[:, None, :] + b * cos[:, None, :]
    return out

seg_list = seg

def mod_apply(h, shift, scale):
    out = h.clone()
    for a, b, r in seg_list:
        out[a:b] = h[a:b] * (1.0 + scale[r]) + shift[r]
    return out

def gate_add(xf, other, gate):
    for a, b, r in seg_list:
        xf[a:b] = xf[a:b] + other[a:b] * gate[r]
    return xf

t0 = time.time()
xf = x.float()
for L in range(N_REF):
    p = f"blocks.{L}."
    aw = read(p + "adaln_proj.linear.weight").float()
    ab = read(p + "adaln_proj.linear.bias").float()
    raw_out = F.linear(t_emb, aw, ab).reshape(t_emb.shape[0] * 3, 6 * HIDDEN)
    chunks = raw_out.chunk(6, dim=-1)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = chunks
    n1 = read(p + "norm1.weight").float(); n2 = read(p + "norm2.weight").float()
    qn = read(p + "attn.q_norm.weight").float(); kn = read(p + "attn.k_norm.weight").float()
    def deq(nm):
        w = read(p + nm + ".weight").float()
        s = read(p + nm + ".weight_scale").float().reshape(-1)
        return w * s[:, None]
    wqkv = deq("attn.qkv_proj"); wo = deq("attn.out_proj"); wfc1 = deq("mlp.fc1"); wfc2 = deq("mlp.fc2")
    x_in_bf16 = xf.to(torch.bfloat16)
    h = rmsnorm_f32(xf, n1)
    h = mod_apply(h, shift_msa, scale_msa)
    qkv = h @ wqkv.T
    q, k, v = qkv.split(INNER, dim=1)
    q = q.view(S, HEADS, DIM); k = k.view(S, HEADS, DIM); v = v.view(S, HEADS, DIM)
    q = rmsrope(q, qn); k = rmsrope(k, kn)
    att = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                                          v.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1).reshape(S, INNER)
    delta = att @ wo.T
    xf = gate_add(xf, delta, gate_msa)
    h2 = rmsnorm_f32(xf, n2)
    h2 = mod_apply(h2, shift_mlp, scale_mlp)
    y = h2 @ wfc1.T
    gg, uu = y.chunk(2, dim=1)
    sw = F.silu(gg) * uu
    delta2 = sw @ wfc2.T
    xf = gate_add(xf, delta2, gate_mlp)
    if L in (0, 1, 2, NLAYERS - 1):
        wf(f"ref_layer{L}.f32", xf.numpy())
        print(f"[ref] layer {L} done t={time.time()-t0:.1f}s", flush=True)
    if os.environ.get("P5_LAYER_DUMPS") == "1":
        # per-layer isolated parity: bf16 input of this layer + fp32 output
        wf(f"ref_in{L}.bf16", x_in_bf16.view(torch.uint16).numpy())
        wf(f"ref_layer{L}.f32", xf.numpy())
print(f"[ref] {N_REF} layers fp32 done in {time.time()-t0:.1f}s; xf absmax={xf.abs().max().item():.4f} finite={bool(torch.isfinite(xf).all())}")

# ---------------- final layer reference ----------------
vid_rows = []; aud_rows = []
if N_REF >= NLAYERS:
    fnorm = read("final_layer.norm.weight").float()
    faw = read("final_layer.adaln_proj.linear.weight").float()
    fab = read("final_layer.adaln_proj.linear.bias").float()
    vw = read("final_layer.video_out.weight").float(); vb = read("final_layer.video_out.bias").float()
    aw2 = read("final_layer.audio_out.weight").float(); ab2 = read("final_layer.audio_out.bias").float()
    # final adaln: [M, 2*hidden] = [shift | scale] indexed by unique-t row (t_row)
    fraw = F.linear(t_emb, faw, fab)  # [M, 10752]
    fraw = fraw.reshape(t_emb.shape[0], 2 * HIDDEN)
    vid_rows = []; aud_rows = []
    for a, b, r in seg_list:
        trow = r // 3
        if r % 3 == 0: vid_rows += [(j, trow) for j in range(a, b)]
        elif r % 3 == 2: aud_rows += [(j, trow) for j in range(a, b)]
    def final_mod_f32(rows):
        out = []
        for j, trow in rows:
            xv = xf[j]
            nrm = xv * torch.rsqrt(xv.pow(2).mean() + EPS) * fnorm
            shift = fraw[trow, :HIDDEN]; scale = fraw[trow, HIDDEN:]
            out.append(nrm * (1.0 + scale) + shift)
        return torch.stack(out) if out else torch.zeros((0, HIDDEN))
    def final_mod_bf16(rows):
        # exact bf16 intermediate (ComfyUI FinalLayer._modulate / xuan final_modulate_to_f32_kernel)
        out = []
        for j, trow in rows:
            xv = xf[j]
            nrm = (xv * torch.rsqrt(xv.pow(2).mean() + EPS) * fnorm)
            nrmb = nrm.to(torch.bfloat16).float()
            scb = (1.0 + fraw[trow, HIDDEN:]).to(torch.bfloat16).float()
            shb = fraw[trow, :HIDDEN].to(torch.bfloat16).float()
            prod = (nrmb * scb).to(torch.bfloat16).float()
            out.append((prod + shb).to(torch.bfloat16).float())
        return torch.stack(out) if out else torch.zeros((0, HIDDEN))
    if vid_rows:
        hv = final_mod_f32(vid_rows)
        wf("ref_final_video.f32", (hv @ vw.T + vb).numpy())
        hvb = final_mod_bf16(vid_rows)
        wf("ref_final_video_bf16mod.f32", (hvb @ vw.T + vb).numpy())
        wf("out_final_video.f32", np.zeros(len(vid_rows) * 96, dtype=np.float32))  # placeholder for XPU
    if aud_rows:
        ha = final_mod_f32(aud_rows)
        wf("ref_final_audio.f32", (ha @ aw2.T + ab2).numpy())
        hab = final_mod_bf16(aud_rows)
        wf("ref_final_audio_bf16mod.f32", (hab @ aw2.T + ab2).numpy())
    print(f"[ref] final: video rows {len(vid_rows)} audio rows {len(aud_rows)}")
    # standalone final-layer input: random bf16 x (not through the layers)
x2 = (torch.randn((S, HIDDEN), generator=g, dtype=torch.float32) * 0.6).to(torch.bfloat16)
wf("final_x.bf16", x2.view(torch.uint16).numpy())
xf = x2.float()
def final_mod_rows(rows, fnorm, fraw, bf16_emu):
    out = []
    for j, trow in rows:
        xv = xf[j]
        nrm = xv * torch.rsqrt(xv.pow(2).mean() + EPS) * fnorm
        shift = fraw[trow, :HIDDEN]; scale = fraw[trow, HIDDEN:]
        if bf16_emu:
            nrmb = nrm.to(torch.bfloat16).float()
            scb = (1.0 + scale).to(torch.bfloat16).float()
            shb = shift.to(torch.bfloat16).float()
            prod = (nrmb * scb).to(torch.bfloat16).float()
            out.append((prod + shb).to(torch.bfloat16).float())
        else:
            out.append(nrm * (1.0 + scale) + shift)
    return torch.stack(out) if out else torch.zeros((0, HIDDEN))
if vid_rows:
    for bf in (False, True):
        hv = final_mod_rows(vid_rows, fnorm, fraw, bf)
        wf("ref_final_video.f32" if not bf else "ref_final_video_bf16mod.f32", (hv @ vw.T + vb).numpy())
if aud_rows:
    for bf in (False, True):
        ha = final_mod_rows(aud_rows, fnorm, fraw, bf)
        wf("ref_final_audio.f32" if not bf else "ref_final_audio_bf16mod.f32", (ha @ aw2.T + ab2).numpy())
print(f"[ref] final: video rows {len(vid_rows)} audio rows {len(aud_rows)}")
if vid_rows:
    hv = final_mod_rows(vid_rows, fnorm, fraw, False)
    wf("ref_standalone_video.f32", (hv @ vw.T + vb).numpy())
    hvb = final_mod_rows(vid_rows, fnorm, fraw, True)
    wf("ref_standalone_video_bf16mod.f32", (hvb @ vw.T + vb).numpy())
if aud_rows:
    ha = final_mod_rows(aud_rows, fnorm, fraw, False)
    wf("ref_standalone_audio.f32", (ha @ aw2.T + ab2).numpy())
    hab = final_mod_rows(aud_rows, fnorm, fraw, True)
    wf("ref_standalone_audio_bf16mod.f32", (hab @ aw2.T + ab2).numpy())
print("[ref] all done", flush=True)
