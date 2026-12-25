#!/usr/bin/env python3
"""Phase 3: extract block-0 tensors from the real checkpoint and compute torch/fp32
references for the AdaLN path and the full single-block forward (S=64 and S=1024).
Driven by the owner's .venv-xpu python (read-only); outputs go to /tmp/xuan-xpu-p3/real.
"""
import os, sys, struct, json, struct as _s
import numpy as np
import torch
import torch.nn.functional as F

OUT = os.environ.get("P3_DIR", "/tmp/xuan-xpu-p3/real")
os.makedirs(OUT, exist_ok=True)
P = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
S = int(os.environ.get("P3_S", "64"))
SEED = 20261221

with open(P, "rb") as f:
    n = _s.unpack("<Q", f.read(8))[0]
    HDR = json.loads(f.read(n))
    BASE = 8 + n

def raw(name):
    h = HDR[name]; o = h["data_offsets"]
    with open(P, "rb") as f:
        f.seek(BASE + o[0]); return f.read(o[1] - o[0])

def read(name):
    h = HDR[name]; b = raw(name)
    dt = {"I8": torch.int8, "F32": torch.float32, "BF16": torch.uint16, "F16": torch.float16, "U8": torch.uint8}[h["dtype"]]
    if h["dtype"] == "BF16":
        return torch.frombuffer(bytearray(b), dtype=torch.uint16).view(torch.bfloat16).reshape(h["shape"])
    return torch.frombuffer(bytearray(b), dtype=dt).reshape(h["shape"])

def wf(name, arr):
    arr = np.ascontiguousarray(arr)
    arr.tofile(os.path.join(OUT, name))

# ---------------- rotations ----------------
hh = torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], dtype=torch.float32)
H256 = hh.clone()
while H256.shape[0] < 256: H256 = torch.kron(H256, hh)
H256n = H256 / 16.0
H64 = hh.clone()
while H64.shape[0] < 64: H64 = torch.kron(H64, hh)
H64n = H64 / 8.0

def rot_rows(W, Hn):
    # W [N,K] -> rotate each row in K-groups: W @ H^T (H symmetric) per group
    G = Hn.shape[0]
    return (W.reshape(W.shape[0], -1, G) @ Hn.T).reshape(W.shape)

def convrot_rows(x, Hn):
    # x [M,K] fp32 -> x @ H per G-group
    G = Hn.shape[0]
    return (x.reshape(x.shape[0], -1, G) @ Hn).reshape(x.shape)

# ---------------- weights ----------------
HIDDEN, HEADS, DIM, FFN = 5376, 56, 128, 14336
INNER = HEADS * DIM
EPS = 1e-5

def deq(name):
    w = read(f"blocks.0.{name}.weight").float()
    s = read(f"blocks.0.{name}.weight_scale").float().reshape(-1)
    return w * s[:, None]  # [N, K] fp32 dequantised (unrotated basis)

wqkv = deq("attn.qkv_proj").float(); wo = deq("attn.out_proj").float()
wfc1 = deq("mlp.fc1").float(); wfc2 = deq("mlp.fc2").float()
adic = HDR["blocks.0.adaln_proj.linear.weight"]
print("adaln proj:", adic["dtype"], adic["shape"])
adaln_w = read("blocks.0.adaln_proj.linear.weight").float()        # [96768, 8] f16
adaln_b = read("blocks.0.adaln_proj.linear.bias").float()          # [96768]
n1 = read("blocks.0.norm1.weight").float(); n2 = read("blocks.0.norm2.weight").float()
qn = read("blocks.0.attn.q_norm.weight").float(); kn = read("blocks.0.attn.k_norm.weight").float()
ttable = read("adaln_t_table").float()                              # [1025, 8]
inv = read("rope.inv_freq").float()                                 # [16]

# ---------------- activations: unique_t (2 rows), x bf16 [S, HIDDEN] ----------------
g = torch.Generator().manual_seed(SEED)
t_vals = torch.tensor([0.37, 0.83], dtype=torch.float32)           # two unique timesteps
x = (torch.randn((S, HIDDEN), generator=g, dtype=torch.float32) * 0.6).to(torch.bfloat16)
# mod segments: rows [0, S/2) -> mod_row 0 (t=0.37, video tag 0); [S/2, S) -> mod_row 3 (t=0.83 video)
# plus a text-like prefix for variety when S>=64: rows [0,8) -> mod_row 1 (t=0.37, text tag 1)
seg = [(0, 8, 1), (8, S // 2, 0), (S // 2, S, 3)]
seg = [s for s in seg if s[0] < s[1]]
# rope: positions [S,3] f64 realistic-ish: t=index, h=index%8, w=(index//8)%8
pos = torch.zeros((S, 3), dtype=torch.float64)
idx = torch.arange(S, dtype=torch.float64)
pos[:, 0] = (idx * 0.07)
pos[:, 1] = (idx % 8) - 3.5
pos[:, 2] = ((idx // 8) % 8) - 3.5
per_axis = pos.float().unsqueeze(-1) * inv.view(1, 1, -1)          # [S,3,16]
t_f, h_f, w_f = per_axis.unbind(dim=1)
half = torch.cat((t_f, h_f, w_f), dim=-1)                           # [S,48]
cos = torch.cos(half).float(); sin = torch.sin(half).float()        # [S,48]

# ---------------- reference: curve-form AdaLN (ComfyUI model.py convention) ----------------
def curve_temb(tv):
    # tv [M] fp32 in [0,1] -> interpolate rows of adaln_t_table (grid of 1025 rows)
    pos = tv.clamp(0.0, 1.0) * (ttable.shape[0] - 1)
    i0 = pos.floor().long().clamp(max=ttable.shape[0] - 2)
    frac = (pos - i0.float()).unsqueeze(1)
    return torch.lerp(ttable[i0], ttable[i0 + 1], frac)             # [M, 8]

t_emb = curve_temb(t_vals)                                          # [2, 8]
# fp32 reference AdaLN: (no silu: curve form replaces the time embedder)
def ref_adaln_raw(t_emb, adaln_w, adaln_b):
    return F.linear(t_emb, adaln_w, adaln_b)                       # [M, 96768]
raw_ref = ref_adaln_raw(t_emb, adaln_w, adaln_b)                   # [2, 96768]
# ComfyUI: x = linear(t_emb) -> view(M*modalities, expand*hidden) -> chunk(6, dim=-1)
# => for row (m*3+tag): chunk j = raw_view[m*3+tag, j*hidden:(j+1)*hidden]
raw_view = raw_ref.reshape(t_emb.shape[0] * 3, 6 * HIDDEN)
mod = {}
for mi, tv in enumerate(t_vals.tolist()):
    for tag in range(3):
        r = raw_view[mi * 3 + tag]
        mod[(mi, tag)] = torch.stack([r[j * HIDDEN:(j + 1) * HIDDEN] for j in range(6)])  # [6, HIDDEN]
# leave some shift_msa unmodulated to test the 'no mod' path: for segment (0,8) mod_row1 row1 has mod
no_mod_rows = []

# ---------------- reference: full fp32 block forward ----------------
def ref_block(x, seg, cos, sin):
    xf = x.float()
    def modv(key, idx):
        return mod[key][idx]  # [HIDDEN]
    def mod_scale_shift(h, shift_idx, scale_idx):
        # h [S,H]; for rows in segments map (mi,tag) from mod_row.
        # norm1 uses (shift_msa, scale_msa) = chunks (0,1); norm2 uses (shift_mlp, scale_mlp) = (3,4).
        out = h.clone()
        for a, b, r in seg:
            mi, tag = r // 3, r % 3
            shift, scale = modv((mi, tag), shift_idx), modv((mi, tag), scale_idx)
            out[a:b] = h[a:b] * (1.0 + scale) + shift
        return out
    # Segments with text tag (tag 1) would use mods of the same time but tag1; we encode tag in mod_row.
    # norm1
    h1 = F.rms_norm(xf, (HIDDEN,), weight=n1, eps=EPS)
    h1 = mod_scale_shift(h1, 0, 1)
    qkv = h1 @ wqkv.T                                            # fp32
    # q,k norm + split-half rope (rot_dim=96, half=48)
    q, k, v = qkv.split(INNER, dim=1)
    q = q.view(S, HEADS, DIM); k = k.view(S, HEADS, DIM); v = v.view(S, HEADS, DIM)
    def rmsrope(t, w):
        r = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + EPS) * w
        out = r.clone()
        a = r[..., :48]; b = r[..., 48:96]
        out[..., :48] = a * cos[:, None, :] - b * sin[:, None, :]
        out[..., 48:96] = a * sin[:, None, :] + b * cos[:, None, :]
        return out
    q = rmsrope(q, qn); k = rmsrope(k, kn)
    att = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                                          v.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1).reshape(S, INNER)
    delta = att @ wo.T
    x = x + delta * torch.stack([modv((r // 3, r % 3), 2) for _, _, r in seg for _ in range(b - a)]) if False else x
    # gate_msa per segment
    for a, b, r in seg:
        xf[a:b] = xf[a:b] + delta[a:b] * modv((r // 3, r % 3), 2)
    h2 = F.rms_norm(xf, (HIDDEN,), weight=n2, eps=EPS)
    h2 = mod_scale_shift(h2, 3, 4)
    y = h2 @ wfc1.T
    gg, uu = y.chunk(2, dim=1)
    sw = F.silu(gg) * uu
    delta2 = sw @ wfc2.T
    for a, b, r in seg:
        xf[a:b] = xf[a:b] + delta2[a:b] * modv((r // 3, r % 3), 5)
    return xf

# fp32 reference: note gate/shift/scale of the segments use the ref adaln (fp32 math)
out_ref_f32 = ref_block(x, seg, cos, sin)
# dump reference and inputs
wf("b0_x.bf16", x.view(torch.uint16).numpy())
wf("b0_seg.i32", np.array(seg, dtype=np.int32))
wf("b0_tvals.f32", t_vals.numpy())
wf("b0_ttable.f32", ttable.numpy())  # [1025, 8]
wf("b0_adaln_w.f32", adaln_w.numpy()); wf("b0_adaln_b.f32", adaln_b.numpy())
wf("b0_adaln_w.f16", read("blocks.0.adaln_proj.linear.weight").view(torch.uint16).numpy())
wf("b0_adaln_b.f16", read("blocks.0.adaln_proj.linear.bias").view(torch.uint16).numpy())
wf("b0_cos.f32", cos.numpy()); wf("b0_sin.f32", sin.numpy())
wf("b0_norm1.bf16", n1.to(torch.bfloat16).view(torch.uint16).numpy())
wf("b0_norm2.bf16", n2.to(torch.bfloat16).view(torch.uint16).numpy())
wf("b0_qnorm.bf16", qn.to(torch.bfloat16).view(torch.uint16).numpy())
wf("b0_knorm.bf16", kn.to(torch.bfloat16).view(torch.uint16).numpy())
wf("b0_ref_out.f32", out_ref_f32.numpy())
for nm, W in (("wqkv", wqkv), ("wo", wo), ("wfc1", wfc1), ("wfc2", wfc2)):
    wf(f"b0_{nm}_deq.f32", W.numpy())  # fp32 dequantised (unrotated basis) for reference & GPU fp32 path
# ConvRot-weight variants (rotate dequantised weights, rowwise int8 quant)
def w_convrot_i8(W, Hn):
    Wr = rot_rows(W, Hn)
    s = Wr.abs().amax(1, keepdim=True) / 127.0
    q = torch.round(Wr / s).clamp(-127, 127).to(torch.int8)
    return q, s.reshape(-1)
for nm, W in (("wqkv", wqkv), ("wo", wo), ("wfc1", wfc1), ("wfc2", wfc2)):
    q, s = w_convrot_i8(W, H256n)
    wf(f"b0_{nm}_rot.i8", q.numpy()); wf(f"b0_{nm}_rot_ws.f32", s.numpy())
# unrotated int8 quant (for comparing plain path)
for nm, W in (("wqkv", wqkv), ("wo", wo), ("wfc1", wfc1), ("wfc2", wfc2)):
    s = W.abs().amax(1, keepdim=True) / 127.0
    q = torch.round(W / s).clamp(-127, 127).to(torch.int8)
    wf(f"b0_{nm}_plain.i8", q.numpy()); wf(f"b0_{nm}_plain_ws.f32", s.reshape(-1).numpy())
print("ref_out absmax", out_ref_f32.abs().max().item(), "seg", seg)
