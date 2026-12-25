#!/usr/bin/env python3
"""Phase-91 probe A (owner-approved CPU-side diagnostic; host tensors only,
no torch.xpu tensor, no GPU kernel launched by torch; single process; the
closed sidecar libp10dit.so is a CPU library: oneDNN CPU engine + host SYCL
queue, verified by the Phase-91 CPU probe).

Question A: does p10_reset(S') -> upload -> forward -> p10_reset(S) -> upload
-> forward return IDENTICAL results to a clean full-S run (A1 clean full vs A3
after an S'=17020 round trip), for the SAME inputs (random x, full-res cos/sin
tables, valid seg/tvals)?  This isolates: does the lib accept a reduced S'
reset and then switch back to full S without state corruption (as the M3.1
sketch assumed)?
Also reports: A2 the S'=17020 forward timing/finite (for reference).

usage: python3 p91_probe_a.py [/tmp/xuan-xpu-p91]   (host tensors; ~11 s open, ~25 s/forward)
"""
import sys, os, time, json
import numpy as np, torch

R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p91"
sys.path.insert(0, R + "/work/xpu/phase11"); sys.path.insert(0, R + "/work/xpu/phase6")
import p6_layout as L
import importlib.util as u
spec = u.spec_from_file_location("p11", R + "/work/xpu/phase11/p11_run.py")
p11 = u.module_from_spec(spec); spec.loader.exec_module(p11)
from safetensors import safe_open

Ltext, latent_t, audio_t, lat_h, lat_w = 30, 37, 207, 48, 84
layout = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t)
S = layout.seq_len
assert S == 37740
ckpt = p11.CKPT
with safe_open(ckpt, framework="pt", device="cpu") as f:
    inv_freq = f.get_tensor("rope.inv_freq").float()
cs = L.rope_cos_sin(layout.position_ids, inv_freq)
cosf = cs[0].contiguous().numpy().astype(np.float32); sinf = cs[1].contiguous().numpy().astype(np.float32)
tcos, tsin = L.rope_cos_sin_text(Ltext, inv_freq)

gen = torch.Generator("cpu").manual_seed(4242)
x_full = (torch.randn((S, 5376), generator=gen, dtype=torch.float32) * 1.0).to(torch.bfloat16)
# deterministic audio/video rows for the projections
vrows_full = torch.randn((latent_t * (lat_h // 2) * (lat_w // 2), 96), generator=gen) * 1.0
arows = torch.randn((2 * audio_t, 32), generator=gen) * 1.0

def segs_full(lay, ts_value=0.5, M=2):
    """Mirror of the runner's mod_segments_for(ts) at a mid sigma, with the
    REAL time values: t_v = 1-ts, t_a = 1-time_shift_sigma(ts, 12, 3) and the
    cond rows; segments grouped by (t-row, tag).  (The hand-made all-zero
    tvals / zero text gave NaN in the earlier probe attempt.)"""
    t_v = 1.0 - ts_value
    t_a = 1.0 - L.time_shift_sigma(ts_value, 12.0, 3.0)
    seg_t = {"text": t_v, "video": t_v, "audio": t_a,
             "cond": max(t_v, 0.999), "cond_audio": max(t_a, 1.0),
             "ref_img": max(t_v, 0.999), "ref_audio": max(t_a, 1.0)}
    used = {t_v, t_a} | {seg_t[kind] for _, _, kind in lay.segments}
    unique_t = sorted(set(round(v, 6) for v in used))
    if len(unique_t) < M:
        unique_t = unique_t + [unique_t[-1]] * (M - len(unique_t))
    t_row = {v: i for i, v in enumerate(unique_t)}
    rows = []
    for a, b, kind in lay.segments:
        base = t_row[round(seg_t[kind], 6)] * 3
        if kind == "text":
            tags = [1] * (b - a)
            rs = 0
            for i in range(1, b - a + 1):
                if i == b - a or tags[i] != tags[rs]:
                    rows.append((a + rs, a + i, base + int(tags[rs])))
                    rs = i
        else:
            rows.append((a, b, base + p11.SEG_TAG[kind]))
    seg_np = np.asarray([v for r in rows for v in r], dtype=np.int32)
    tvals = np.asarray(unique_t, dtype=np.float32)
    return seg_np, tvals

_CACHE = {}
def _inputs(vb_va, ab_aa):
    # FIXED inputs: vrows_full / arows are the full-length arrays; the deterministic
    # embeddings must be computed from the SAME rows on every call (we pass the same
    # generator-seeded rows), not re-drawn each call.
    key = (vb_va, ab_aa)
    if key not in _CACHE:
        g = torch.Generator("cpu").manual_seed(99)
        _CACHE[key] = (torch.randn((vb_va, 96), generator=g), torch.randn((ab_aa, 32), generator=g))
    return _CACHE[key]


def do_forward(lib, lay, hl, wl, tvals_M=1, xrows=None, tag=""):
    seg_of = {k: (a, b) for a, b, k in lay.segments}
    ta, tb = seg_of["text"]; aa, ab = seg_of["audio"]; va, vb = seg_of["video"]
    if xrows is None:
        xrows = x_full[:lay.seq_len]
    print(f'[{tag}] mem_mib={[round(x/2**20,1) for x in lib.mem_info()]}', flush=True)
    cs_l = L.rope_cos_sin(lay.position_ids, inv_freq) if lay is not layout else (torch.from_numpy(cosf), torch.from_numpy(sinf))
    c_l = cs_l[0].contiguous().numpy().astype(np.float32); s_l = cs_l[1].contiguous().numpy().astype(np.float32)
    x = torch.zeros((lay.seq_len, 5376), dtype=torch.bfloat16)
    _vr, _ar = _inputs(vb - va, ab - aa)
    ve, _ = lib.embed(0, _vr, torch.bfloat16)
    ae, _ = lib.embed(1, _ar, torch.bfloat16)
    x[ta:tb] = TEXT_EMB[0]
    x[aa:ab] = ae
    x[va:vb] = ve
    seg_np, tvals = segs_full(lay, 0.5, max(2, tvals_M))
    assert len(c_l) == lay.seq_len and len(s_l) == lay.seq_len
    t0 = time.time(); lib.upload(x, seg_np, len(tvals), tvals, c_l, s_l); tu = time.time() - t0
    t0 = time.time()
    v, a, mblk, mfin, mattn, mkv, mmlp = lib.forward(list(range(va, vb)), list(range(aa, ab)))  # global row indices (same as the runner)
    tf = time.time() - t0
    print(f"[{tag}] S={lay.seq_len} upload {tu*1000:.1f} ms forward {tf:.2f} s blk={mblk:.0f} attn={mattn:.0f} kv={mkv:.0f} mlp={mmlp:.0f} "
          f"v_finite={bool(torch.isfinite(v).all())} a_finite={bool(torch.isfinite(a).all())} "
          f"v_rms={float(v.float().pow(2).mean().sqrt()):.6f} a_rms={float(a.pow(2).mean().sqrt()):.6f} "
          f"v_nonfinite_n={int((~torch.isfinite(v)).sum())}/{v.numel()} a_nonfinite_n={int((~torch.isfinite(a)).sum())}/{a.numel()} "
          f"v_row_rms_min={float(v.float().pow(2).mean(1).sqrt().min()):.6f} v_row_rms_max={float(v.float().pow(2).mean(1).sqrt().max()):.6f}", flush=True)
    return v, a

def cmp(va, va2, aa_, aa2, name):
    def rel(x, y):
        x = x.float(); y = y.float()
        return ((x - y).pow(2).sum().sqrt() / x.pow(2).sum().sqrt().clamp_min(1e-30)).item()
    out = {"video_relL2": rel(va, va2), "audio_relL2": rel(aa_, aa2),
           "video_bit_equal": bool(torch.equal(va, va2)), "audio_bit_equal": bool(torch.equal(aa_, aa2)),
           "video_maxabs": float((va.float() - va2.float()).abs().max()), "audio_maxabs": float((aa_ - aa2).abs().max())}
    print(f"[{name}] video relL2={out['video_relL2']:.3e} bit_equal={out['video_bit_equal']} maxabs={out['video_maxabs']:.3e} | "
          f"audio relL2={out['audio_relL2']:.3e} bit_equal={out['audio_bit_equal']} maxabs={out['audio_maxabs']:.3e}", flush=True)
    return out

lib = p11.P10Lib(R + "/build/libp10dit.so")
t0 = time.time(); lib.open(ckpt, 50, True); print(f"open {time.time()-t0:.2f} s", flush=True)
lib.text_rope(tcos.contiguous().numpy().astype(np.float32), tsin.contiguous().numpy().astype(np.float32))
te = torch.randn((Ltext, 5120), dtype=torch.bfloat16) * 1.0
text_emb, ms = lib.embed(2, te, torch.bfloat16)
TEXT_EMB = [text_emb]
print(f"text refiner {ms:.1f} ms", flush=True)

res = {}
# A1: clean full-S
lib.reset(S, 2, 0)
v1, a1 = do_forward(lib, layout, lat_h, lat_w, 1, tag="A1 clean full-S")
# A1b: repeat clean full-S (determinism baseline for the same process/handle)
lib.reset(S, 2, 0)
v1b, a1b = do_forward(lib, layout, lat_h, lat_w, 1, tag="A1b clean full-S again")
res["A1_vs_A1b"] = cmp(v1, v1b, a1, a1b, "A1 vs A1b (same handle, repeated reset/forward)")
# A2: reduced 2/3 grid (S'=17020)
lay_low = L.PackedLayout(Ltext, latent_t, 32, 56, audio_t)
assert lay_low.seq_len == 17020
lib.reset(lay_low.seq_len, 2, 0)
v2, a2 = do_forward(lib, lay_low, 32, 56, 1, xrows=x_full[:lay_low.seq_len], tag="A2 S'=17020")
# A3: switch back to full S in the SAME handle (the sketch's step-2 switch-back)
lib.reset(S, 2, 0)
v3, a3 = do_forward(lib, layout, lat_h, lat_w, 1, tag="A3 full-S after S' switch-back")
res["A1_vs_A3"] = cmp(v1, v3, a1, a3, "A1 clean full vs A3 full after S' round-trip")
res["A1_vs_A2"] = None
lib.lib.p10_close(lib.h)
out = {"probe": "A_reset_card_parity", "S": S, "low_S": 17020, "comparisons": res}
print(json.dumps(out, indent=1))
json.dump(out, open(R + "/runs/probe_a_reset_card_parity.json", "w"), indent=1)
print("PROBE-A DONE", flush=True)
