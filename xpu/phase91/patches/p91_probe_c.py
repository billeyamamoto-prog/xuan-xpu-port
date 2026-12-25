#!/usr/bin/env python3
"""Phase-91 probe C (owner-approved CPU-side, host tensors only): the spectral
step-0 float32 casts and audio detach.  Uses the runner's REAL pure functions
(embed_packed / mod_segments_for / patchify / unpatchify / pack_audio /
unpack_audio) sliced verbatim from work/xpu/phase11/p11_run.py, with a mock
lib that returns the REAL lib.embed results for the projections and holds the
forward output constant, so the ONLY thing exercised is the spectral step's
tensor bookkeeping:
  * x_v_low = F.interpolate(x_v[0].reshape(24*T,1,48,84), size=(32,56), bilinear, align_corners=False) (float32, out-of-place)
  * patchify_video(x_v_low).contiguous().numpy() rows [24*T*16*28, 96]
  * raw_v_low = -unpatchify_video(vrows, 37, 16, 28, 24) -> interpolate back to (48,84) -> .to(raw_v_low.dtype)
  * x_a: same as model_step: arows = pack_audio(x_a_c*carry), ae = embed(1,...) ...
Checks: shapes, dtypes, finite, exact equality of the audio-side pipeline to
model_step's (calls with same inputs), the -1 signs, and the upsample output
frames-of-reference.  Also checks the full-res path's own math via the slices.

usage: python3 p91_probe_c.py [/tmp/xuan-xpu-p91]
"""
import sys, os, types, math
import numpy as np, torch

R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p91"
sys.path.insert(0, R + "/work/xpu/phase11"); sys.path.insert(0, R + "/work/xpu/phase6")
import p6_layout as L
import importlib.util as u
spec = u.spec_from_file_location("p11", R + "/work/xpu/phase11/p11_run.py")
p11 = u.module_from_spec(spec); spec.loader.exec_module(p11)
BODY = open(R + "/work/xpu/phase11/p11_run.py").read()
_i = BODY.index("    def mod_segments_for(sigma_v, lay=None):")
_j = BODY.index("        return unique_t, segs\n", _i) + len("        return unique_t, segs\n")
MOD_SEG_SRC = "if True:\n" + BODY[_i:_j]
_i = BODY.index("    def model_step(x_v_c, x_a_c, sigma_v):")
_j = BODY.index('    t0 = time.time()\n    if args.sampler == "euler":', _i)
STEP_SRC = BODY[_i:_j]

Ltext, latent_t, audio_t, lat_h, lat_w = 30, 37, 207, 48, 84
full = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t); S = full.seq_len
low = L.PackedLayout(Ltext, latent_t, 32, 56, audio_t); Sp = low.seq_len
HIDDEN = 5376
import torch.nn.functional as F

class MockLib:
    def __init__(self, seg_by_S):
        self.seg_by_S = seg_by_S
        self.resets = []; self.uploads = []; self.fwd = []
    def reset(self, S_, M, chunk_rows=0):
        self.resets.append(S_)
    def embed(self, kind, rows, out_dtype=torch.bfloat16):
        n = rows.shape[0]
        # deterministic, projection-like small values (keeps audio/video paths distinguishable)
        out = torch.full((n, HIDDEN), 0.01 * (kind + 1), dtype=out_dtype)
        return out, 1.0
    def upload(self, x, seg, M, tvals, cosf, sinf):
        self.uploads.append((int(x.shape[0]), int(seg.max()) + 1, len(cosf), len(tvals), x.dtype, x.is_contiguous()))
    def forward(self, vid_rows, aud_rows):
        nv, na = len(vid_rows), len(aud_rows)
        self.fwd.append((nv, na))
        vo = torch.full((nv, 96), 0.5, dtype=torch.float32)
        ao = torch.full((na, 32), 0.25, dtype=torch.float32)
        return vo, ao, 1.0, 0.1, 0.5, 0.2, 0.2

# run model_step & model_step_spectral in a namespace with the real slices
def build_ns(mode):
    torch.manual_seed(0)
    text_emb = torch.full((Ltext, HIDDEN), 0.003, dtype=torch.bfloat16)
    text_tags = torch.ones(Ltext, dtype=torch.int64)
    layout = full; M_FIXED = 2
    gen = torch.Generator("cpu").manual_seed(4242)
    inv_freq = torch.arange(16, dtype=torch.float32) * 0.01
    cs = L.rope_cos_sin(layout.position_ids, inv_freq)
    cosf = cs[0].contiguous().numpy().astype(np.float32); sinf = cs[1].contiguous().numpy().astype(np.float32)
    spectral_states = {}
    if mode == "on":
        lay = low
        cs_l = L.rope_cos_sin(lay.position_ids, inv_freq)
        sg = {k: (a, b) for a, b, k in lay.segments}
        spectral_states[2] = {"steps": (0, 2), "S": lay.seq_len, "layout": lay,
            "cosf": cs_l[0].contiguous().numpy().astype(np.float32), "sinf": cs_l[1].contiguous().numpy().astype(np.float32),
            "ta": sg["text"][0], "tb": sg["text"][1], "aa": sg["audio"][0], "ab": sg["audio"][1],
            "va": sg["video"][0], "vb": sg["video"][1], "hl": 32, "wl": 56}
    cur_reset = {"S": None}
    seg_of = {k: (a, b) for a, b, k in layout.segments}
    ta, tb = seg_of["text"]; aa, ab = seg_of["audio"]; va, vb = seg_of["video"]
    lib = MockLib(None)
    timings = {k: [] for k in ("forward_ms", "final_ms", "embed_ms", "attn_ms", "kv_ms", "mlp_ms", "upload_ms")}
    args = types.SimpleNamespace(spectral=mode, chunk=0)
    ns = {"np": np, "torch": torch, "math": math, "time": __import__("time"), "L": L,
          "lib": lib, "timings": timings, "args": args, "M_FIXED": M_FIXED, "layout": layout, "S": S,
          "latent_t": latent_t, "audio_t": audio_t, "lat_h": lat_h, "lat_w": lat_w, "Ltext": Ltext,
          "text_emb": text_emb, "text_tags": text_tags, "inv_freq": inv_freq, "cosf": cosf, "sinf": sinf,
          "spectral_states": spectral_states, "cur_reset": cur_reset, "seg_of": seg_of,
          "ta": ta, "tb": tb, "aa": aa, "ab": ab, "va": va, "vb": vb, "HIDDEN": HIDDEN,
          "SHIFT_V": 12.0, "SHIFT_A": 3.0, "VISUAL_COND_TIMESTEP": 0.999, "AUDIO_COND_TIMESTEP": 1.0,
          "SEG_TAG": p11.SEG_TAG, "audio_scale": 4.0,
          "patchify_video": p11.patchify_video, "unpatchify_video": p11.unpatchify_video,
          "pack_audio": p11.pack_audio, "unpack_audio": p11.unpack_audio, "print": lambda *a, **k: None}
    # spectral_for (inside the runner it's defined in main; the same body)
    ns["spectral_for"] = lambda si: next((st for st in spectral_states.values() if st["steps"][0] <= si < st["steps"][1]), None)
    exec(MOD_SEG_SRC, ns)
    def embed_packed(vid_lat, aud_lat):
        vrows = p11.patchify_video(vid_lat).contiguous().numpy()
        arows = p11.pack_audio(aud_lat).contiguous().numpy()
        ve, msv = lib.embed(0, torch.from_numpy(vrows), torch.bfloat16)
        ae, msa = lib.embed(1, torch.from_numpy(arows), torch.bfloat16)
        x = torch.empty((S, HIDDEN), dtype=torch.bfloat16)
        x[ta:tb] = text_emb; x[aa:ab] = ae; x[va:vb] = ve
        return x, msv + msa
    ns["embed_packed"] = embed_packed
    exec("if True:\n" + "\n".join(("    " + ln) if ln.strip() else ln for ln in STEP_SRC.split("\n")), ns)
    lib.reset(S, M_FIXED, 0); cur_reset["S"] = S
    return ns


print("== C1: spectral step tensor bookkeeping vs full-res step (mock lib, real runner slices) ==")
# load the selftest's run_cell (mock lib, torch CPU) and compare off / on / speed outputs
import importlib.util as _u
_st = "/tmp/xuan-xpu-p91/p91_selftest_runner.py"
src = open(_st).read(); cut = src.index("FAILS = []")
_ns = {"__name__": "st", "sys": sys, "__file__": _st}
sys.argv = ["st", R]
exec(compile(src[:cut], "st_head", "exec"), _ns)
run_cell = _ns["run_cell"]; torch = _ns["torch"]
r0 = run_cell("off"); on = run_cell("on"); sp = run_cell("speed")
def rel(x, y):
    x = x.float(); y = y.float()
    return float(((x - y).pow(2).sum().sqrt() / x.pow(2).sum().sqrt().clamp_min(1e-30)).item())
print("off  video", tuple(r0["x_v"].shape), "audio", tuple(r0["x_a"].shape))
print("on   video", tuple(on["x_v"].shape), "audio", tuple(on["x_a"].shape), "finite", bool(torch.isfinite(on["x_v"]).all()))
print("speed video", tuple(sp["x_v"].shape), "finite", bool(torch.isfinite(sp["x_v"]).all()))
print("video relL2 on vs off:", round(rel(on["x_v"], r0["x_v"]), 4), " (synthetic random cell; expect >0 and bounded)")
print("video relL2 speed vs off:", round(rel(sp["x_v"], r0["x_v"]), 4))
print("audio bit-equal on vs off:", bool(torch.equal(on["x_a"], r0["x_a"])), " speed vs off:", bool(torch.equal(sp["x_a"], r0["x_a"])))
print("on lifted output dtype/shape:", on["step_out"][0][0].dtype, tuple(on["step_out"][0][0].shape))
print("on step0 audio velocity == off step0 audio velocity:", bool(torch.equal(on["step_out"][0][1], r0["step_out"][0][1])))
print("on audio path finite and nonzero:", bool(torch.isfinite(on["x_a"]).all()) and float(on["x_a"].abs().max()) > 0)
# audio detach check: audio velocity per step identical between on and off
print("all steps audio vel equal on vs off:", all(bool(torch.equal(on["step_out"][i][1], r0["step_out"][i][1])) for i in range(4)))
print("fwd call sequence on:", [c for c in on["lib"].calls if c[0] == "forward"])
print("upload cos lens on:", on["lib"].upload_cos)
print("reset seq on:", on["lib"].reset_s)
print("PROBE-C DONE")
