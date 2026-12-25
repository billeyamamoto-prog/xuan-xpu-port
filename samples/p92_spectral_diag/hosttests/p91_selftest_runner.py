#!/usr/bin/env python3
"""Phase-91 (item 410): CPU-only self-test of the p91 spectral runner.

Runs on B70 with the owner venv python (torch on CPU — NO model load, NO
P10Lib, NO libp10dit.so call, NO torch.xpu tensor: zero GPU kernels).
A tiny synthetic cell (latent 4x8, 2 latent frames, L=6, audio_t=3) with a
mock P10Lib exercises the VERBATIM spectral functions sliced out of
work/xpu/phase11/p11_run.py (model_step / model_step_spectral /
model_step_auto / mod_segments_for / spectral_for / 2b state builder):
  * P11_SPECTRAL default off; --spectral off|on|speed choices;
  * off: spectral_states empty, one lib.reset(S), full-res uploads, no print;
  * on: steps 0-1 at the reduced PackedLayout S', lib.reset(S') then back to
    S at step 2, upsample output has the full-res shape, finite; the audio
    path equals the full-res model_step audio output (bit-equal);
  * speed: steps 0-2 at 1/2 grid, step 3 full;
  * fail-closed: a forward raising inside a spectral step -> fallback line
    printed, the step runs the full-res model_step, output finite;
  * real-cell arithmetic: on grid 32x56 -> S'=17020; speed 24x42 -> S'=9768.
usage: python3 p91_selftest_runner.py [/tmp/xuan-xpu-p91]
"""
import sys, os, types, math, hashlib, difflib, importlib.util

R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p91"
RUNNER = R + "/work/xpu/phase11/p11_run.py"
sys.path.insert(0, R + "/work/xpu/phase11")
sys.path.insert(0, R + "/work/xpu/phase6")
import numpy as np
import torch
import p6_layout as L

BODY = open(RUNNER).read()
_i = BODY.index("    def mod_segments_for(sigma_v, lay=None):")
_j = BODY.index("        return unique_t, segs\n", _i) + len("        return unique_t, segs\n")
MOD_SEG_SRC = "if True:\n" + BODY[_i:_j]
_i = BODY.index("    def model_step(x_v_c, x_a_c, sigma_v):")
_j = BODY.index('    t0 = time.time()\n    if args.sampler == "euler":', _i)
STEP_SRC = BODY[_i:_j]
assert "def model_step_spectral" in STEP_SRC and "def model_step_auto" in STEP_SRC
assert "def model_step(" in STEP_SRC

_p8spec = importlib.util.spec_from_file_location("p8_helpers_selftest", R + "/work/xpu/phase8/p8_run.py")
_p8 = importlib.util.module_from_spec(_p8spec); _p8spec.loader.exec_module(_p8)


class MockLib:
    def __init__(self, fail_on_call=None):
        self.calls = []; self.reset_s = []; self.upload_cos = []
        self.fail_on_call = fail_on_call
    def reset(self, S, M, chunk_rows=0):
        self.reset_s.append(int(S))
    def embed(self, kind, rows, out_dtype=torch.bfloat16):
        n = rows.shape[0]
        return torch.zeros((n, 5376), dtype=out_dtype), 1.0
    def upload(self, x, seg, M, tvals, cosf, sinf):
        self.calls.append(("upload", int(x.shape[0])))
        # x rows == number of rows the seg table covers: seg entries are [a,b,kind] triples,
        # so the covered row count is max(b) over the triples (seg.max()+1 only for 1-row segs).
        assert x.shape[0] == int(seg.reshape(-1, 3)[:, 1].max()) and x.shape[0] == len(cosf) == len(sinf), (x.shape[0], int(seg.reshape(-1, 3)[:, 1].max()), len(cosf))
        assert x.shape[0] == int(x.shape[0]) and x.dtype == torch.bfloat16 and x.is_contiguous()
        self.upload_cos.append(int(len(cosf)))
    def forward(self, vid_rows, aud_rows):
        self.calls.append(("forward", len(vid_rows)))
        if self.fail_on_call is not None and self.fail_on_call == len(self.calls):
            raise RuntimeError("synthetic forward failure (self-test only)")
        vo = torch.full((len(vid_rows), 96), 0.5, dtype=torch.float32)
        ao = torch.full((len(aud_rows), 32), 0.25, dtype=torch.float32)
        return vo, ao, 1.0, 0.1, 0.5, 0.2, 0.2


def run_cell(mode, fail_call=None, steps=4):
    Ltext, latent_t, audio_t, lat_h, lat_w = 6, 2, 3, 6, 12
    HIDDEN = 5376
    SHIFT_V, SHIFT_A = 12.0, 3.0
    VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP = 0.999, 1.0
    SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "cond_audio": 2, "ref_img": 0, "ref_audio": 2}
    audio_scale = SHIFT_V / SHIFT_A
    torch.manual_seed(0)
    text_emb = torch.randn((Ltext, HIDDEN), dtype=torch.bfloat16)
    text_tags = torch.ones(Ltext, dtype=torch.int64)
    M_FIXED = 2
    layout = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t)
    S = layout.seq_len
    inv_freq = torch.arange(16, dtype=torch.float32) * 0.01
    cs = L.rope_cos_sin(layout.position_ids, inv_freq)
    cosf = cs[0].contiguous().numpy().astype(np.float32)
    sinf = cs[1].contiguous().numpy().astype(np.float32)
    spectral_states = {}
    if mode != "off":
        _plan = {"on": [(0, 2, 2.0 / 3.0)], "speed": [(0, 3, 0.5)]}[mode]
        for (s0, s1, f) in _plan:
            hl = max(2, int(lat_h * f) // 2 * 2)
            wl = max(2, int(lat_w * f) // 2 * 2)
            lay = L.PackedLayout(Ltext, latent_t, hl, wl, audio_t)
            cs_l = L.rope_cos_sin(lay.position_ids, inv_freq)
            seg_l = {k: (a, b) for a, b, k in lay.segments}
            spectral_states[s1] = {"steps": (s0, s1), "S": lay.seq_len, "layout": lay,
                "cosf": cs_l[0].contiguous().numpy().astype(np.float32),
                "sinf": cs_l[1].contiguous().numpy().astype(np.float32),
                "ta": seg_l["text"][0], "tb": seg_l["text"][1],
                "aa": seg_l["audio"][0], "ab": seg_l["audio"][1],
                "va": seg_l["video"][0], "vb": seg_l["video"][1], "hl": hl, "wl": wl}
    cur_reset = {"S": None}
    seg_of = {k: (a, b) for a, b, k in layout.segments}
    ta, tb = seg_of["text"]; aa, ab = seg_of["audio"]; va, vb = seg_of["video"]
    lib = MockLib(fail_call)
    timings = {k: [] for k in ("forward_ms", "final_ms", "embed_ms", "attn_ms", "kv_ms", "mlp_ms", "upload_ms")}
    prints = []
    args = types.SimpleNamespace(spectral=mode, chunk=0)
    ns = dict(globals())
    ns.update(dict(lib=lib, timings=timings, args=args, M_FIXED=M_FIXED, layout=layout, S=S,
                   latent_t=latent_t, audio_t=audio_t, lat_h=lat_h, lat_w=lat_w, Ltext=Ltext,
                   text_emb=text_emb, text_tags=text_tags, inv_freq=inv_freq, cosf=cosf, sinf=sinf,
                   spectral_states=spectral_states, cur_reset=cur_reset, seg_of=seg_of,
                   ta=ta, tb=tb, aa=aa, ab=ab, va=va, vb=vb, HIDDEN=HIDDEN, SHIFT_V=SHIFT_V,
                   SHIFT_A=SHIFT_A, VISUAL_COND_TIMESTEP=VISUAL_COND_TIMESTEP,
                   AUDIO_COND_TIMESTEP=AUDIO_COND_TIMESTEP, SEG_TAG=SEG_TAG, audio_scale=audio_scale,
                   patchify_video=_p8.patchify_video, unpatchify_video=_p8.unpatchify_video,
                   pack_audio=_p8.pack_audio, unpack_audio=_p8.unpack_audio, L=L, np=np,
                   torch=torch, time=__import__("time"), math=math,
                   print=lambda *a, **k: prints.append(" ".join(str(x) for x in a))))
    # runner helper functions (verbatim): spectral_for lives inside the runner body
    exec('''
def spectral_for(si):
    for st in spectral_states.values():
        if st["steps"][0] <= si < st["steps"][1]:
            return st
    return None
''', ns)
    exec(MOD_SEG_SRC, ns)

    def embed_packed(vid_lat, aud_lat):
        vrows = _p8.patchify_video(vid_lat).contiguous().numpy()
        arows = _p8.pack_audio(aud_lat).contiguous().numpy()
        ve, msv = lib.embed(0, torch.from_numpy(vrows), torch.bfloat16)
        ae, msa = lib.embed(1, torch.from_numpy(arows), torch.bfloat16)
        x = torch.empty((S, HIDDEN), dtype=torch.bfloat16)
        x[ta:tb] = text_emb
        x[aa:ab] = ae
        x[va:vb] = ve
        return x, msv + msa
    ns["embed_packed"] = embed_packed
    exec("if True:\n" + "\n".join(("    " + ln) if ln.strip() else ln for ln in STEP_SRC.split("\n")), ns)
    lib.reset(S, M_FIXED, 0)
    cur_reset["S"] = S
    old_denoised_v = None; old_denoised_a = None; old_sigma_down = None
    t_fn = lambda s: -math.log(max(s, 1e-30))
    phi1 = lambda t: math.expm1(t) / t if abs(t) > 1e-12 else 1.0
    phi2 = lambda t: (phi1(t) - 1.0) / t if abs(t) > 1e-12 else 0.5
    sig = _p8.simple_scheduler_sigmas(steps, SHIFT_V)
    gen = torch.Generator("cpu").manual_seed(4242)
    x_v = torch.randn((1, 24, latent_t, lat_h, lat_w), generator=gen, dtype=torch.float32)
    x_a = torch.randn((1, 32, 2, audio_t), generator=gen, dtype=torch.float32)
    step_out = []
    for i in range(steps):
        sigma, sigma_next = float(sig[i]), float(sig[i + 1])
        mv, ma = ns["model_step_auto"](x_v, x_a, sigma, i)
        step_out.append((mv.clone(), ma.clone()))
        den_v = x_v - sigma * mv
        den_a = x_a - sigma * ma
        if old_denoised_v is None or sigma_next == 0.0:
            dv_d = (x_v - den_v) / sigma
            da_d = (x_a - den_a) / sigma
            x_v = x_v + dv_d * (sigma_next - sigma)
            x_a = x_a + da_d * (sigma_next - sigma)
        else:
            t = t_fn(sigma); t_old = t_fn(old_sigma_down); t_next = t_fn(sigma_next); t_prev = t_fn(float(sig[i - 1]))
            h = t_next - t
            c2 = (t_prev - t_old) / h
            p1 = phi1(-h); p2 = phi2(-h)
            b1 = p1 - p2 / c2 if abs(c2) > 1e-12 else 0.0
            b2 = p2 / c2 if abs(c2) > 1e-12 else 0.0
            x_v = math.exp(-h) * x_v + h * (b1 * den_v + b2 * old_denoised_v)
            x_a = math.exp(-h) * x_a + h * (b1 * den_a + b2 * old_denoised_a)
        old_denoised_v, old_denoised_a = den_v, den_a
        old_sigma_down = sigma_next
    return dict(mode=mode, S=S, x_v=x_v, x_a=x_a, lib=lib, prints=prints, ns=ns,
                spectral_states=spectral_states, cur_reset=cur_reset, step_out=step_out)


FAILS = []
def chk(name, cond, detail=""):
    print(("  OK   " if cond else "  FAIL ") + name + ((" = " + detail) if detail else ""))
    if not cond:
        FAILS.append(name)

print("== static (reconciled runner text; no execution of the GPU path) ==")
chk("P11_SPECTRAL default off literal", 'os.environ.get("P11_SPECTRAL", "off")' in BODY)
chk("spectral_mode = args.spectral or env", 'spectral_mode = args.spectral or os.environ.get("P11_SPECTRAL", "off").lower()' in BODY)
chk("--spectral choices None/off/on/speed", 'ap.add_argument("--spectral", default=None, choices=[None, "off", "on", "speed"]' in BODY)
base = open(R + "/work/xpu/phase11/p11_run.py.p90.orig").read()
chk("p90 base backup md5 a0e85412", hashlib.md5(base.encode()).hexdigest() == "a0e85412d35e126956aa902782c81e97")
diff = list(difflib.unified_diff(base.splitlines(True), BODY.splitlines(True), n=0))
adds = [l for l in diff if l.startswith("+") and not l.startswith("+++")]
dels = [l for l in diff if l.startswith("-") and not l.startswith("---")]
chk("diff removed lines = 5 (2 dispatch + 3 mod_segments_for lines: def signature + 2 layout->lay)", len(dels) == 5, str(len(dels)))
chk("the 2 dispatch lines are the only model_step call-site change",
    sum("model_step_auto(x_v, x_a, sigma, i)" in l for l in adds) == 2 and
    sum("model_step(x_v, x_a, sigma)" in l and "def " not in l for l in dels) == 2)
chk("full-res model_step definition still present", "    def model_step(x_v_c, x_a_c, sigma_v):\n" in BODY)
chk("fail-closed except clause + full-res fallback call present",
    "except Exception as e:   # fail-closed: full-res step instead" in BODY)
chk("bilinear upsample both directions out-of-place align_corners=False",
    BODY.count('mode="bilinear"') == 2 and BODY.count("align_corners=False") == 2)
chk("p90 VAE default toggles retained (3 default ON + timers OFF)",
    BODY.count('os.environ.get("P11_VAE_STREAM_MUX", "1") != "0"') == 1 and
    BODY.count('os.environ.get("P11_VAE_ASYNC_IO", "1") != "0"') == 1 and
    BODY.count('os.environ.get("P11_VAE_AUDIO_THREAD", "1") != "0"') == 1 and
    BODY.count('os.environ.get("P11_VAE_TIMERS") == "1"') == 1)
chk("P87.1 binding + fail-closed literals intact",
    BODY.count("_on_chunk = _on_chunk_finalize") == 1 and
    "stream mux: DISABLED (fail-closed" in BODY and "stream_mux_fell_back" in BODY)
chk("runner does not read P11_ATTN_MICRO (lib default micro1)", "P11_ATTN_MICRO" not in BODY)
chk("AST parse ok", bool(__import__("ast").parse(BODY)))

print("== CPU self-test (tiny synthetic cell, mock P10Lib; torch CPU only, no XPU tensor) ==")
r0 = run_cell("off")
chk("off: spectral_states empty", r0["spectral_states"] == {})
chk("off: one lib.reset(S)", r0["lib"].reset_s == [r0["S"]], str(r0["lib"].reset_s))
chk("off: all uploads full S (cos len == S)", r0["lib"].upload_cos == [r0["S"]] * 4, str(r0["lib"].upload_cos))
chk("off: 4 full-res forwards", [c[1] for c in r0["lib"].calls if c[0] == "forward"] == [r0["S"] - 6 - 6] * 4)
chk("off: no spectral print", not any("spectral mode=" in p for p in r0["prints"]))
on = run_cell("on")
lowS = on["spectral_states"][2]["S"]
chk("on: state steps 0-1, S' < S", on["spectral_states"][2]["steps"] == (0, 2) and lowS < on["S"], f"S'={lowS} S={on['S']}")
nlow = [c[1] for c in on["lib"].calls if c[0] == "forward"]
chk("on: fwd calls steps 0-1 reduced S', steps 2-3 full S",
    nlow == [lowS - 6 - 6, lowS - 6 - 6, on["S"] - 6 - 6, on["S"] - 6 - 6], str(nlow))
chk("on: lib.reset sequence [S, S', S]", on["lib"].reset_s == [on["S"], lowS, on["S"]], str(on["lib"].reset_s))
chk("on: cur_reset ends at full S", on["cur_reset"]["S"] == on["S"])
chk("on: output full-res shape & finite",
    tuple(on["x_v"].shape) == (1, 24, 2, 6, 12) and bool(torch.isfinite(on["x_v"]).all()) and bool(torch.isfinite(on["x_a"]).all()))
chk("on: no fail-closed fallback line", not any("spectral step failed" in p for p in on["prints"]))
# audio path: audio velocity of the spectral step == the full-res step's audio velocity (bit-equal)
a_on = on["step_out"][0][1]
a_off = r0["step_out"][0][1]
chk("on: audio velocity of spectral step 0 bit-equal to full-res step 0", torch.equal(a_on, a_off))
chk("on: audio latents after 4 steps bit-equal to full-res audio latents (audio path untouched)", torch.equal(on["x_a"], r0["x_a"]))
sp = run_cell("speed")
lowS_s = sp["spectral_states"][3]["S"]
nlow_s = [c[1] for c in sp["lib"].calls if c[0] == "forward"]
chk("speed: fwd calls steps 0-2 reduced S', step 3 full S",
    nlow_s == [lowS_s - 6 - 6] * 3 + [sp["S"] - 6 - 6], str(nlow_s))
chk("speed: S' < on S' < S", sp["spectral_states"][3]["S"] < lowS < sp["S"])
chk("speed: cur_reset ends at full S", sp["cur_reset"]["S"] == sp["S"])
fb = run_cell("on", fail_call=2)   # 2nd upload->forward = 2nd spectral step
chk("fail-closed: fallback line printed", any("spectral step failed" in p for p in fb["prints"]), str(fb["prints"][-2:]))
nfb = [c[1] for c in fb["lib"].calls if c[0] == "forward"]
chk("fail-closed: fallback step ran a full-res forward", nfb.count(fb["S"] - 6 - 6) == 3, str(nfb))
chk("fail-closed: finite output + cur_reset ends at full S",
    bool(torch.isfinite(fb["x_v"]).all()) and fb["cur_reset"]["S"] == fb["S"])

lat_h, lat_w = 48, 84
for name, f in (("on", 2.0 / 3.0), ("speed", 0.5)):
    hl = max(2, int(lat_h * f) // 2 * 2); wl = max(2, int(lat_w * f) // 2 * 2)
    chk(f"real cell {name}: grid {hl}x{wl}", (hl, wl) == ((32, 56) if name == "on" else (24, 42)))
    lay = L.PackedLayout(30, 37, hl, wl, 207)
    chk(f"real cell {name}: S'={lay.seq_len}", lay.seq_len == (17020 if name == "on" else 9768))
full = L.PackedLayout(30, 37, 48, 84, 207)
chk("real cell full: S=37740", full.seq_len == 37740)

print()
print("SELFTEST-RUNNER: " + ("PASS" if not FAILS else "FAIL: " + ", ".join(FAILS)))
sys.exit(0 if not FAILS else 1)
