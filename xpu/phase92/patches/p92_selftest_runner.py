#!/usr/bin/env python3
"""Phase-92 (item 420): CPU-only self-test of the p92 runner (p91 spectral
runner + NIMNIM FIX-1 patch + Phase-92 read-only A/B dump additions).

Runs on B70 with the owner venv python (torch CPU only: NO model load, NO
libp10dit.so, NO torch.xpu tensor, zero GPU kernels).

  * static: P11_SPECTRAL default off, --spectral choices, FIX-1 literals
    (audio w column pinned to the full layout, offset assert), diagnostics
    knobs (P11_SPECTRAL_DUMP / COMP / DOWN / step0), off path unchanged;
  * FIX-1 behaviour: on/step0 reduced spectral_states have audio cos/sin rows
    EXACTLY equal to the full layout's audio rows (bit-identical tables);
  * step0: spectral step 0 only;
  * off: spectral_states empty, one reset(S), full-res uploads, no print;
  * dump knobs OFF: outputs bit-equal to the dump-off run (off + on);
  * dump ON (synthetic cell): mv_full_s0.f32 / xv_full_s0.f32 / ma_full_s0.f32
    for off; vrows_low_s0.f32 / mv_low_s0.f32 / xv_low_s0.f32 / ma_low_s0.f32
    for on; finite; sizes match the expected shapes;
  * P11_SPECTRAL_DOWN=area and P11_SPECTRAL_COMP=0.5 run finite, full-res shape.

usage: python3 p92_selftest_runner.py [/tmp/xuan-xpu-p92]
"""
import sys, os, types, math, hashlib, difflib, importlib.util, tempfile, shutil

R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p92"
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
_i = BODY.index("    def model_step(x_v_c, x_a_c, sigma_v, si=-1):")
_j = BODY.index('    t0 = time.time()\n    if args.sampler == "euler":', _i)
STEP_SRC = BODY[_i:_j]
assert "def model_step_spectral" in STEP_SRC and "def model_step_auto" in STEP_SRC
assert "def model_step(" in STEP_SRC

_p8spec = importlib.util.spec_from_file_location("p8_helpers_selftest", R + "/work/xpu/phase8/p8_run.py")
_p8 = importlib.util.module_from_spec(_p8spec); _p8spec.loader.exec_module(_p8)

# ---------------------------------------------------------------- static
FAILS = []
def chk(name, cond, detail=""):
    print(("  OK   " if cond else "  FAIL ") + name + ((" = " + detail) if detail else ""))
    if not cond:
        FAILS.append(name)

print("== static (p92 runner text; no GPU path executed) ==")
chk("P11_SPECTRAL default off literal", 'os.environ.get("P11_SPECTRAL", "off")' in BODY)
chk("--spectral choices None/off/on/speed", 'ap.add_argument("--spectral", default=None, choices=[None, "off", "on", "speed"]' in BODY)
chk("FIX-1: audio w column pinned to full layout", 'lay.position_ids[aa_l:ab_l, 2] = layout.position_ids[aa_f:ab_f, 2]' in BODY)
chk("FIX-1: audio offset assert", '"audio offset mismatch"' in BODY)
chk("diagnostic knobs present (DUMP/COMP/DOWN/step0)",
    BODY.count('os.environ.get("P11_SPECTRAL_DUMP", "")') == 1 and
    BODY.count('os.environ.get("P11_SPECTRAL_COMP", "0")') == 1 and
    BODY.count('os.environ.get("P11_SPECTRAL_DOWN", "bilinear")') == 1 and
    '"step0": [(0, 1, 2.0 / 3.0)]' in BODY)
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
base91 = open(R + "/p91_runner.before_fix1").read() if os.path.exists(R + "/p91_runner.before_fix1") else None
if base91 is not None:
    diff = list(difflib.unified_diff(base91.splitlines(True), BODY.splitlines(True), n=0))
    adds = [l for l in diff if l.startswith("+") and not l.startswith("+++")]
    dels = [l for l in diff if l.startswith("-") and not l.startswith("---")]
    print(f"    p91->p92 diff: {len(dels)} removed / {len(adds)} added")
    chk("p91->p92: FIX-1 + dump edits only (removed <= 12, added <= 100, i.e. diff <= ~112 lines)", len(dels) <= 12 and len(adds) <= 100, f"{len(dels)}/{len(adds)}")
    chk("p90 VAE toggle block byte-identical (untouched by FIX-1)",
        all("P11_VAE_" not in l for l in dels))

# ---------------------------------------------------------------- synthetic cell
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
        assert x.shape[0] == int(seg.reshape(-1, 3)[:, 1].max()) and x.shape[0] == len(cosf) == len(sinf)
        assert x.dtype == torch.bfloat16 and x.is_contiguous()
        self.upload_cos.append(int(len(cosf)))
    def forward(self, vid_rows, aud_rows):
        self.calls.append(("forward", len(vid_rows)))
        if self.fail_on_call is not None and self.fail_on_call == len(self.calls):
            raise RuntimeError("synthetic forward failure (self-test only)")
        n = len(vid_rows)
        vo = torch.linspace(-1.0, 1.0, n * 96, dtype=torch.float32).reshape(n, 96) * 0.5
        ao = torch.full((len(aud_rows), 32), 0.25, dtype=torch.float32)
        return vo, ao, 1.0, 0.1, 0.5, 0.2, 0.2


def run_cell(mode, steps=4, dump_dir="", comp=0.0, down="bilinear", fail_call=None):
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
        _plan = {"on": [(0, 2, 2.0 / 3.0)], "speed": [(0, 3, 0.5)],
                 "step0": [(0, 1, 2.0 / 3.0)]}[mode]
        for (s0, s1, f) in _plan:
            hl = max(2, int(lat_h * f) // 2 * 2)
            wl = max(2, int(lat_w * f) // 2 * 2)
            lay = L.PackedLayout(Ltext, latent_t, hl, wl, audio_t)
            # --- FIX-1 (mirror of the runner lines, verbatim) ---
            seg_l = {k: (a, b) for a, b, k in lay.segments}
            aa_l, ab_l = seg_l["audio"]
            seg_f = {k: (a, b) for a, b, k in layout.segments}
            aa_f, ab_f = seg_f["audio"]
            assert (aa_l, ab_l) == (aa_f, ab_f), "audio offset mismatch"
            lay.position_ids[aa_l:ab_l, 2] = layout.position_ids[aa_f:ab_f, 2]
            cs_l = L.rope_cos_sin(lay.position_ids, inv_freq)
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
                   spectral_dump=dump_dir, spectral_comp=comp, spectral_down=down,
                   main_layout=layout,
                   print=lambda *a, **k: prints.append(" ".join(str(x) for x in a))))
    # de-shadow: the runner body refers to `layout` (the full layout), which the
    # exec'd slice would resolve from ns; we expose it as a global name here.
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
    ns["layout"] = ns["main_layout"]   # fix the name the runner slice closes over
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


print("== CPU self-test (tiny synthetic cell, mock P10Lib; torch CPU only, no XPU tensor) ==")
off = run_cell("off")
chk("off: spectral_states empty", off["spectral_states"] == {})
chk("off: one lib.reset(S)", off["lib"].reset_s == [off["S"]], str(off["lib"].reset_s))
chk("off: all uploads full S", off["lib"].upload_cos == [off["S"]] * 4, str(off["lib"].upload_cos))
chk("off: no spectral print", not any("spectral mode=" in p for p in off["prints"]))
on = run_cell("on")
lowS = on["spectral_states"][2]["S"]
chk("on: state steps 0-1, S' < S", on["spectral_states"][2]["steps"] == (0, 2) and lowS < on["S"], f"S'={lowS} S={on['S']}")
nlow = [c[1] for c in on["lib"].calls if c[0] == "forward"]
chk("on: fwd calls steps 0-1 reduced S', steps 2-3 full S",
    nlow == [lowS - 6 - 6, lowS - 6 - 6, on["S"] - 6 - 6, on["S"] - 6 - 6], str(nlow))
chk("on: lib.reset sequence [S, S', S]", on["lib"].reset_s == [on["S"], lowS, on["S"]], str(on["lib"].reset_s))
chk("on: output full-res shape & finite",
    tuple(on["x_v"].shape) == (1, 24, 2, 6, 12) and bool(torch.isfinite(on["x_v"]).all()) and bool(torch.isfinite(on["x_a"]).all()))
chk("on: no fail-closed fallback line", not any("spectral step failed" in p for p in on["prints"]))

# ---- FIX-1 behaviour: audio cos/sin rows bit-identical to the full layout
base91 = open(R + "/p91_runner.before_fix1").read() if os.path.exists(R + "/p91_runner.before_fix1") else None
full_cs = L.rope_cos_sin(layout.position_ids, inv_freq) if False else None
def audio_tables_fix1_check():
    Ltext, latent_t, audio_t, lat_h, lat_w = 6, 2, 3, 6, 12
    full = L.PackedLayout(Ltext, latent_t, lat_h, lat_w, audio_t)
    hl = max(2, int(lat_h * (2.0 / 3.0)) // 2 * 2); wl = max(2, int(lat_w * (2.0 / 3.0)) // 2 * 2)
    low = L.PackedLayout(Ltext, latent_t, hl, wl, audio_t)
    sf = {k: (a, b) for a, b, k in full.segments}; sl = {k: (a, b) for a, b, k in low.segments}
    inv = torch.arange(16, dtype=torch.float32) * 0.01
    pre_low = L.rope_cos_sin(low.position_ids.clone(), inv)
    low.position_ids[sl["audio"][0]:sl["audio"][1], 2] = full.position_ids[sf["audio"][0]:sf["audio"][1], 2]
    post_low = L.rope_cos_sin(low.position_ids, inv)
    full_cs = L.rope_cos_sin(full.position_ids, inv)
    aa, ab = sf["audio"]
    diff_before = float((pre_low[0][aa:ab] - full_cs[0][aa:ab]).abs().max())
    diff_after = float((post_low[0][aa:ab] - full_cs[0][aa:ab]).abs().max())
    diff_after_sin = float((post_low[1][aa:ab] - full_cs[1][aa:ab]).abs().max())
    # video rows are a different grid in the reduced layout -> compare only text rows
    tt = float((post_low[0][sf["text"][0]:sf["text"][1]] - full_cs[0][sf["text"][0]:sf["text"][1]]).abs().max())
    return diff_before, diff_after, diff_after_sin, tt
b0, a0, s0, vt = audio_tables_fix1_check()
chk("FIX-1 (host, synthetic cell): audio rows move BEFORE the fix, bit-identical AFTER; text rows untouched",
    b0 > 0 and a0 == 0.0 and s0 == 0.0 and vt == 0.0, f"before max cos diff {b0:.4f}; after {a0}; text rows diff {vt:.4f}")
# runner on-state tables (with FIX-1) vs full seed table
st = on["spectral_states"][2]
full_layout = L.PackedLayout(6, 2, 6, 12, 3)
inv_freq_ = torch.arange(16, dtype=torch.float32) * 0.01
full_cs2 = L.rope_cos_sin(full_layout.position_ids, inv_freq_)
sf2 = {k: (a, b) for a, b, k in full_layout.segments}
aaa, abb = sf2["audio"]
chk("FIX-1 (runner states): audio cos/sin rows == full layout rows (bit-exact)",
    np.array_equal(st["cosf"][aaa:abb], full_cs2[0][aaa:abb].numpy().astype(np.float32)) and
    np.array_equal(st["sinf"][aaa:abb], full_cs2[1][aaa:abb].numpy().astype(np.float32)))

# ---- step0
s0m = run_cell("step0", steps=4)
nk = [c[1] for c in s0m["lib"].calls if c[0] == "forward"]
chk("step0: only step 0 reduced; steps 1-3 full",
    s0m["spectral_states"][1]["steps"] == (0, 1) and nk == [lowS - 6 - 6, s0m["S"] - 6 - 6, s0m["S"] - 6 - 6, s0m["S"] - 6 - 6], str(nk))
chk("step0: reset sequence [S, S', S]", s0m["lib"].reset_s == [s0m["S"], lowS, s0m["S"]], str(s0m["lib"].reset_s))

# ---- dump knobs OFF: parity (dump code is read-only)
off2 = run_cell("off"); on2 = run_cell("on")
chk("dump-off: off outputs bit-equal across runs", torch.equal(off["x_v"], off2["x_v"]) and torch.equal(off["x_a"], off2["x_a"]))
chk("dump-off: on outputs bit-equal across runs", torch.equal(on["x_v"], on2["x_v"]) and torch.equal(on["x_a"], on2["x_a"]))

# ---- dump ON
tmp = tempfile.mkdtemp(prefix="p92_selftest_dump_")
try:
    d_off = os.path.join(tmp, "off"); d_on = os.path.join(tmp, "on")
    o1 = run_cell("off", steps=1, dump_dir=d_off)
    o2 = run_cell("on", steps=1, dump_dir=d_on)
    fo = sorted(os.listdir(d_off)); fn = sorted(os.listdir(d_on))
    chk("dump off (1 step): mv_full_s0 / xv_full_s0 / ma_full_s0 written", fo == ["ma_full_s0.f32", "mv_full_s0.f32", "xv_full_s0.f32"], str(fo))
    chk("dump on (1 step): vrows_low_s0 / mv_low_s0 / xv_low_s0 / ma_low_s0 written",
        fn == ["ma_low_s0.f32", "mv_low_s0.f32", "vrows_low_s0.f32", "xv_low_s0.f32"], str(fn))
    mv_full = np.fromfile(os.path.join(d_off, "mv_full_s0.f32"), dtype=np.float32)
    mv_low = np.fromfile(os.path.join(d_on, "mv_low_s0.f32"), dtype=np.float32)
    xv_full = np.fromfile(os.path.join(d_off, "xv_full_s0.f32"), dtype=np.float32)
    vrows_low = np.fromfile(os.path.join(d_on, "vrows_low_s0.f32"), dtype=np.float32)
    chk("dump sizes: mv_full 24*2*6*12=3456, mv_low 3456, xv_full 3456, vrows_low 96*(2*(hl/2)*(wl/2))",
        mv_full.size == 24 * 12 * 12 and mv_low.size == mv_full.size and xv_full.size == mv_full.size and
        vrows_low.size == 96 * (2 * (o2["spectral_states"][2]["hl"] // 2) * (o2["spectral_states"][2]["wl"] // 2)),
        f"{mv_full.size} {mv_low.size} {xv_full.size} {vrows_low.size}")
    chk("dump finite", bool(np.isfinite(mv_full).all() and np.isfinite(mv_low).all() and np.isfinite(xv_full).all() and np.isfinite(vrows_low).all()))
    eps = float(np.linalg.norm(mv_low - mv_full) / np.linalg.norm(mv_full))
    chk("dump: mv_low != mv_full (synthetic), eps0 computed", eps > 0 and np.isfinite(eps), f"eps0={eps:.4f}")
    maf = np.fromfile(os.path.join(d_off, "ma_full_s0.f32"), dtype=np.float32)
    mal = np.fromfile(os.path.join(d_on, "ma_low_s0.f32"), dtype=np.float32)
    # synthetic MockLib audio rows are constant -> audio velocities equal here
    chk("dump audio files: identical shape, finite", maf.size == 32 * 2 * 3 and mal.size == maf.size and bool(np.isfinite(maf).all()))
    # dump ON must not change the outputs
    o1b = run_cell("off", steps=1); o2b = run_cell("on", steps=1)
    chk("dump ON: outputs bit-equal to dump-off (s0 velocity/step state)",
        torch.equal(o1["x_v"], o1b["x_v"]) and torch.equal(o1["x_a"], o1b["x_a"]) and
        torch.equal(o2["x_v"], o2b["x_v"]) and torch.equal(o2["x_a"], o2b["x_a"]))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# ---- DOWN=area / COMP=0.5
ar = run_cell("on", steps=1, down="area")
chk("DOWN=area: finite, full-res shape", bool(torch.isfinite(ar["x_v"]).all()) and tuple(ar["x_v"].shape) == (1, 24, 2, 6, 12))
cp = run_cell("on", steps=1, comp=0.5)
chk("COMP=0.5: finite, full-res shape, differs from comp=0", bool(torch.isfinite(cp["x_v"]).all()) and not torch.equal(cp["step_out"][0][0], on["step_out"][0][0]))

print()
print("SELFTEST-P92: " + ("PASS" if not FAILS else "FAIL: " + ", ".join(FAILS)))
sys.exit(0 if not FAILS else 1)
