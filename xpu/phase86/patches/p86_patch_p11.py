#!/usr/bin/env python3
"""Phase-86 (item 360): apply the env-gated DECODE-INTERNAL profiling hooks to
the p86 tree's p11_run.py COPY (never the worktree original; never p84/p85).

Literal string replacements; every added span is guarded by `_prof_on`
(P86_VAE_DECODE_PROF=1, default OFF -> `PROF.enabled()` False -> only a few
`_t = None` / `if False` reads are added; no tensor/math/output change).

With the env unset: the only added code is `import p86_prof as PROF`
(no-op module: enabled() False), attribute lookups and `if False:` branches
-> validated path unchanged (bit-identical output; same validated default as
the p85 tree except for the p86 profiler import that is never armed).

usage: python3 p86_patch_p11.py <p11_run.py> [--check]
"""
import os
import sys

EDITS = []
DRY_RUN = bool(os.environ.get("P86_PATCH_DRY_RUN"))


def rep(old, new, count=1):
    EDITS.append((old, new, count))


# ---- 0. import the no-op profiler after the existing imports (global) ----
rep(
    'import numpy as np\nimport torch\n',
    'import numpy as np\nimport torch\n'
    '\n'
    '# ---- Phase-86 (item 360) env-gated DECODE-INTERNAL profiling; default OFF ----\n'
    'import p86_prof as PROF\n'
    'if PROF.enabled():\n'
    '    _p86_dir = os.path.dirname(os.path.abspath(__file__))\n'
    '    sys.path.insert(0, _p86_dir)\n'
    '    _impl = os.environ.get("P86_PROF_IMPL", os.path.join(_p86_dir, "p86_prof_impl.py"))\n'
    '    import importlib.util as _p86_ilu\n'
    '    _p86_spec = _p86_ilu.spec_from_file_location("p86_prof_impl", _impl)\n'
    '    _p86_impl = _p86_ilu.module_from_spec(_p86_spec)\n'
    '    _p86_spec.loader.exec_module(_p86_impl)\n'
    '    PROF.implementation = _p86_impl\n'
    '    _p86_impl.S["prof"] = _p86_impl.Prof()\n'
    '    _p86_impl.atexit.register(_p86_impl.atexit_dump)\n'
    '# ---------------------------------------------------------------------------\n',
)

# ---- 1. P86_VENDOR: optional vendor snapshot path (byte-identical copy in tree) ----
rep(
    'VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"\n',
    'VENDOR = os.environ.get("P86_VENDOR") or "/home/imbelliz/h3-intel/vendor/ComfyUI"\n',
)

# ---- 2. run_vae_stage prologue: declare profiler handles ----
rep(
    'def run_vae_stage(args, t_total0):\n'
    '    out_name = args.name or "xuan_xpu_p11"\n',
    'def run_vae_stage(args, t_total0):\n'
    '    out_name = args.name or "xuan_xpu_p11"\n'
    '    _prof_on = PROF.enabled()\n'
    '    _p86 = PROF.implementation if _prof_on else None\n'
    '    _pp = _p86.prof() if _prof_on else None\n'
    '    _pc = _p86._PC if _prof_on else None\n'
    '    if _prof_on:\n'
    '        _pp.ev("run_vae_stage_enter", t_ms=round((time.perf_counter() - t_total0) * 1e3, 3))\n',
)

# ---- 3. after comfy import: install vendor hooks ----
rep(
    '    import comfy.model_management as mm\n'
    '    _mark("t_comfy_import_s", t_total0)  # cumulative from t_total0: torch.load + comfy imports\n',
    '    import comfy.model_management as mm\n'
    '    _mark("t_comfy_import_s", t_total0)  # cumulative from t_total0: torch.load + comfy imports\n'
    '    if _prof_on:\n'
    '        _p86.install_vendor_hooks()\n'
    '        _p86.install_op_hooks()\n',
)

# ---- 4. after video VAE construct: install decoder module hooks (instance) ----
rep(
    "    timings[\"video_vae_load_s\"] = time.time() - t0\n"
    "    _mark(\"t_video_load_s\", t0)\n"
    "    print(f\"[orch] video VAE loaded {timings['video_vae_load_s']:.1f}s\", flush=True)\n",
    "    timings[\"video_vae_load_s\"] = time.time() - t0\n"
    "    _mark(\"t_video_load_s\", t0)\n"
    "    if _prof_on:\n"
    "        _p86.install_decoder_op_hooks(getattr(vvae, 'first_stage_model', None))\n"
    "        _pp.ev('video_vae_construct', load_s=round(timings[\"video_vae_load_s\"], 4))\n"
    "    print(f\"[orch] video VAE loaded {timings['video_vae_load_s']:.1f}s\", flush=True)\n",
)

# ---- 5. decode: record the plan (pure-Python, read-only) and wall timing ----
rep(
    '    t0 = time.time()\n'
    '    with torch.no_grad():\n'
    '        vlat = x_v.to(device=mm.vae_device(), dtype=torch.float32)\n'
    '        frames = vvae.decode(vlat)\n'
    '    if _timers and torch.xpu.is_available():\n'
    '        torch.xpu.synchronize()  # measurement only: include the async queue drain in the decode timer\n'
    '    timings["video_vae_decode_s"] = time.time() - t0\n'
    '    _mark("t_decode_s", t0)\n',
    '    t0 = time.time()\n'
    '    _plan = None\n'
    '    if _prof_on:\n'
    '        try:\n'
    '            _plan = _p86.plan_for_decode(vvae, x_v.shape)\n'
    '        except Exception as _e:\n'
    '            _plan = {"plan_error": repr(_e)}\n'
    '    with torch.no_grad():\n'
    '        vlat = x_v.to(device=mm.vae_device(), dtype=torch.float32)\n'
    '        if _prof_on:\n'
    '            _t_d = _pc()\n'
    '        frames = vvae.decode(vlat)\n'
    '        if _prof_on:\n'
    '            _pp.add("p86.decode_call_wall", _t_d, _pc())\n'
    '    if _timers and torch.xpu.is_available():\n'
    '        torch.xpu.synchronize()  # measurement only: include the async queue drain in the decode timer\n'
    '    timings["video_vae_decode_s"] = time.time() - t0\n'
    '    _mark("t_decode_s", t0)\n',
)

# ---- 6. after frames->uint8 (postprocess) - record the profiler json ----
rep(
    '    _mark("t_uint8_d2h_s", t0)\n'
    '\n'
    '    art_err = []\n',
    '    _mark("t_uint8_d2h_s", t0)\n'
    '    if _prof_on:\n'
    '        try:\n'
    '            _p86.write_summary(os.path.join(args.out_dir, "p86_decode_profile.json"),\n'
    '                               timings=timings, plan=_plan,\n'
    '                               extra={"frames_shape": [int(v) for v in frames.shape]})\n'
    '        except Exception as _e:\n'
    '            print("[p86-prof] write_summary failed:", _e, flush=True)\n'
    '\n'
    '    art_err = []\n',
)

# ---- 7. exit event at the end of run_vae_stage ----
rep(
    '    json.dump(timings, open(os.path.join(args.out_dir, "timings_vae.json"), "w"), indent=1)\n'
    '    print("[orch] vae timings:", json.dumps(timings), flush=True)\n',
    '    json.dump(timings, open(os.path.join(args.out_dir, "timings_vae.json"), "w"), indent=1)\n'
    '    print("[orch] vae timings:", json.dumps(timings), flush=True)\n'
    '    if _prof_on:\n'
    '        _pp.ev("run_vae_stage_exit", t_ms=round((time.perf_counter() - t_total0) * 1e3, 3))\n'
    '        _p86.write_summary(os.path.join(args.out_dir, "p86_decode_profile.json"),\n'
    '                           timings=timings, plan=_plan,\n'
    '                           extra={"frames_shape": [int(v) for v in frames.shape]})\n'
    '        _p86._JSON_OUT["written"] = True\n',
)


def main():
    path = sys.argv[1]
    check = "--check" in sys.argv
    full = open(path, encoding="utf-8").read()
    i0 = full.index("def run_vae_stage(args, t_total0):")
    i1 = full.index("\n\n\n# ---------------------------------------------------------------------------\n# main", i0) + 2
    pre, body, post = full[:i0], full[i0:i1], full[i1:]
    # global edits: the import block (EDITS[0]) and the VENDOR line (EDITS[1])
    glob = EDITS[:2]
    for g_old, g_new, g_count in glob:
        if pre.count(g_old) != 1:
            print("FAILED: global edit does not apply (%d): %s" % (pre.count(g_old), g_old[:60]))
            sys.exit(1)
        if not check:
            pre = pre.replace(g_old, g_new, 1)
    out = body
    missing = []
    for old, new, count in EDITS[2:]:
        if out.count(old) != count:
            missing.append((out.count(old), old.splitlines()[0][:90]))
            continue
        if not check:
            out = out.replace(old, new, count)
    if missing:
        for c, line in missing:
            print("MISSING (%d occurrences, need %d): %s" % (c, 1, line))
        print("FAILED: %d edits not applied" % len(missing))
        sys.exit(1)
    if check:
        print("OK: %d edits apply cleanly (2 global + %d run_vae_stage, %d -> %d bytes)"
              % (len(EDITS), len(EDITS) - 2, len(body), len(out)))
        return
    open(path, "w", encoding="utf-8").write(pre + out + post)
    print("patched %s: %d edits in run_vae_stage, %d -> %d bytes"
          % (path, len(EDITS) - 2, len(full), len(pre + out + post)))


if __name__ == "__main__":
    main()
