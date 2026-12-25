#!/usr/bin/env python3
"""Phase-84 (item 340): apply the env-gated profiling hooks to the p84 tree's
p11_run.py COPY (never the worktree original).  Literal string replacements
inside `run_vae_stage` ONLY (the DiT `all` path is untouched); every new span
is guarded by `_prof_on` (P84_VAE_PROFILE=1, default OFF).

With the env unset: the only added code is `import p84_prof as PROF` (no-op
module: enabled() is False), attribute lookups and `if False:` branches ->
validated path unchanged (no new math, no output change).

usage: python3 p84_patch_p11.py <file> [--check]
"""
import os
import sys

EDITS = []
DRY_RUN = bool(os.environ.get("P84_PATCH_DRY_RUN"))


def rep(old, new, count=1):
    EDITS.append((old, new, count))


# ---- 1. import the no-op profiler after the existing imports ----
rep(
    'import numpy as np\nimport torch\n',
    'import numpy as np\nimport torch\n'
    '\n'
    '# ---- Phase-84 (item 340) env-gated profiling; default OFF -> no-op -------\n'
    'import p84_prof as PROF\n'
    'if PROF.enabled():\n'
    '    _p84_dir = os.path.dirname(os.path.abspath(__file__))\n'
    '    sys.path.insert(0, _p84_dir)\n'
    '    _impl = os.environ.get("P84_PROF_IMPL", os.path.join(_p84_dir, "p84_prof_impl.py"))\n'
    '    import importlib.util as _p84_ilu\n'
    '    _p84_spec = _p84_ilu.spec_from_file_location("p84_prof_impl", _impl)\n'
    '    _p84_impl = _p84_ilu.module_from_spec(_p84_spec)\n'
    '    _p84_spec.loader.exec_module(_p84_impl)\n'
    '    PROF.implementation = _p84_impl\n'
    '    _p84_impl.S["prof"] = _p84_impl.Prof()\n'
    '# ---------------------------------------------------------------------------\n',
)

# ---- 1b. P84_VENDOR: optional vendor snapshot path (byte-identical copy in tree) ----
rep(
    'VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"\n',
    'VENDOR = os.environ.get("P84_VENDOR") or "/home/imbelliz/h3-intel/vendor/ComfyUI"\n',
)

# ---- 2. run_vae_stage: declare the profiler (unique to the vae-only stage) ----
rep(
    'def run_vae_stage(args, t_total0):\n'
    '    out_name = args.name or "xuan_xpu_p11"\n',
    'def run_vae_stage(args, t_total0):\n'
    '    out_name = args.name or "xuan_xpu_p11"\n'
    '    _prof_on = PROF.enabled()\n'
    '    _p = PROF.implementation if _prof_on else None\n'
    '    if _prof_on:\n'
    '        _impl = _p\n'
    '        _pp = _impl.prof()\n'
    '        _pc = _impl._pc\n'
    '        _pp.ev("run_vae_stage_enter", t_ms=round((time.perf_counter() - t_total0) * 1e3, 3))\n',
)

# ---- 3. torch.load latents ----
rep(
    '    pt = args.latents_pt or os.path.join(args.out_dir, "final_latents.pt")\n'
    '    lat = torch.load(pt, map_location="cpu", weights_only=False)\n',
    '    pt = args.latents_pt or os.path.join(args.out_dir, "final_latents.pt")\n'
    '    _t = _pc() if _prof_on else None\n'
    '    lat = torch.load(pt, map_location="cpu", weights_only=False)\n'
    '    if _prof_on:\n'
    '        _pp.add("t3.latents_torch_load", _t, _pc())\n',
)

# ---- 4. sys.path + import comfy (unique: followed by the load print) ----
rep(
    '    sys.path.insert(0, VENDOR)\n'
    '    import comfy.sd\n'
    '    import comfy.utils\n'
    '    import comfy.model_management as mm\n'
    '\n'
    '    print("[orch] loading video VAE (int8 convrot, ComfyUI decoder on xpu) ...", flush=True)\n',
    '    _t = _pc() if _prof_on else None\n'
    '    sys.path.insert(0, VENDOR)\n'
    '    import comfy.sd\n'
    '    import comfy.utils\n'
    '    import comfy.model_management as mm\n'
    '    if _prof_on:\n'
    '        _pp.add("t3.sys_path_comfy_import", _t, _pc())\n'
    '        _impl.install_vendor_hooks()\n'
    '\n'
    '    print("[orch] loading video VAE (int8 convrot, ComfyUI decoder on xpu) ...", flush=True)\n',
)

# ---- 5. video VAE load ----
rep(
    '    print("[orch] loading video VAE (int8 convrot, ComfyUI decoder on xpu) ...", flush=True)\n'
    '    t0 = time.time()\n'
    '    vsd, vmd = comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)\n'
    '    vvae = comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)\n'
    '    timings["video_vae_load_s"] = time.time() - t0\n',
    '    print("[orch] loading video VAE (int8 convrot, ComfyUI decoder on xpu) ...", flush=True)\n'
    '    t0 = time.time()\n'
    '    _t = _pc() if _prof_on else None\n'
    '    vsd, vmd = comfy.utils.load_torch_file(VIDEO_VAE, safe_load=True, return_metadata=True)\n'
    '    _t1 = _pc() if _prof_on else None\n'
    '    vvae = comfy.sd.VAE(sd=vsd, metadata=vmd, device=mm.vae_device(), dtype=torch.bfloat16)\n'
    '    if _prof_on:\n'
    '        _pp.add("t3.video_vae_load_file", _t, _t1)\n'
    '        _pp.add("t3.video_vae_construct", _t1, _pc())\n'
    '    timings["video_vae_load_s"] = time.time() - t0\n',
)

# ---- 6. video decode: split .to(device) from vvae.decode ----
rep(
    '    t0 = time.time()\n'
    '    with torch.no_grad():\n'
    '        vlat = x_v.to(device=mm.vae_device(), dtype=torch.float32)\n'
    '        frames = vvae.decode(vlat)\n'
    '    timings["video_vae_decode_s"] = time.time() - t0\n'
    '    print(f"[orch] video decoded {timings[\'video_vae_decode_s\']:.1f}s shape={tuple(frames.shape)} "\n',
    '    t0 = time.time()\n'
    '    torch_prof = _impl.torch_prof_cm() if _prof_on else None\n'
    '    with torch.no_grad():\n'
    '        _t = _pc() if _prof_on else None\n'
    '        vlat = x_v.to(device=mm.vae_device(), dtype=torch.float32)\n'
    '        if _prof_on:\n'
    '            _pp.add("t3.video_latent_to_device", _t, _pc())\n'
    '            _t = _pc()\n'
    '        if torch_prof is not None:\n'
    '            with torch_prof:\n'
    '                frames = vvae.decode(vlat)\n'
    '        else:\n'
    '            frames = vvae.decode(vlat)\n'
    '        if _prof_on:\n'
    '            _pp.add("t3.video_vae_decode_full", _t, _pc())\n'
    '    timings["video_vae_decode_s"] = time.time() - t0\n'
    '    print(f"[orch] video decoded {timings[\'video_vae_decode_s\']:.1f}s shape={tuple(frames.shape)} "\n',
)

# ---- 7. frames -> uint8, np.save, previews ----
rep(
    '    fr = (frames.clamp(0, 1) * 255).round().to(torch.uint8).cpu()\n'
    '    if fr.ndim == 5:\n'
    '        fr = fr[0]\n'
    '    np.save(os.path.join(args.out_dir, "frames_uint8.npy"), fr.numpy())\n'
    '    try:\n'
    '        from PIL import Image\n'
    '        for idx in sorted(set((0, fr.shape[0] // 4, fr.shape[0] // 2, 3 * fr.shape[0] // 4, fr.shape[0] - 1))):\n'
    '            Image.fromarray(fr[idx].numpy(), "RGB").save(os.path.join(args.out_dir, f"preview_{idx:03d}.png"))\n'
    '    except Exception as e:\n'
    '        print("[orch] PIL preview skipped:", e)\n',
    '    if _prof_on:\n'
    '        _t = _pc()\n'
    '    fr = (frames.clamp(0, 1) * 255).round().to(torch.uint8).cpu()\n'
    '    if fr.ndim == 5:\n'
    '        fr = fr[0]\n'
    '    if _prof_on:\n'
    '        _pp.add("t3.frames_to_uint8_cpu", _t, _pc())\n'
    '        del frames\n'
    '    _t = _pc() if _prof_on else None\n'
    '    np.save(os.path.join(args.out_dir, "frames_uint8.npy"), fr.numpy())\n'
    '    if _prof_on:\n'
    '        _pp.add("t3.np_save_frames_uint8_npy", _t, _pc())\n'
    '    _t = _pc() if _prof_on else None\n'
    '    try:\n'
    '        from PIL import Image\n'
    '        for idx in sorted(set((0, fr.shape[0] // 4, fr.shape[0] // 2, 3 * fr.shape[0] // 4, fr.shape[0] - 1))):\n'
    '            Image.fromarray(fr[idx].numpy(), "RGB").save(os.path.join(args.out_dir, f"preview_{idx:03d}.png"))\n'
    '    except Exception as e:\n'
    '        print("[orch] PIL preview skipped:", e)\n'
    '    if _prof_on:\n'
    '        _pp.add("t3.previews_pil_png", _t, _pc())\n',
)

# ---- 8. audio VAE ----
rep(
    '        print("[orch] loading audio VAE (fp32, ComfyUI) ...", flush=True)\n'
    '        t0 = time.time()\n'
    '        asd, amd = comfy.utils.load_torch_file(AUDIO_VAE, safe_load=True, return_metadata=True)\n'
    '        avae = comfy.sd.VAE(sd=asd, metadata=amd, device=mm.vae_device(), dtype=torch.float32)\n'
    '        timings["audio_vae_load_s"] = time.time() - t0\n'
    '        t0 = time.time()\n'
    '        with torch.no_grad():\n'
    '            alat = x_a_out.to(device=mm.vae_device(), dtype=torch.float32)\n'
    '            audio_out = avae.decode(alat)\n'
    '        timings["audio_vae_decode_s"] = time.time() - t0\n'
    '        print(f"[orch] audio decoded {timings[\'audio_vae_decode_s\']:.1f}s shape={tuple(audio_out.shape)}", flush=True)\n',
    '        print("[orch] loading audio VAE (fp32, ComfyUI) ...", flush=True)\n'
    '        t0 = time.time()\n'
    '        _t = _pc() if _prof_on else None\n'
    '        asd, amd = comfy.utils.load_torch_file(AUDIO_VAE, safe_load=True, return_metadata=True)\n'
    '        _t1 = _pc() if _prof_on else None\n'
    '        avae = comfy.sd.VAE(sd=asd, metadata=amd, device=mm.vae_device(), dtype=torch.float32)\n'
    '        if _prof_on:\n'
    '            _pp.add("t3.audio_vae_load_file", _t, _t1)\n'
    '            _pp.add("t3.audio_vae_construct", _t1, _pc())\n'
    '        timings["audio_vae_load_s"] = time.time() - t0\n'
    '        t0 = time.time()\n'
    '        with torch.no_grad():\n'
    '            _t = _pc() if _prof_on else None\n'
    '            alat = x_a_out.to(device=mm.vae_device(), dtype=torch.float32)\n'
    '            if _prof_on:\n'
    '                _pp.add("t3.audio_latent_to_device", _t, _pc())\n'
    '                _t = _pc()\n'
    '            audio_out = avae.decode(alat)\n'
    '            if _prof_on:\n'
    '                _pp.add("t3.audio_vae_decode_full", _t, _pc())\n'
    '        timings["audio_vae_decode_s"] = time.time() - t0\n'
    '        print(f"[orch] audio decoded {timings[\'audio_vae_decode_s\']:.1f}s shape={tuple(audio_out.shape)}", flush=True)\n',
)

# ---- 9. mux: mark the start of the mux block, per-step sub-spans, and the end ----
rep(
    '    import av\n'
    '    fps = 24\n'
    '    out_mp4 = os.path.join(args.out_dir, out_name + ".mp4")\n'
    '    shape = fr.shape\n'
    '    t0 = time.time()\n',
    '    import av\n'
    '    fps = 24\n'
    '    out_mp4 = os.path.join(args.out_dir, out_name + ".mp4")\n'
    '    shape = fr.shape\n'
    '    t0 = time.time()\n'
    '    _t_mux = _pc() if _prof_on else None\n',
)

rep(
    '    for i in range(shape[0]):\n'
    '        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[i].numpy()), format="rgb24")\n'
    '        for pkt in vstream.encode(frame):\n'
    '            container.mux(pkt)\n'
    '    for pkt in vstream.encode():\n'
    '        container.mux(pkt)\n',
    '    _t_enc = _pc() if _prof_on else None\n'
    '    for i in range(shape[0]):\n'
    '        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[i].numpy()), format="rgb24")\n'
    '        for pkt in vstream.encode(frame):\n'
    '            container.mux(pkt)\n'
    '    for pkt in vstream.encode():\n'
    '        container.mux(pkt)\n'
    '    if _prof_on:\n'
    '        _pp.add("t3.mux_video_encode_loop", _t_enc, _pc())\n'
    '        _t_enc = _pc()\n',
)

rep(
    '    if audio_wav is not None:\n'
    '        a = audio_wav[0].float().clamp(-1, 1)\n'
    '        if a.ndim == 1:\n'
    '            a = a[:, None]\n'
    '        pcm = (a.numpy() * 32767).astype(np.int16)\n'
    '        layout = "stereo" if a.shape[-1] == 2 else "mono"\n'
    '        af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout=layout)\n'
    '        af.sample_rate = sr\n'
    '        af.pts = 0\n'
    '        for pkt in astream.encode(af):\n'
    '            container.mux(pkt)\n'
    '        for pkt in astream.encode():\n'
    '            container.mux(pkt)\n'
    '    container.close()\n',
    '    if audio_wav is not None:\n'
    '        a = audio_wav[0].float().clamp(-1, 1)\n'
    '        if a.ndim == 1:\n'
    '            a = a[:, None]\n'
    '        pcm = (a.numpy() * 32767).astype(np.int16)\n'
    '        layout = "stereo" if a.shape[-1] == 2 else "mono"\n'
    '        af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout=layout)\n'
    '        af.sample_rate = sr\n'
    '        af.pts = 0\n'
    '        for pkt in astream.encode(af):\n'
    '            container.mux(pkt)\n'
    '        for pkt in astream.encode():\n'
    '            container.mux(pkt)\n'
    '    if _prof_on:\n'
    '        _pp.add("t3.mux_audio_encode", _t_enc, _pc())\n'
    '        _t_enc = _pc()\n'
    '    container.close()\n'
    '    if _prof_on:\n'
    '        _pp.add("t3.mux_close", _t_enc, _pc())\n',
)

rep(
    '    timings["mux_s"] = time.time() - t0\n'
    '    timings["total_s"] = time.time() - t_total0\n',
    '    if _prof_on:\n'
    '        _pp.add("t3.mux_pyav", _t_mux, _pc())\n'
    '    timings["mux_s"] = time.time() - t0\n'
    '    timings["total_s"] = time.time() - t_total0\n',
)

# ---- 10. wav + timings json + final report ----
rep(
    '    if audio_wav is not None:\n'
    '        import wave\n'
    '        a = audio_wav[0].float().clamp(-1, 1)\n'
    '        pcm = (a.numpy() * 32767).astype(np.int16)\n'
    '        with wave.open(os.path.join(args.out_dir, out_name + ".wav"), "wb") as w:\n',
    '    if audio_wav is not None:\n'
    '        import wave\n'
    '        _t = _pc() if _prof_on else None\n'
    '        a = audio_wav[0].float().clamp(-1, 1)\n'
    '        pcm = (a.numpy() * 32767).astype(np.int16)\n'
    '        if _prof_on:\n'
    '            _pp.add("t3.wav_pcm_convert", _t, _pc())\n'
    '            _t = _pc()\n'
    '        with wave.open(os.path.join(args.out_dir, out_name + ".wav"), "wb") as w:\n',
)

rep(
    '            w.writeframes(pcm.tobytes())\n'
    '    json.dump(timings, open(os.path.join(args.out_dir, "timings_vae.json"), "w"), indent=1)\n'
    '    print("[orch] vae timings:", json.dumps(timings), flush=True)\n',
    '            w.writeframes(pcm.tobytes())\n'
    '        if _prof_on:\n'
    '            _pp.add("t3.wav_write", _t, _pc())\n'
    '    json.dump(timings, open(os.path.join(args.out_dir, "timings_vae.json"), "w"), indent=1)\n'
    '    print("[orch] vae timings:", json.dumps(timings), flush=True)\n'
    '    if _prof_on:\n'
    '        _pp.ev("run_vae_stage_exit", t_ms=round((time.perf_counter() - t_total0) * 1e3, 3))\n'
    '        if torch_prof is not None and torch_prof.ok:\n'
    '            for sort_by, nm in (("self_cpu_time_total", "self_cpu"), ("self_xpu_time_total", "self_xpu"), ("cpu_time_total", "cpu_total")):\n'
    '                try:\n'
    '                    print("[p84-prof] torch_profiler_%s:" % nm, flush=True)\n'
    '                    print(torch_prof.table(sort_by=sort_by, row_limit=30), flush=True)\n'
    '                except Exception as e:\n'
    '                    print("[p84-prof] torch_profiler_%s error: %s" % (nm, e), flush=True)\n'
    '        PROF.run_section("p11_run_vae_stage", _pp.t0, _pp.marks(0),\n'
    '                         extra={"timings": timings, "events": _pp.events,\n'
    '                                "counters": _pp.cnt, "prof_env": _impl.prof_env()})\n',
)


def main():
    path = sys.argv[1]
    check = "--check" in sys.argv
    full = open(path, encoding="utf-8").read()
    i0 = full.index("def run_vae_stage(args, t_total0):")
    i1 = full.index("\n\n\n# ---------------------------------------------------------------------------\n# main", i0) + 2
    pre, body, post = full[:i0], full[i0:i1], full[i1:]
    # the import edit (EDITS[0]) and the VENDOR edit (EDITS[1]) are global;
    # the rest are inside run_vae_stage.
    glob = EDITS[:2]
    for g_old, g_new, g_count in glob:
        if pre.count(g_old) != 1:
            print("FAILED: global edit does not apply (%d): %s" % (pre.count(g_old), g_old[:60])); sys.exit(1)
        pre = pre.replace(g_old, g_new, 1)
    out = body
    missing = []
    for old, new, count in EDITS[2:]:
        if out.count(old) != count:
            missing.append((out.count(old), old.splitlines()[0][:90]))
            continue
        if not check or DRY_RUN:
            out = out.replace(old, new, count)
    if missing:
        for c, line in missing:
            print("MISSING (%d occurrences, need %d): %s" % (c, 1, line))
        print("FAILED: %d edits not applied" % len(missing))
        sys.exit(1)
    if check:
        print("OK: %d edits apply cleanly (2 global + %d run_vae_stage, %d -> %d bytes)" % (len(EDITS), len(EDITS) - 2, len(body), len(out)))
        return
    open(path, "w", encoding="utf-8").write(pre + out + post)
    print("patched %s: %d edits in run_vae_stage, %d -> %d bytes" % (path, len(EDITS), len(full), len(pre + out + post)))


if __name__ == "__main__":
    main()
