#!/usr/bin/env python3
"""Phase-87 (Roadmap M1.4): apply the streaming chunked mux to the p87 tree's
p11_run.py COPY (never the worktree original; never p83/p84/p85/p86 trees).

Literal string replacements, p86 patcher pattern, fail-closed:
  * refuses to run unless the base file md5 == 3b70db9420bedbac4c39e2bf6071e28a
    (the p85-patched runner). For a p86-derived tree, run against
    `work/xpu/phase11/p11_run.py.p86.orig` (same md5) and re-apply the p86
    instrumentation afterwards, or skip the p86 profiling for the p87 run
    (the p87 verification does not need it).
  * every replacement asserts exactly one occurrence (--check dry-run mode).

Toggle semantics (all default OFF -> legacy p85 behavior, byte-identical):
  P11_VAE_STREAM_MUX=1   streaming chunked mux (needs the vendor on_chunk_finalize
                         kwarg from p87_vendor_on_chunk_patcher.py; the runner
                         verifies the signature pre-decode and falls back loudly).
  P11_VAE_STREAM_TIMEOUT_S (optional, default 600) consumer wait bounds.

usage: python3 p87_p11_stream_mux_patcher.py <p11_run.py> [--check]
"""
import hashlib
import os
import sys

BASE_MD5 = "3b70db9420bedbac4c39e2bf6071e28a"

EDITS = []


def rep(old, new, tag):
    EDITS.append((old, new, tag))


# ---- 0. stdlib imports (global) ----
rep(
    "import argparse\nimport ctypes\nimport json\nimport math\nimport os\nimport sys\nimport threading\nimport time\n",
    "import argparse\nimport ctypes\nimport inspect\nimport json\nimport math\nimport os\nimport queue\nimport sys\nimport threading\nimport time\n",
    "0-imports",
)

# ---- 1. toggle + early fps/out_mp4 (run_vae_stage) ----
rep(
    "    _audio_thread = os.environ.get(\"P11_VAE_AUDIO_THREAD\") == \"1\"  # audio load+decode on a worker thread\n    _seg = {}\n",
    "    _audio_thread = os.environ.get(\"P11_VAE_AUDIO_THREAD\") == \"1\"  # audio load+decode on a worker thread\n"
    "    _stream_req = os.environ.get(\"P11_VAE_STREAM_MUX\") == \"1\"      # P87: streaming chunked mux (needs the vendor on_chunk_finalize kwarg)\n"
    "    _seg = {}\n"
    "    fps = 24\n"
    "    out_mp4 = os.path.join(args.out_dir, out_name + \".mp4\")  # defined early: the stream consumer (started pre-decode) closes over it\n",
    "1-toggle",
)

# ---- 2. pre-decode stream setup + consumer thread + fallback helper ----
rep(
    "    _mark(\"t_video_load_s\", t0)\n"
    "    print(f\"[orch] video VAE loaded {timings['video_vae_load_s']:.1f}s\", flush=True)\n\n"
    "    t0 = time.time()\n"
    "    with torch.no_grad():\n"
    "        vlat = x_v.to(device=mm.vae_device(), dtype=torch.float32)\n"
    "        frames = vvae.decode(vlat)\n",

    "    _mark(\"t_video_load_s\", t0)\n"
    "    print(f\"[orch] video VAE loaded {timings['video_vae_load_s']:.1f}s\", flush=True)\n"
    "\n"
    "    # ---- P87 streaming chunked mux (default OFF; fail-closed to the legacy whole-file path) ----\n"
    "    # When enabled AND the vendored MiniMaxH3VideoVAE.decode_temporal accepts on_chunk_finalize\n"
    "    # (vendor snapshot patch), each chunk's XPU->CPU output copy is followed by a queue-progress\n"
    "    # event; a consumer thread converts the chunk to uint8, h264-encodes and muxes it WHILE the\n"
    "    # decode is still running. The container/stream/packet order matches the legacy single-pass\n"
    "    # mux, so the mp4 is expected byte-identical; any failure discards the partial file and re-muxes\n"
    "    # with the exact legacy path (no broken output). No new GPU kernels; single in-order queue.\n"
    "    _stream = False\n"
    "    _stream_state = {\"err\": [], \"result\": None}\n"
    "    _parts_q = _audio_q = _fr_all_ready = None\n"
    "    _fr_all = None\n"
    "    _on_chunk = None\n"
    "    _stream_thread = None\n"
    "    _stream_timeout_s = float(os.environ.get(\"P11_VAE_STREAM_TIMEOUT_S\", \"600\"))\n"
    "    if _stream_req:\n"
    "        try:\n"
    "            _fsm = vvae.first_stage_model\n"
    "            if \"on_chunk_finalize\" not in inspect.signature(_fsm.decode_temporal).parameters:\n"
    "                raise RuntimeError(\"vendored decode_temporal has no on_chunk_finalize kwarg (vendor snapshot patch missing)\")\n"
    "            _out_shape = tuple(int(v) for v in _fsm.decode_output_shape(tuple(x_v.shape)))\n"
    "            _t_frames, _h, _w = _out_shape[2], _out_shape[3], _out_shape[4]\n"
    "            import av  # fail-closed: streaming needs PyAV; import before the decode starts\n"
    "            _fr_all = np.empty((_t_frames, _h, _w, 3), dtype=np.uint8)\n"
    "            _parts_q = queue.Queue()\n"
    "            _audio_q = queue.Queue()\n"
    "            _fr_all_ready = threading.Event()\n"
    "\n"
    "            def _on_chunk_finalize(dec, write_pos):\n"
    "                # Runs on the decode (main) thread inside decode_temporal right after the chunk's\n"
    "                # XPU->CPU copy is enqueued; must stay O(microseconds): record a queue-progress\n"
    "                # event (completes when the queue reaches this copy, NOT later chunks) and hand\n"
    "                # (event, buffer, end_frame) to the consumer thread.\n"
    "                ev = torch.xpu.Event() if torch.xpu.is_available() else None\n"
    "                if ev is None:\n"
    "                    raise RuntimeError(\"torch.xpu.Event unavailable; cannot track chunk progress\")\n"
    "                ev.record()\n"
    "                _parts_q.put((ev, dec, int(write_pos)))\n"
    "\n"
    "            def _mux_legacy_whole(fr_src, wav_src):\n"
    "                # Exact copy of the legacy whole-file mux (p85 path), used only as the streaming\n"
    "                # fallback so a failed stream never emits a broken file. fr_src: (T,H,W,3) uint8.\n"
    "                t_mux = time.time()\n"
    "                container = av.open(out_mp4, mode=\"w\")\n"
    "                vstream = container.add_stream(\"libx264\", rate=24)\n"
    "                vstream.width = fr_src.shape[2]\n"
    "                vstream.height = fr_src.shape[1]\n"
    "                vstream.pix_fmt = \"yuv420p\"\n"
    "                vstream.options = {\"crf\": \"20\", \"preset\": \"fast\"}\n"
    "                astream = None\n"
    "                if wav_src is not None:\n"
    "                    astream = container.add_stream(\"aac\", rate=32000)\n"
    "                    astream.layout = \"stereo\"\n"
    "                for i in range(fr_src.shape[0]):\n"
    "                    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr_src[i]), format=\"rgb24\")\n"
    "                    for pkt in vstream.encode(frame):\n"
    "                        container.mux(pkt)\n"
    "                for pkt in vstream.encode():\n"
    "                    container.mux(pkt)\n"
    "                if wav_src is not None:\n"
    "                    a = wav_src[0].float().clamp(-1, 1)\n"
    "                    if a.ndim == 1:\n"
    "                        a = a[:, None]\n"
    "                    pcm = (a.numpy() * 32767).astype(np.int16)\n"
    "                    af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format=\"s16\", layout=\"stereo\")\n"
    "                    af.sample_rate = 32000\n"
    "                    af.pts = 0\n"
    "                    for pkt in astream.encode(af):\n"
    "                        container.mux(pkt)\n"
    "                    for pkt in astream.encode():\n"
    "                        container.mux(pkt)\n"
    "                container.close()\n"
    "                return time.time() - t_mux\n"
    "\n"
    "            def _stream_mux_job():\n"
    "                # Consumer thread: owns the PyAV container; converts finalized chunks to uint8 and\n"
    "                # encodes+muxes them while the decode runs; encodes audio at the end; closes.\n"
    "                try:\n"
    "                    _t_sm = time.time()\n"
    "                    container = av.open(out_mp4, mode=\"w\")\n"
    "                    vstream = container.add_stream(\"libx264\", rate=24)\n"
    "                    vstream.width = _w\n"
    "                    vstream.height = _h\n"
    "                    vstream.pix_fmt = \"yuv420p\"\n"
    "                    vstream.options = {\"crf\": \"20\", \"preset\": \"fast\"}\n"
    "                    # added upfront in the same order as the legacy mux (video, then audio); if the\n"
    "                    # audio later fails, the fallback discards this file and re-muxes without audio\n"
    "                    astream = container.add_stream(\"aac\", rate=32000)\n"
    "                    astream.layout = \"stereo\"\n"
    "                    s = 0\n"
    "                    while s < _t_frames:\n"
    "                        ev, dec, pos = _parts_q.get(timeout=_stream_timeout_s)\n"
    "                        if ev is None:\n"
    "                            raise RuntimeError(\"no xpu event for chunk progress\")\n"
    "                        ev.synchronize()  # waits only until the queue reaches THIS chunk's copy\n"
    "                        if dec.device.type != \"cpu\":\n"
    "                            raise RuntimeError(f\"stream mux expects the output buffer on cpu, got {dec.device}\")\n"
    "                        if pos <= s:\n"
    "                            continue\n"
    "                        part = dec[:, :, s:pos].movedim(1, -1)\n"
    "                        fr_chunk = (part.clamp(0, 1) * 255).round().to(torch.uint8).numpy()[0]\n"
    "                        _fr_all[s:pos] = fr_chunk\n"
    "                        for i in range(s, pos):\n"
    "                            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(_fr_all[i]), format=\"rgb24\")\n"
    "                            for pkt in vstream.encode(frame):\n"
    "                                container.mux(pkt)\n"
    "                        s = pos\n"
    "                    _fr_all_ready.set()\n"
    "                    for pkt in vstream.encode():\n"
    "                        container.mux(pkt)\n"
    "                    wav = _audio_q.get(timeout=_stream_timeout_s)\n"
    "                    if wav is None:\n"
    "                        raise RuntimeError(\"audio decode failed; fallback re-muxes without audio\")\n"
    "                    a = wav[0].float().clamp(-1, 1)\n"
    "                    if a.ndim == 1:\n"
    "                        a = a[:, None]\n"
    "                    pcm = (a.numpy() * 32767).astype(np.int16)\n"
    "                    af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format=\"s16\", layout=\"stereo\")\n"
    "                    af.sample_rate = 32000\n"
    "                    af.pts = 0\n"
    "                    for pkt in astream.encode(af):\n"
    "                        container.mux(pkt)\n"
    "                    for pkt in astream.encode():\n"
    "                        container.mux(pkt)\n"
    "                    container.close()\n"
    "                    _stream_state[\"result\"] = {\"mux_s\": round(time.time() - _t_sm, 4), \"frames\": s}\n"
    "                except Exception as e:  # main thread decides: fallback to the legacy whole-file path\n"
    "                    import traceback; traceback.print_exc()\n"
    "                    _stream_state[\"err\"].append(e)\n"
    "\n"
    "            _stream_thread = threading.Thread(target=_stream_mux_job, name=\"vae-stream-mux\", daemon=True)\n"
    "            _stream_thread.start()\n"
    "            _stream = True\n"
    "            print(f\"[orch] stream mux: enabled (frames={_t_frames}, {_w}x{_h}, chunks via on_chunk_finalize)\", flush=True)\n"
    "        except Exception as e:\n"
    "            _stream = False\n"
    "            print(f\"[orch] stream mux: DISABLED (fail-closed -> legacy whole-file mux): {e!r}\", flush=True)\n"
    "\n"
    "    t0 = time.time()\n"
    "    _stream_shadow = None\n"
    "    if _stream:\n"
    "        # Bind the callback through an instance-level decode wrapper (p86 monkeypatch pattern);\n"
    "        # sd.py's chunked-io prealloc path calls first_stage_model.decode(output_buffer=...) and\n"
    "        # decode_output_shape() separately, so vae_options={} must stay empty (decode_output_shape\n"
    "        # does not accept the callback).\n"
    "        _fsm = vvae.first_stage_model\n"
    "        _orig_fsm_decode = _fsm.decode\n"
    "        _on_chunk = _on_chunk_finalize  # P87.1 fix: the callback must be bound (was left None -> hook never fired)\n"
    "\n"
    "        def _decode_with_cb(z, output_buffer=None, **kw):\n"
    "            return _orig_fsm_decode(z, output_buffer=output_buffer, on_chunk_finalize=_on_chunk)\n"
    "\n"
    "        _fsm.decode = _decode_with_cb\n"
    "        _stream_shadow = _fsm\n"
    "    try:\n"
    "        with torch.no_grad():\n"
    "            vlat = x_v.to(device=mm.vae_device(), dtype=torch.float32)\n"
    "            frames = vvae.decode(vlat)\n"
    "    finally:\n"
    "        if _stream_shadow is not None:\n"
    "            try:\n"
    "                del _stream_shadow.decode  # remove the instance attribute; class method visible again\n"
    "            except AttributeError:\n"
    "                pass\n",
    "2-setup",
)

# ---- 3. post-decode fr branch ----
rep(
    "    t0 = time.time()\n"
    "    fr = (frames.clamp(0, 1) * 255).round().to(torch.uint8).cpu()\n"
    "    if fr.ndim == 5:\n"
    "        fr = fr[0]\n"
    "    _mark(\"t_uint8_d2h_s\", t0)\n",
    "    t0 = time.time()\n"
    "    if _stream:\n"
    "        # fr_all completes when the consumer syncs the final part (its event fires near the decode\n"
    "        # tail); the whole-tensor uint8 conversion is replaced by the per-chunk conversion that the\n"
    "        # consumer already performed inside the decode window. Fail fast if the consumer errored.\n"
    "        _deadline = time.time() + _stream_timeout_s\n"
    "        while not _fr_all_ready.is_set():\n"
    "            if _stream_state[\"err\"] or time.time() > _deadline:\n"
    "                break\n"
    "            _fr_all_ready.wait(0.5)\n"
    "        if not _fr_all_ready.is_set():\n"
    "            _stream_state[\"err\"].append(RuntimeError(\"fr_all not complete (consumer error or timeout)\"))\n"
    "    if _stream and not _stream_state[\"err\"]:\n"
    "        fr = _fr_all  # numpy (T,H,W,3) uint8, byte-identical to the legacy conversion\n"
    "        _mark(\"t_uint8_d2h_s\", t0)\n"
    "    else:\n"
    "        if _stream:\n"
    "            print(f\"[orch] stream mux FAILED -> legacy whole-file fallback: {_stream_state['err'][0]!r}\", flush=True)\n"
    "            timings[\"stream_mux_fell_back\"] = True\n"
    "            _stream = False\n"
    "        fr = (frames.clamp(0, 1) * 255).round().to(torch.uint8).cpu()\n"
    "        if fr.ndim == 5:\n"
    "            fr = fr[0]\n"
    "        _mark(\"t_uint8_d2h_s\", t0)\n",
    "3-fr-branch",
)

# ---- 4. artifact thread: accept numpy fr (streaming) or torch fr (legacy) ----
rep(
    "    def _write_artifacts():\n"
    "        try:\n"
    "            t = time.time()\n"
    "            np.save(os.path.join(args.out_dir, \"frames_uint8.npy\"), fr.numpy())\n"
    "            _mark(\"t_np_save_s\", t)\n"
    "            t = time.time()\n"
    "            try:\n"
    "                from PIL import Image\n"
    "                for idx in sorted(set((0, fr.shape[0] // 4, fr.shape[0] // 2, 3 * fr.shape[0] // 4, fr.shape[0] - 1))):\n"
    "                    Image.fromarray(fr[idx].numpy(), \"RGB\").save(os.path.join(args.out_dir, f\"preview_{idx:03d}.png\"))\n",
    "    def _write_artifacts():\n"
    "        try:\n"
    "            arr = fr if isinstance(fr, np.ndarray) else fr.numpy()  # streaming: fr is already numpy\n"
    "            t = time.time()\n"
    "            np.save(os.path.join(args.out_dir, \"frames_uint8.npy\"), arr)\n"
    "            _mark(\"t_np_save_s\", t)\n"
    "            t = time.time()\n"
    "            try:\n"
    "                from PIL import Image\n"
    "                for idx in sorted(set((0, arr.shape[0] // 4, arr.shape[0] // 2, 3 * arr.shape[0] // 4, arr.shape[0] - 1))):\n"
    "                    Image.fromarray(arr[idx], \"RGB\").save(os.path.join(args.out_dir, f\"preview_{idx:03d}.png\"))\n",
    "4-artifacts",
)

# ---- 5. mux: streaming handoff / legacy (unchanged body under else) ----
rep(
    "    t_av0 = time.time()\n"
    "    import av\n"
    "    _mark(\"t_av_import_s\", t_av0)\n"
    "    fps = 24\n"
    "    out_mp4 = os.path.join(args.out_dir, out_name + \".mp4\")\n"
    "    shape = fr.shape\n"
    "    t0 = time.time()\n"
    "    container = av.open(out_mp4, mode=\"w\")\n"
    "    vstream = container.add_stream(\"libx264\", rate=fps)\n"
    "    vstream.width = shape[2]\n"
    "    vstream.height = shape[1]\n"
    "    vstream.pix_fmt = \"yuv420p\"\n"
    "    vstream.options = {\"crf\": \"20\", \"preset\": \"fast\"}\n"
    "    astream = None\n"
    "    if audio_wav is not None:\n"
    "        sr = 32000\n"
    "        astream = container.add_stream(\"aac\", rate=sr)\n"
    "        astream.layout = \"stereo\"\n"
    "    for i in range(shape[0]):\n"
    "        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[i].numpy()), format=\"rgb24\")\n"
    "        for pkt in vstream.encode(frame):\n"
    "            container.mux(pkt)\n"
    "    for pkt in vstream.encode():\n"
    "        container.mux(pkt)\n"
    "    if audio_wav is not None:\n"
    "        a = audio_wav[0].float().clamp(-1, 1)\n"
    "        if a.ndim == 1:\n"
    "            a = a[:, None]\n"
    "        pcm = (a.numpy() * 32767).astype(np.int16)\n"
    "        layout = \"stereo\" if a.shape[-1] == 2 else \"mono\"\n"
    "        af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format=\"s16\", layout=layout)\n"
    "        af.sample_rate = sr\n"
    "        af.pts = 0\n"
    "        for pkt in astream.encode(af):\n"
    "            container.mux(pkt)\n"
    "        for pkt in astream.encode():\n"
    "            container.mux(pkt)\n"
    "    container.close()\n"
    "    timings[\"mux_s\"] = time.time() - t0\n"
    "    _mark(\"t_mux_s\", t0)\n"
    "    timings[\"total_s\"] = time.time() - t_total0\n",

    "    if not _stream:\n"
    "        t_av0 = time.time()\n"
    "        import av\n"
    "        _mark(\"t_av_import_s\", t_av0)\n"
    "    shape = fr.shape\n"
    "    if _stream:\n"
    "        # hand the audio result to the consumer; it encodes aac and closes the container\n"
    "        t0 = time.time()\n"
    "        _audio_q.put(audio_wav)\n"
    "        _stream_thread.join(timeout=_stream_timeout_s)\n"
    "        if _stream_thread.is_alive():\n"
    "            _stream_state[\"err\"].append(RuntimeError(\"stream consumer did not finish (join timeout)\"))\n"
    "        if _stream_state[\"err\"]:\n"
    "            # FAIL-CLOSED: discard the partial streamed file and re-mux with the exact legacy path\n"
    "            print(f\"[orch] stream mux FAILED -> legacy whole-file fallback: {_stream_state['err'][0]!r}\", flush=True)\n"
    "            timings[\"stream_mux_fell_back\"] = True\n"
    "            try:\n"
    "                os.remove(out_mp4)\n"
    "            except OSError:\n"
    "                pass\n"
    "            timings[\"mux_s\"] = _mux_legacy_whole(fr, audio_wav)\n"
    "        else:\n"
    "            timings[\"mux_s\"] = _stream_state[\"result\"][\"mux_s\"]\n"
    "        _mark(\"t_mux_s\", t0)\n"
    "        if _timers:\n"
    "            _seg[\"t_stream_mux_consumer_s\"] = None if _stream_state[\"err\"] else _stream_state[\"result\"][\"mux_s\"]\n"
    "        timings[\"stream_mux\"] = {\"enabled\": True, \"fell_back\": bool(_stream_state[\"err\"]),\n"
    "                                 \"frames\": _stream_state[\"result\"][\"frames\"] if _stream_state[\"result\"] else None}\n"
    "    else:\n"
    "        t0 = time.time()\n"
    "        container = av.open(out_mp4, mode=\"w\")\n"
    "        vstream = container.add_stream(\"libx264\", rate=fps)\n"
    "        vstream.width = shape[2]\n"
    "        vstream.height = shape[1]\n"
    "        vstream.pix_fmt = \"yuv420p\"\n"
    "        vstream.options = {\"crf\": \"20\", \"preset\": \"fast\"}\n"
    "        astream = None\n"
    "        if audio_wav is not None:\n"
    "            sr = 32000\n"
    "            astream = container.add_stream(\"aac\", rate=sr)\n"
    "            astream.layout = \"stereo\"\n"
    "        for i in range(shape[0]):\n"
    "            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr[i].numpy()), format=\"rgb24\")\n"
    "            for pkt in vstream.encode(frame):\n"
    "                container.mux(pkt)\n"
    "        for pkt in vstream.encode():\n"
    "            container.mux(pkt)\n"
    "        if audio_wav is not None:\n"
    "            a = audio_wav[0].float().clamp(-1, 1)\n"
    "            if a.ndim == 1:\n"
    "                a = a[:, None]\n"
    "            pcm = (a.numpy() * 32767).astype(np.int16)\n"
    "            layout = \"stereo\" if a.shape[-1] == 2 else \"mono\"\n"
    "            af = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format=\"s16\", layout=layout)\n"
    "            af.sample_rate = sr\n"
    "            af.pts = 0\n"
    "            for pkt in astream.encode(af):\n"
    "                container.mux(pkt)\n"
    "            for pkt in astream.encode():\n"
    "                container.mux(pkt)\n"
    "        container.close()\n"
    "        timings[\"mux_s\"] = time.time() - t0\n"
    "        _mark(\"t_mux_s\", t0)\n"
    "    timings[\"total_s\"] = time.time() - t_total0\n",
    "5-mux",
)


def main():
    argv = [a for a in sys.argv[1:] if a != "--check"]
    check = "--check" in sys.argv
    if len(argv) != 1:
        print(__doc__)
        sys.exit(2)
    path = argv[0]
    with open(path, "rb") as f:
        data = f.read()
    md5 = hashlib.md5(data).hexdigest()
    if md5 != BASE_MD5:
        print(f"FAIL: base md5 {md5} != expected {BASE_MD5} ({path})\n"
              "      this patcher targets the p85-patched runner only; for a p86-derived tree use\n"
              "      work/xpu/phase11/p11_run.py.p86.orig (same md5) or re-derive the base.", file=sys.stderr)
        sys.exit(2)
    src = data.decode("utf-8")
    for old, new, tag in EDITS:
        n = src.count(old)
        if n != 1:
            print(f"FAIL [{tag}]: {n} occurrence(s) of the expected context (expected exactly 1)", file=sys.stderr)
            sys.exit(2)
        print(f"  [{tag}]: context OK")
    if check:
        print("CHECK OK (all contexts present exactly once; nothing written)")
        return
    for old, new, tag in EDITS:
        src = src.replace(old, new, 1)
    with open(path, "w") as f:
        f.write(src)
    print(f"PATCHED {path} (md5 {hashlib.md5(src.encode()).hexdigest()}); run: "
          f"python -m py_compile {path} && python -c \"import ast; ast.parse(open('{path}').read())\"")


if __name__ == "__main__":
    main()
