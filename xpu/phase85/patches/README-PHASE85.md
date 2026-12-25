# xpu/phase85/patches — Phase 85 (item 350, Roadmap M1.4 host-side VAE toggles + SDPA probe)

**Applied on a B70 copy only** (`/tmp/xuan-xpu-p85`, `cp -a /tmp/xuan-xpu-p83`); the worktree
`xpu/phase11/p11_run.py` (md5 5e63083b…) is unchanged; owner vendor/venv, bot-2/NIMNIM originals
read-only; nothing committed. Toggles are all **default OFF** (unset env = validated legacy path).

| file | md5 | what |
|---|---|---|
| `p11_vae_stage_p84.patch` | faef645914be323070a47a9da7e7e59b | NIMNIM draft patch (unchanged): **P11_VAE_TIMERS** (per-segment timers + `torch.xpu.synchronize()` inside the decode timer; `timings["p84_segments"]`), **P11_VAE_ASYNC_IO** (npy + 5 preview PNGs on a worker thread, joined after mux; exceptions re-raised), **P11_VAE_AUDIO_THREAD** (audio load+decode on a worker thread, joined before mux). Target `work/xpu/phase11/p11_run.py` md5 5e63083b…; 3 hunks. |
| `p11_vae_stage_p84.applied.diff` | — | `diff -u p11_run.py.p85.orig p11_run.py` (166 lines) after apply on the p85 tree. |
| `README.md`, `SDPA-PROBE.md`, `NOTES-M14-VENDOR-PATH.md`, `VERIFICATION-P84-85.md` | — | NIMNIM notes/drafts (read-only copies; provenance for the toggles and the probe design). |

## Apply note (the only operational adjustment; patch content unchanged)

The patch header uses an absolute path from another host
(`--- /home/node/.orca/bots/nimnim/ref-m14/p11_run.py`), so `patch -p0/-p1` from the tree root
cannot find the target. Applied with an explicit target instead:

```sh
cd /tmp/xuan-xpu-p85
patch -p0 --dry-run work/xpu/phase11/p11_run.py < p85_nimnim/p11_vae_stage_p84.patch   # clean, 3 hunks, no fuzz
patch -p0 work/xpu/phase11/p11_run.py < p85_nimnim/p11_vae_stage_p84.patch
```

`work/xpu/phase11/p11_run.py`: md5 5e63083b56c395d4cbbd0c160a875b31 → **3b70db9420bedbac4c39e2bf6071e28a**;
`p11_run.py.p85.orig` keeps the validated origin.

## Self-check

- `py_compile` OK, `ast.parse` OK, owner-venv import OK; `inspect.getsource` shows the three env
  toggles, `threading.Thread`, `p84_segments`; with env unset all three read None → legacy path.
- No p84 profiling hooks in this tree (`grep -c P84_VAE_PROFILE|p84_prof p11_run.py` = 0) →
  no double-profiling conflict.
- `vendor_decode_batch.patch` (rejected) NOT used; no HIP/C++ `video_vae` path touched; no vendor edit.

## Verification (B70, two gated runs total, no retry)

- **B1** `p85_vae_host_async_audio_timers_124f`: rc=0, GATE PASS, wall 65.747 s (p84 68.860),
  total_s 62.208 s (p84 67.579), decode 55.415 s, gap 8.452 → 3.027 s; outputs byte-identical to
  the p83/p84 anchors; resets/oops/oom/zombies 0→0; VRAM 6,296 MiB.
- **B2** `p85_sdpa_probe_chunk1_124f`: rc=0, GATE PASS (see `samples/p85_vae_host/scripts/p85_sdpa_probe.py`).
  Default XPU SDPA = fused overrideable → `micro_sdpa` (not math); attention 366.5 ms / 10.109 s
  profiled chunk; FLASH context 0.446 vs 0.731 ms standalone; EFFICIENT unsupported on XPU →
  math fallback; MATH 6.378 ms. **ROII #4 rejected** (no SDPA toggle applied).

See `XPU_PORT_PHASE85.md` for the full report and `samples/p85_vae_host/` for logs/results.
