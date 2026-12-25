# Phase 88 — P87.1 `_on_chunk = _on_chunk_finalize` + ONE gated streaming-mux B70 run (item 380, Roadmap M1.4)

Single gated VAE-stage run on `/tmp/xuan-xpu-p88` (= `/tmp/xuan-xpu-p87` copy + the P87.1 one-line
fix; runner md5 **a9289b8c…** = the Phase-87 scratch `p11_run.py.p87.1.fixed.scratch` byte-for-byte)
with `P11_VAE_STREAM_MUX=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1`,
`P87_VENDOR=$R/vendor_snapshot/ComfyUI`, the same p82 default latents (sha256 a211c114…,
124f / 1344×768). No p86 profiling hooks; no rebuild; no commit.

## Result (1 run, rc=0, GATE PASS, **streaming succeeded — `fell_back: false`, frames 124**)

| item | Phase 85 | Phase 86 | Phase 87 (fallback) | **p88 (streaming OK)** |
|---|---:|---:|---:|---:|
| wall_s | 65.747 | 65.372 | 610.054 | **61.646** |
| total_s | 62.208 | 61.613 | 606.305 | **60.345** |
| video_vae_decode_s | 55.415 | 55.407 | 55.436 | **55.467** |
| mux_s | 1.632 | 1.585 | 1.621 | **57.9201** (consumer full overlap; not wall mux) |
| t_uint8_d2h_s | 0.385 | 0.414 | 545.126 | **0.1726** |
| t_mux_s | — | 1.585 | 1.621 | **0.0452** |
| t_stream_mux_consumer_s | — | — | absent | **57.9201** |
| stream_mux | — | — | `fell_back: true` | **`enabled: true, fell_back: false, frames: 124`** |
| timings gap | 3.027 | 2.569 | 547.25 | **2.184** |
| VRAM peak MiB | 6,296 | 6,329 | 6,329 | 6,329 |
| host avail min MiB | 23,959 | 24,610 | 24,682 | 24,731 |
| power peak W / temp | 252 / 56·66 °C | 254 / 56·64 °C | 253 / 56·64 °C | **251 / 56·64 °C** |
| resets / oops / oom / zombies | 0→0 | 0→0 | 0→0 | **0→0 / 0→0 / 0→0 / 0→0** |
| healthy | 3→3 | 3→3 | 3→3 | **3→3** |
| outputs | byte-identical anchors | byte-identical | byte-identical (fallback) | **byte-identical anchors (streaming path)** |

Output parity: mp4 `3a4c13da…`, wav `d5bb3569…`, frames `75ce3e6a…`, 5 previews — all byte-identical
to the anchors; the mp4 is the one the streaming container itself produced (not a fallback).
Format: h264 1344×768, 124 frames, 24 fps, video 5.1667 s; aac 32 kHz stereo 5.175 s.

## Scripts (`scripts/`)

| file | md5 | what |
|---|---|---|
| `p88_run_vae.sh` | 2fc1fd5fb27023865ba6c93e8bb97f23 | gated runner (clone of p87/p86_run_vae.sh; `R=/tmp/xuan-xpu-p88`; 900 s INT + 45 s grace; baseline gate; 2 s xpu-smi + host samplers; before/after gate; no retry) |
| `p88_guard.sh` | f2d9ca41b3647da41819d792cb20b1e0 | CPU-only static guard: md5 identities ×8, py_compile+AST, P87.1 binding order, toggle literal, fail-closed literals, patched-vendor import + signature, Event constructible; GUARD: PASS |
| `p88_static_runner_check.py` | 5facd186313342123f3757b3c6849420 | CPU-only AST/text check of the P87.1 binding and the vendor hook; STATIC-RUNNER-CHECK: PASS |
| `p82_mon_summ.py` | — | mon.log/host_mem.log summariser (same as Phase 82/87) |

## Runs (`runs/p88_stream_mux_124f/`)

`run.log` (8 lines: `stream mux: enabled …`, no traceback, no `FAILED`/`DISABLED`, timings line),
`timings_vae.json`, `env_snapshot.txt`, `gate.log`, `mon.log` (28 RAW samples), `host_mem.log`
(32 samples), `mon_summary.json`, `rc.txt` (0), `wall.txt` (61.645711558), `console.out`, `out/`
(mp4 5,429,415 B, wav 662,444 B, 5 previews, timings_vae.json; `frames_uint8.npy` 384 MB stays on
B70 `/tmp/xuan-xpu-p88/runs/p88_stream_mux_124f/out/`).

No private data; no commit. Full report: `XPU_PORT_PHASE88.md`.
