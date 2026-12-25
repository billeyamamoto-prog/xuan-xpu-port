# Phase 83 — VAE decode baseline / profiling (item 320, Roadmap M1.4)

Single gated GPU run on B70 of the **unchanged** Phase-52 VAE stage
(`p11_run.py --stage vae`, vendored ComfyUI `comfy.sd.VAE.decode`), on the bit-identical
p82 default latents (sha256 a211c114…, 124f / 1344×768).

## Result (1 run, GATE PASS)

| item | value |
|---|---|
| tag | `p83_vae_default_124f` (rc=0, wall 70.968 s) |
| video VAE load / decode | 0.175 s / **55.526 s** |
| audio VAE load / decode | 0.351 s / 1.833 s |
| mux | 1.747 s |
| timings_vae total | 69.624 s |
| **unaccounted gap** (total − decode − audio − mux) | **10.518 s** (= Phase 52's 10.09 s class) |
| stage wall − timings total | 1.343 s (python/torch start, logging, before timings) |
| VRAM peak / avg | 6,296 MiB / 5,590.4 MiB |
| host MemAvailable min / max | 24,796 / 29,065 MiB |
| power peak / avg | 253 W / 203.4 W |
| temp core / mem peak | 57 / 66 °C |
| util peak / avg | 100 % / 77.8 % |
| resets / oops / oom / zombies | 0→0 / 0→0 / 0→0 / 0→0; healthy 3→3 |
| outputs (on B70 `/tmp/xuan-xpu-p83/runs/p83_vae_default_124f/out/`) | mp4 5,429,415 B sha256 3a4c13da…; wav 662,444 B sha256 d5bb3569…; frames_uint8.npy 383,975,552 B sha256 75ce3e6a… |

## Files here

- `scripts/p83_run_vae.sh` (md5 e19ee0e8…) — gated runner (baseline clean → monitors →
  `timeout -k 45 --signal=INT 900` → before/after gate; no retry).
- `scripts/p83_env_snapshot.sh` — env/md5/latents snapshot.
- `scripts/p82_mon_summ.py` — monitor parser (p82, unchanged).
- `runs/p83_vae_default_124f/` — run.log, gate.log, env_snapshot.txt, mon.log,
  host_mem.log, mon_summary.json, rc.txt, wall.txt, out/timings_vae.json,
  out/sha256sums.txt, out/sizes.txt.
- `logs/` — baseline health snapshot, console output, p52 warm01 / p11 res8 timings
  reference copies.

See `XPU_PORT_PHASE83.md` for the full report and `xpu/phase83/patches/` for the
no-source-change note (profiling knobs, `R9700_VAE_PROFILE` only exists in the HIP-style
`src/codecs/video_vae` path which is not in the p83 tree).
