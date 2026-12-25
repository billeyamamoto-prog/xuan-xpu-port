# xpu/phase83/patches — Phase 83 (item 320, Roadmap M1.4 VAE decode baseline/profile)

**No source change** (see `p83_NOTES_no_source_change.md`).

| file | md5 | what |
|---|---|---|
| `p83_NOTES_no_source_change.md` | e08039d5eddaf54a74e9f33a3e4467b0 | notes: p83 tree = cp -a of p82; `R9700_VAE_PROFILE` only exists in the HIP-vocab `src/codecs/video_vae` lib (not in the p83 tree, not the Phase-52 vendor-ComfyUI path); bot-2 M1.4 staged patches (not applied) |
| `p83_run_vae.sh` | e19ee0e8b57f09296e9fbb6d6fec3bff | gated VAE-stage runner (baseline gate → 2 s xpu-smi + host mem samplers → `timeout -k 45 --signal=INT 900` → before/after gate; no retry) |
| `p83_env_snapshot.sh` | a7fd45da… | env / md5 / latent sha256 snapshot |
| `p82_mon_summ.py` | 71ab7846… | monitor parser (copied unchanged from p82) |

Same files are under `samples/p83_vae_profile/scripts/`. The single gated run
(`p83_vae_default_124f`: rc=0, wall 70.968 s, video decode 55.526 s, timings total
69.624 s, gap 10.518 s, VRAM peak 6,296 MiB, GATE PASS) is recorded in
`XPU_PORT_PHASE83.md` §3 and `samples/p83_vae_profile/`.
