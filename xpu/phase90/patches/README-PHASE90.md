# Phase 90 — gated full E2E runner (TE cache hit → DiT 8-step → VAE) on `/tmp/xuan-xpu-p90`

| file | md5 | what |
|---|---|---|
| `p90_run_e2e.sh` | 21f22b73335d7ee7c674ed4707a5625e | gated single-sequence E2E driver: TE cache hit line → `p11_run.py --stage dit` → (only if DiT gate passes) `p11_run.py --stage vae`; before/after gate snapshots, 2 s xpu-smi + host MemAvailable samplers, timeout INT + 45 s grace, no retry |
| `p90_guard.sh` | 9b36db618b28198a2672eb4843b26ff9 | CPU-only static guard: md5 identity (p82/p89 trees untouched, p90 runner = p89 a0e85412…, lib 7451dda5…, vendor b30098d1…, owner vendor 46834758…), latents anchor a211c114…, TE cache hashes, AST/py_compile, stages, p89 default-ON literals, P87.1 binding order, fail-closed literals, runner static checks (P10_VSCALE 2^-12, `--stage dit`×1 + `--stage vae`×1, no `--stage all`) |

Both files are also present on B70 at `/tmp/xuan-xpu-p90/{p90_run_e2e.sh,p90_guard.sh}`.

## Tree

- `/tmp/xuan-xpu-p90` = tar copy of `/tmp/xuan-xpu-p89` (excluding `__pycache__`, `p89_tmp`, `p88_tmp`);
  `work/xpu/phase11/p11_run.py` md5 **a0e85412…** (= p89: p88 runner a9289b8c… + VAE toggle default-ON flip),
  `build/libp10dit.so` md5 **7451dda5…** (= p82/p87/p89, default `P11_ATTN_MICRO=1`), vendor snapshot `vae.py` md5
  **b30098d1…**, `runs/p82_default_res8/out/final_latents.pt` sha256 **a211c114…**, `te_124f/` (cond.bf16 502e5330…,
  text_tags.i32 660ec6bb…, cond_meta.json eba60a88…).
- p89/p88 validated trees untouched; no rebuild, no commit.

## Stage composition

`p11_run.py` has no `--stage all`-with-TE option and `--stage all` keeps the 18.5 GiB DiT weights resident plus the VAE
in one process (~29.8 GiB > 28 GiB), so the E2E is the two stages run strictly sequentially, one GPU process at a time:
TE cache hit (no TE stage re-run; the TE cache `te_124f` is consumed by `--te-dir`, the TE encoder `xpu/phase8/p8_te.py`
is not executed) → DiT `--stage dit` (saves `final_latents.pt`; sha256 checked == a211c114… before VAE) → VAE `--stage vae`
(default toggles ON: STREAM_MUX / ASYNC_IO / AUDIO_THREAD; TIMERS OFF; vendor snapshot `on_chunk_finalize` hook).

No `P11_*` toggle env is exported: the script `unset`s `P11_ATTN_MICRO`, `P11_ATTN_MICRO_ALIAS`, `P11_ATTN_MICRO_CHUNK`,
`P10_USE_FUSED_KV/MLP`, `P86_VAE_DECODE_PROF`, `P11_VAE_STREAM_MUX/TIMERS/ASYNC_IO/AUDIO_THREAD/STREAM_TIMEOUT_S`;
`P10_VSCALE=0.000244140625` (2^-12) is exported and `PYTHONUNBUFFERED=1`.
