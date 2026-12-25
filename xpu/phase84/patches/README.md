# xpu/phase84/patches — Phase 84 (item 340, Roadmap M1.4 p11_run / vendored ComfyUI VAE inner profiling)

**Env-gated (default OFF) profiling patch only — no math / tensor / output changes.**
The tree used for the single gated run is `/tmp/xuan-xpu-p84` (B70, `cp -a` of
`/tmp/xuan-xpu-p83` + the files below + a byte-identical copy of the owner
vendor ComfyUI at `vendor_snapshot/ComfyUI`, md5s equal to the owner tree).
Worktree + owner vendor + bot-2/NIMNIM originals were not modified; no commit.

| file | md5 | what |
|---|---|---|
| `p84_prof.py` | e3ddddd55ba04fe6bb4882473f67aef6 | **no-op profiler** imported by the patched `p11_run.py`; `enabled()` is `False` unless `P84_VAE_PROFILE` is set (1/true/yes) → default OFF has zero timing overhead; `run_section()` prints the `P84_PROF {json}` line + `[p84-prof]` marked lines |
| `p84_prof_impl.py` | dbd428e9e031c12a8f7af51701448ad3 | **active profiler** (`P84_VAE_PROFILE=1`): `Prof` (per-span `perf_counter_ns` accumulators + event log), `install_vendor_hooks()` (monkey-patches `comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.decode/decode_temporal/tiled_decode/_adaptive_decode/_decode_pixels/_decode_tile_row/_finalize_pixels/post_quant_conv`, `comfy.sd.VAE.decode`, module funcs `unpatchify/create_token_ids`, `ViT3DDecoder.forward`, `TransformerBlock.forward/post_attention`, `Attention.attend/attention/rms_rope`, `FeedForward.forward`), optional `install_module_hooks()` (nn.GroupNorm/LayerNorm/RMSNorm/Conv3d forwards), `torch_prof_cm()` (optional `P84_PROF_TORCH=1` CPU-side torch.profiler), `prof_env()`; Phase-85 `P84_OPT=…` toggle names are parsed here (not active in Phase 84: `P84_OPT` unset) |
| `p84_patch_p11.py` | 56fe7db2f51aaba1143940b7fe8125a7 | literal-replacement patcher (apply/`--check`) that turns the tree's unmodified `p11_run.py` copy into the instrumented one: 2 global edits (`import p84_prof as PROF` block; `VENDOR = os.environ.get("P84_VENDOR") or …`) + 13 edits inside `run_vae_stage()` only (DiT `all` path untouched) |
| `p84_p11_run_py.diff` | 49cc6c21644cf3429a500e8ad0ad2299 | `diff -u` of the tree's `p11_run.py.p84.orig` (md5 5e63083b…) vs the instrumented copy (md5 4954a0ad…) — the 13 timed spans + the 2 global edits, 212 lines |

`/tmp/xuan-xpu-p84/work/xpu/phase11/` also contains `p11_run.py.p84.orig`
(md5 5e63083b56c395d4cbbd0c160a875b31 = the unmodified Phase-52 copy) so the
diff can be regenerated. `p84_run_vae.sh` (in `samples/p84_vae_inner/scripts/`)

## Self-check

- `py_compile` OK for `p11_run.py`, `p84_prof.py`, `p84_prof_impl.py`.
- Default path (env unset) import: `PROF.enabled() == False`, `VENDOR` = owner
  path, `p84_prof_impl` not imported → validated path unchanged in behaviour.
- With `P84_VAE_PROFILE=1`: impl loads, `install_vendor_hooks()` wraps
  `comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.decode` etc. on the snapshot copy
  (checked with the real owner venv, no GPU touched).
- `p84_prof_impl` known bug in the run's log: `total_s` / event `t_ms` used
  `time.perf_counter()` against `Prof.t0` in ns → the `p11_run_vae_stage total=`
  value and event `t_ms` are wrong; every **per-span `total_ms`** and `n` is
  correct (they use the same ns clock). Fixed in the copy above
  (`tot = time.perf_counter() - t0 / 1e9`) after the run — no re-run (single-GPU-run rule).

See `XPU_PORT_PHASE84.md` for the report and `samples/p84_vae_inner/` for the
run logs.
