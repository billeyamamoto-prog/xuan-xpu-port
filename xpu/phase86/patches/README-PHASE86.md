# xpu/phase86/patches — Phase 86 (item 360, Roadmap M1.4 decode-internal profiling)

**Applied on a B70 copy only** (`/tmp/xuan-xpu-p86`, derived from `/tmp/xuan-xpu-p85`); the worktree
`xpu/phase11/p11_run.py` (md5 5e63083b…) is unchanged; owner vendor/venv, bot-2/NIMNIM originals
read-only; nothing committed. The profiler is **env-gated, default OFF**
(`P86_VAE_DECODE_PROF=1`); unset env = validated path unchanged (no timer armed, no impl imported).

| file | md5 | what |
|---|---|---|
| `p86_prof.py` | fca2a092d50e0c5e6265f3d9319022de | **no-op half**: `enabled()` = False unless `P86_VAE_DECODE_PROF` ∈ {1,true,yes,on}; imported by the patched `p11_run.py` (env unset → only this module is imported, nothing armed). |
| `p86_prof_impl.py` | 346f6290b0c699bcdbc846177e60ea45 | **active profiler** (`P86_VAE_DECODE_PROF=1`): `Prof` (per-span `perf_counter_ns` accumulators + counters + events; O(1)/span), `install_vendor_hooks()` (comfy.ldm.minimax.vae classes + comfy.sd.VAE.decode), `install_op_hooks()` (17 op-level hooks: comfy.ops.linear_input_act / cast_bias_weight, comfy_kitchen.int8_linear, eager int8_linear/quantize_int8_rowwise/_int8_matmul_accumulate/_apply_residual/_apply_input_act/_rotate_activation/_build_hadamard, int8_utils._rotate_activation, TensorWiseINT8Layout.linear_input_act, comfy.ldm.modules.attention.attention_pytorch, comfy.rmsnorm.rms_norm, model_management.load_models_gpu, ck.rms_rope_split_half(_)), `install_decoder_op_hooks(inst)` (75 instance-level module hooks: x_embedder, norm_out, proj_out, per-block norm1/norm2), `plan_for_decode(vvae, zshape)` (pure-Python plan; read-only vendor calls), `write_summary()` (out/p86_decode_profile.json), optional `torch_prof_cm()` (`P86_PROF_TORCH=1`, default OFF), optional sync (`P86_PROF_SYNC=1`, default OFF). |
| `p86_patch_p11.py` | 5252b727fbd80067bdc4a4d863ab6bc2 | literal-replacement patcher for the p86 copy of `work/xpu/phase11/p11_run.py` (2 global edits: `import p86_prof as PROF` + impl loader; `VENDOR = os.environ.get("P86_VENDOR") or …`; 6 `run_vae_stage` edits, all guarded by `if _prof_on`). `--check` clean. `p11_run.py` md5 3b70db94… → **cc756276…**. |
| `p86_p11_run_py.diff` | — | `diff -u p11_run.py.p86.orig p11_run.py` (109 lines). |

## env knobs

| env | default | what |
|---|---|---|
| `P86_VAE_DECODE_PROF` | unset | `1` → load the active impl, install hooks, arm the profiler (no tensor/math/output change) |
| `P86_PROF_IMPL` | `<dir>/p86_prof_impl.py` | override the active profiler file |
| `P86_PROF_SYNC` | unset | `1` → `torch.xpu.synchronize()` after each hooked span (per-span DEVICE wall; changes the async pipeline). **Unset in the Phase-86 run** → all spans are CPU-side enqueue wall, same units as Phase 84. |
| `P86_PROF_TORCH` | unset | `1` → wrap `torch.profiler`(CPU+XPU) around decode. **Unset in the Phase-86 run** (Phase 85 B2 measured ~28 % profiler overhead). |
| `P86_VENDOR` | owner path | vendor snapshot override (Phase 86 run used `$R/vendor_snapshot/ComfyUI`, byte-identical to owner: vae.py 46834758…, sd.py fb5879f9…, ops.py 096aeace…). |

## Self-check

- `py_compile` OK, `ast.parse` OK, owner-venv import OK (`enabled(default)=False`); `install_vendor_hooks` /
  `install_op_hooks` succeed against the real vendor snapshot (17 op-hooks; wrapped checks all True);
  `plan_for_decode` unit → pad 0 / chunks 7 / tiles_per_chunk 28 / tiles_total 196 /
  y_idx [0,160,336,512] / x_idx [0,176,352,528,704,896,1088] (matches Phase 83).
- Known measurement gap (recorded honestly in the report): `op.eager.int8_linear` and
  `op.ldm.attention_pytorch` counters were 0 in this run (vendor alias / comfy_kitchen registry
  by-module `getattr` bypass the wrapped attribute). Both are covered by the enclosing spans
  (`vu.attention`; `op.ck.int8_linear` + its children). The 799.9 ms "eager body" line is the
  arithmetic difference (ck.int8_linear − children sum), not a directly-timed span.

## Verification (B70, ONE gated run, no retry)

- `p86_decode_profile_default_124f`: rc=0, GATE PASS, wall 65.372 s (p85 65.747), total 61.613 s
  (p85 62.208), decode **55.407 s** (unchanged), mux 1.585, gap 2.569; outputs byte-identical to
  anchors (mp4 3a4c13da…, wav d5bb3569…, frames 75ce3e6a…, 5 previews); resets/oops/oom/zombies
  0→0; VRAM 6,329 MiB; 0 incidents.

See `XPU_PORT_PHASE86.md` for the full report and `samples/p86_vae_decode_profile/` for logs/results.
