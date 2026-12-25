# Phase 24 patches (item 93) — relative to xpu/phase23/snapshot/ (module root: xpu-vae-perf-opt/, xpu-sparse-attn/)

- `p24_vpo_f16_fail_closed.patch` — xpu-vae-perf-opt:
  * F16 fast path fail-closed: `kF16FastPathEnabled=false`, `f16_fast_path_gate()`
    at the top of all 8 public fast-path entry points (conv3d/conv1d/convT1d/
    linear/attention/swiglu/rvq/attn_projection) before any oneDNN engine or
    kernel is created; `is_fast_path_enabled()` false for F16.
  * `f16_output_check` hardened: NaN/Inf, |v|>65504, relL2>5e-2 (double, host
    read-back vs f32 reference); atomic_ref::fetch_max flag; null guards.
  * header: `kF16FastPathEnabled`, `kF16MaxAbs`, `kF16MaxRelL2`, `f16_decode`,
    `f16_output_bits_ok`, `f16_output_relL2_ok` (host-testable pure predicates);
    VaePrecision::F16 doc.
  * tests: +40 tests (f16 predicates, F16 disabled fallback x8, BF16 gate
    unaffected).
  * NOTES-IMPL.md / README.md: phase 24 fail-closed note.
- `p24_sparse_prep_launch.patch` — xpu-sparse-attn:
  * `sparse_prep_kernel`: 1-D work-group grid (`ceil(NK/8)*ceil(NQ/8)*H` groups
    x 256 threads, decode kb_tile/qb_tile/h from the linear group id) — fixes
    the SYCL "Local work-group size {1,1,256} is greater than global range
    size {1,1,1}" throw when NK<=7 (S_kv<=448).
  * `-DXPU_SPARSE_FORCE_SCALAR` test hook in `sparse_xmx_available()` (never
    defined in production builds).
  * NOTES-IMPL.md: phase 24 GPU results + fix note.

Apply on a phase-23 snapshot root:
    git apply -p1 xpu/phase24/patches/<file>.patch
