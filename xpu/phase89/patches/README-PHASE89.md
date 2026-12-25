# Phase 89 patches — default-ON flip for the VAE host/streaming toggles

| file | md5 | what |
|---|---|---|
| `p89_vae_defaults_on.diff` | 6cc63e4548ef17bca23abb400b3d77dd | unified diff (`p11_run.py.p88.orig` → `p11_run.py`) that flips the Phase 85/88 VAE-stage toggle defaults from OFF to ON; 5 removed / 7 added lines; only the toggle block (lines 177–182) changes |

## Change

Applied to the p89 tree on B70 (`/tmp/xuan-xpu-p89/work/xpu/phase11/p11_run.py`, a copy of the
validated p88 runner `a9289b8cedf028956419b3f2d5db4818`), producing
**`a0e85412d35e126956aa902782c81e97`**:

```python
# old (p88): all default OFF
_timers = os.environ.get("P11_VAE_TIMERS") == "1"
_async_io = os.environ.get("P11_VAE_ASYNC_IO") == "1"
_audio_thread = os.environ.get("P11_VAE_AUDIO_THREAD") == "1"
_stream_req = os.environ.get("P11_VAE_STREAM_MUX") == "1"

# new (p89): ON by default; explicit "0" opts out; P11_VAE_TIMERS stays default OFF
_timers = os.environ.get("P11_VAE_TIMERS") == "1"
_async_io = os.environ.get("P11_VAE_ASYNC_IO", "1") != "0"
_audio_thread = os.environ.get("P11_VAE_AUDIO_THREAD", "1") != "0"
_stream_req = os.environ.get("P11_VAE_STREAM_MUX", "1") != "0"
```

Semantics: unset → ON; `"1"` → ON; `"0"` → OFF; any other value (incl. empty) → ON.
`P11_VAE_STREAM_TIMEOUT_S` unchanged (600 s default). Nothing else changed in the runner
(5 removed + 7 added lines, all inside the toggle block). The vendor snapshot hook
(`vae.py` md5 `b30098d1…`, owner file `46834758…` untouched), `libp10dit.so` (`7451dda5…`),
`comfy/sd.py` (`fb5879f9…`), `comfy/ops.py` (`096aeace…`) and the P87.1 `_on_chunk =
_on_chunk_finalize` binding are byte-identical to the p88 tree.

## Fail-closed / fallback kept

The default-ON streaming path keeps every fail-closed branch from Phase 87/88:

- pre-decode gate (`on_chunk_finalize` kwarg missing / PyAV import failure / `decode_output_shape`
  failure) → `stream mux: DISABLED (fail-closed -> legacy whole-file mux)` + legacy path;
- consumer exception / `_parts_q` timeout (`P11_VAE_STREAM_TIMEOUT_S`, default 600 s) /
  `fr_all not complete` / join timeout → `timings["stream_mux_fell_back"] = True` →
  `os.remove(out_mp4)` → `_mux_legacy_whole(fr, audio_wav)`;
- the legacy off path is unchanged (`P11_VAE_STREAM_MUX=0` reproduces the p86 path exactly).

## Guard / static check on the p89 tree

- `p89_guard.sh` → **GUARD: PASS** (md5 identities ×11 incl. p88/p87/p85 trees untouched;
  py_compile + AST; default-ON literals; P87.1 binding order; fail-closed literals;
  diff = 5 old / 7 new lines; patched-vendor import + signature; `torch.xpu.Event()` constructible;
  `intermediate_device()==cpu`).
- `p89_static_runner_check.py` → **STATIC-RUNNER-CHECK: PASS** (toggle semantics unset/0/1/mixed;
  binding order; vendor hook; fail-closed paths; AST).

B70: `/tmp/xuan-xpu-p89/work/xpu/phase11/p11_run.py` md5 **a0e85412…**;
`.p88.orig` md5 **a9289b8c…**; `/tmp/xuan-xpu-p88` (validated) untouched.
