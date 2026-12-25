# Phase 84 (item 340) — p11_run / vendored ComfyUI VAE inner profiling notes

Phase 84 is a **profiling** phase: env-gated timing hooks only, default OFF;
no tensor/math/output change; single gated GPU run on B70.

## Tree (B70, retained)

`/tmp/xuan-xpu-p84` = `cp -a /tmp/xuan-xpu-p83` (p83 unchanged) minus the old
`runs/p83_vae_default_124f` (single-run dir of p83), plus:

| path | md5 | what |
|---|---|---|
| `p84_run_vae.sh` | 247e6f80dbfab72584e4d8ab5900514a | gated runner (same gate/monitor/timeout pattern as p83) |
| `work/xpu/phase11/p84_prof.py` | e3ddddd55ba04fe6bb4882473f67aef6 | no-op profiler (default) |
| `work/xpu/phase11/p84_prof_impl.py` | dbd428e9e031c12a8f7af51701448ad3 | active profiler (env-gated) |
| `work/xpu/phase11/p11_run.py` | 4954a0ad9502d311f5123e7a66113d37 | instrumented copy (was 5e63083b… in p83) |
| `work/xpu/phase11/p11_run.py.p84.orig` | 5e63083b56c395d4cbbd0c160a875b31 | unmodified copy for diff |
| `p84_patch_p11.py` | 56fe7db2f51aaba1143940b7fe8125a7 | the editor that produced the copy (literal replacements) |
| `p84_p11_run_py.diff` | 49cc6c21644cf3429a500e8ad0ad2299 | diff of orig vs instrumented (212 lines) |
| `p84_health_baseline.out` / `p84_health_final.out` | — | B70 health snapshots |
| `vendor_snapshot/ComfyUI/` | — | read-only `tar` copy of `/home/imbelliz/h3-intel/vendor/ComfyUI` (excl. `__pycache__`); `comfy/ldm/minimax/vae.py` md5 46834758…, `comfy/sd.py` md5 fb5879f9… — **equal to the owner tree**. Used read-only via `P84_VENDOR`; the owner tree was never written. |

## Env knobs (all default OFF)

| env | default | effect |
|---|---|---|
| `P84_VAE_PROFILE` | unset | `1` → load `p84_prof_impl` (the no-op `p84_prof` is always imported; `enabled()` False when unset) and emit `[p84-prof]` marked lines + one `P84_PROF {json}` line |
| `P84_PROF_IMPL` | `<dir>/p84_prof_impl.py` | alternative impl path |
| `P84_PROF_SYNC` | unset | `1` → `torch.xpu.synchronize` after each wrapped vendor call (adds sync; not used in the run) |
| `P84_PROF_TORCH` | unset | `1` → `torch.profiler.profile(activities=[CPU])` around `vvae.decode` (not used in the run) |
| `P84_OPT` | empty | Phase-85 toggle names parsed by `p84_prof_impl._opt_on()` (`previews_lazy`, `save_thread`, `audio_thread`, `mux_thread`, `save_contig`) — none active in Phase 84 (`P84_OPT` unset → 0 toggles) |
| `P84_VENDOR` | owner vendor path | points the tree at `vendor_snapshot/ComfyUI` for the profiling run |
| `P84_PROF_TORCH_TOPK`, `P84_PROF_TORCH_ACTIVE` | — | reserved for Phase 85 |

## The 13 timed spans inside `run_vae_stage()` (only the `--stage vae` path)

`t3.latents_torch_load`, `t3.sys_path_comfy_import`, `t3.video_vae_load_file`,
`t3.video_vae_construct`, `t3.video_latent_to_device`, `t3.video_vae_decode_full`,
`t3.frames_to_uint8_cpu`, `t3.np_save_frames_uint8_npy`, `t3.previews_pil_png`,
`t3.audio_vae_load_file`, `t3.audio_vae_construct`, `t3.audio_latent_to_device`,
`t3.audio_vae_decode_full`, `t3.audio_vae_decode_full` sub-spans,
`t3.mux_pyav` (`t3.mux_video_encode_loop`, `t3.mux_audio_encode`, `t3.mux_close`),
`t3.wav_pcm_convert`, `t3.wav_write` — each with `n` = call count.

Vendor sub-spans (monkey-patched, identical behaviour, timed with the same ns
clock): `sd.decode` (n=2: video+audio), `v.decode`, `v.decode_temporal`,
`v.tiled_decode`, `v._adaptive_decode`, `v._decode_pixels`, `v._decode_tile_row`,
`v._finalize_pixels`, `v.post_quant_conv`, `vu.forward`, `vu.block_forward`,
`vu.post_attention`, `vu.attend`, `vu.attention`, `vu.rms_rope`, `vu.ff_forward`,
`vu.unpatchify`, `vu.create_token_ids`.

## Known issue in the run's log

`p84_prof.run_section()` computed `total_s` from `time.perf_counter()` against
`Prof.t0` (ns) → the `p11_run_vae_stage total=` value (−5.03e13 s) and the
`run_vae_stage_enter/exit` `t_ms` values are wrong in
`samples/p84_vae_inner/logs/run.log`. **Every per-span `total_ms`/`n` is
correct** (same ns clock inside `Prof.add`). The helper copy in this directory
has the fix (`tot = time.perf_counter() - t0 / 1e9`); no re-run was done
(single GPU run rule). The run's `timings_vae.json` is unaffected.

## Safety

- single process (`p11_run.py --stage vae`), one XPU handle, one gated run, no retry
- `timeout -k 45 --signal=INT 900`; wall 68.860 s (rc=0); `RESET 0→0 OOPS 0→0 OOM 0→0 ZOMBIES 0→0 healthy 3→3`
- VRAM peak 6,296 MiB (< 28 GiB); host avail min 25,769 MiB (31 GB host)
- no kernel change → no launch/SLM budget impact (≤ 98,304 WI / ≤ 131,072 B unchanged)
- owner venv / `~/h3-intel` / vendor / system / containers / models untouched; B70 left powered on (uptime 14:01, no reboot); no commit
