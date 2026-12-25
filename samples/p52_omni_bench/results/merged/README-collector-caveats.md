# collect_results.py output caveats (Phase 52)

`samples/p52_omni_bench/collect_root/merged/*` is the UNMODIFIED output of
`/home/node/.orca/bots/nimnim/xpu-omni-bench/scripts/collect_results.py --runs-root collect_root`
(runs on the local machine; the script itself was not edited). It must NOT be used as-is:

- `omni/res8_a` warm median = 5.005 s: those two "warm" runs are ComfyUI prompt-cache hits
  (`Prompt executed in 0.00 seconds`), not measurements -> the `end_to_end_wall_s` row with
  ratio 58.472 is meaningless.
- omni derived stages are empty (the SaveLatent-based B/C decomposition errors with
  `'NestedTensor' object has no attribute 'contiguous'`), so dit_sampler / per_step / vae rows
  show omni=None.
- port peak_vram_mib is null: parse_mon_log picks the xpu-smi `Memory Frequency (MHz) 9500`
  token as "memory used" (FALLBACK path) and the real peak (24,315-24,507 MiB) is lost.
- port run ids get a `port_port_` prefix (driver run_id + loader prefix).
- omni warm_peak_vram_mib 24,950 MiB is the post-cache-hit resident VRAM, not a warm workload peak.

The authoritative numbers of this phase are in `samples/p52_omni_bench/results/p52_timings_summary.json`
and XPU_PORT_PHASE52.md section 3 (peaks re-derived from the mon.log `GPU Memory Used (MiB) ... current:`
lines; omni warm = none valid).
