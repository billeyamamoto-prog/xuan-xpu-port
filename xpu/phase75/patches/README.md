# Phase 75 patches / diffs

No source patch is needed for Phase 75: the p75 B70 tree `/tmp/xuan-xpu-p75` is an exact
`cp -a` copy of the Phase-74 tree `/tmp/xuan-xpu-p74` (which already contains the adapted
NIMNIM micro patch `p11_attn_micro_p10` + `p11_attn_micro.{cpp,hpp}`; libp10dit.so md5
`150c75a4328a8e4c0dbdde18f93ca816`). `/tmp/xuan-xpu-p74` was not modified.

Files here are the deltas of the Phase-75 runner scripts vs the Phase-74 originals
(both live inside the B70 trees under the same names `p74_run_cell.sh` / `p75_run_cell.sh`):

- `p75_run_cell.sh.diff`  : p74_run_cell.sh -> p75_run_cell.sh (R=/tmp/xuan-xpu-p75,
  default steps 8 / chunk 0, `--name xuan_p75_<tag>`, leftover pgrep label "p75").
- `p75_env_snapshot.sh`   : new read-only pre/post-flight snapshot helper (no GPU work;
  prints resets/oops/oom/zombies/healthy/xpu-smi idle/avail/uptime, writes <label>.out).
- `p75_mon_summ.py`       : new helper that reduces an xpu-smi `mon.log` (2 s RAW blocks) and
  `host_mem.log` to peaks (VRAM / power / core+mem temp / util) and host MemAvailable min.

The already-existing Phase-74 source patch (adapted micro, 4bb0b243…) stays in
`xpu/phase74/patches/` and is unchanged by Phase 75.

Environment actually used for the Phase-75 gated runs (both, single process / handle / queue):
- old  : `P11_ATTN_MICRO=0 bash ./p75_run_cell.sh old_res8 900 8 res_multistep 8192`
- micro: `P11_ATTN_MICRO=3 bash ./p75_run_cell.sh micro3_res8 900 8 res_multistep 0`
  (MICRO=3 => bit1 qkv-GEMM column skip + bit2 default chunk 16384; chunk arg 0 lets the
  library default apply)
- `P10_VSCALE=0.000244140625` (2^-12) exported by the runner; TE dir `/tmp/xuan-xpu-p75/te_124f`;
  `--stage dit` only (no VAE in the same process; VAE stage was not repeated in p75).
