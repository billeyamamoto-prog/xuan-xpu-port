# Phase 81 patches / diffs

Phase 81 (item 300, Roadmap M1.3): B70 validation of the NIMNIM Phase-55b
alias/chunk patch (`P11_ATTN_MICRO_ALIAS` / `P11_ATTN_MICRO_CHUNK`) on the
p75 tree copied to `/tmp/xuan-xpu-p81`.

Files here:

- `p11_attn_micro_alias_p10.patch` — **NIMNIM's original patch, byte-for-byte
  unchanged** (md5 `0bd2a506dcd901a5c594c8330fbfa8af`, copied from
  `/home/node/.orca/bots/nimnim/xpu-dit-attn-flash/patches/`). Applied as-is
  with `git apply -p1` in `/tmp/xuan-xpu-p81/p81_patchtree/` (3 files, +80/-5,
  no fuzz) on the adapted no-flash tree (`p10_long_dit.cpp 4bb0b243…`,
  `p11_attn_micro.cpp f75886aa…`, `p11_attn_micro.hpp a3bd3f3c…`).
  Result: `p10_long_dit.cpp 53f5b71f18480dcb304ff926354b3682`,
  `p11_attn_micro.cpp 078a63e494967905c75e4b125a49fed8`,
  `p11_attn_micro.hpp c562e97e24d14d8a9c69c51ea02d421f`.
- `p81_p75_to_p81_alias_src.patch` — the same change expressed as a
  p75-tree -> p81-tree `src/` diff (3 files, 6 hunks, 132 lines; for the
  worktree record; the same hunk content as NIMNIM's patch).
- `p81_run_cell.sh` / `p81_run_cell.sh.diff` — p75_run_cell.sh copy for p81
  (R=/tmp/xuan-xpu-p81, `--name xuan_p81_<tag>`, leftover label "p81", env
  snapshot adds `P11_ATTN_MICRO_ALIAS`, `P11_ATTN_MICRO_CHUNK`,
  `P10_USE_FUSED_KV/MLP` as `<unset>`). Gating logic unchanged.
- `p81_build.sh` / `p81_build.sh.diff` — p74_build.sh copy for p81 (same
  `icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp
  src/p11_attn_micro.cpp -o build/libp10dit.so -I $DNNL_INC -L $DNNL_LIB
  -ldnnl -Wl,-rpath,$DNNL_LIB -ldl` flags; logs renamed p81_build_p10.log /
  p81_build_p6.log). rc=0, 0 errors, 4 warnings (existing), lib md5
  `7e504f86eab4915b77666a983e77d34f`.
- `p81_mon_summ.py` / `p81_mon_summ.py.diff` — p75_mon_summ.py copy plus a
  `vram_top3_mib` field (same parsing otherwise; used to recompute the p75
  anchors' peaks from their mon.log: old_res8 24,507 / micro3_res8 26,295).

No source default was flipped: `P11_ATTN_MICRO` still defaults to 0 (env
read), `P11_ATTN_MICRO_ALIAS` default 1, `P11_ATTN_MICRO_CHUNK` default
unset. P11_ATTN_MICRO=0 path is unchanged (inert alias, anchor byte-identical
to p74/p76: sha256 be08db94…).

Environment actually used for the four gated runs (each single process /
handle / queue; `P10_VSCALE=0.000244140625` exported by the runner;
`P10_USE_FUSED_KV/MLP` unset = default 0):

- `P11_ATTN_MICRO=0 bash ./p81_run_cell.sh p81_m0_step1 600 1 res_multistep 8192`
- `P11_ATTN_MICRO=1 bash ./p81_run_cell.sh p81_m1_alias_step1 600 1 res_multistep 0`
- `P11_ATTN_MICRO=3 bash ./p81_run_cell.sh p81_m3_alias_step1 600 1 res_multistep 0`
- `P11_ATTN_MICRO=1 bash ./p81_run_cell.sh p81_m1_alias_res8 900 8 res_multistep 0`

All four: GATE PASS (rc=0, resets 0->0, oops 0->0, oom 0->0, zombies 0->0,
healthy 3->3). B0 tiny-S smoke (`p74_smoke.py` LIBS -> p81 lib, S=128, M=2,
chunk=0): micro 0/1/3 outputs bit-identical, ws 28.9 MiB for all (alias
effective; p74 micro1/3 had 34.2).
