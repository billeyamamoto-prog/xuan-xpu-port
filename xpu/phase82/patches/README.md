# Phase 82 patches / diffs — default `P11_ATTN_MICRO=1` (+ B3 micro3+alias 8-step)

Phase 82 (item 310, Roadmap M1.3 follow-up): flip the p10 `P11_ATTN_MICRO`
**default** from 0 to **1** (bit 1 only; `P11_ATTN_MICRO_ALIAS` default 1 and
`P11_ATTN_MICRO_CHUNK` unset keep their Phase-55b meaning) on the p81 tree
copied to `/tmp/xuan-xpu-p82`; rebuild + preflight; two gated 8-step full-cell
runs (default micro1+alias without env; B3 `P11_ATTN_MICRO=3` + chunk 8192).
`/tmp/xuan-xpu-p81` (and p75) untouched; no commit.

Files here:

- `p82_p11_attn_micro_default1_all.patch` (md5 `a2e847bd23b9ec3dee55a576923651ec`)
  — the **only source change** of this phase: p81 → p82 `src/` diff for
  `p11_attn_micro.cpp` + `p11_attn_micro.hpp` (2 files, 3 hunks, 53 lines).
  - `p11_attn_micro.hpp`: adds `constexpr int kMicroDefault = 1;` (bit 1 only,
    NOT bit 2) and updates the `micro_flags()` comment (default ON = bit 1;
    explicitly `0`/≤0 = off = old path).
  - `p11_attn_micro.cpp` `micro_flags()`: env unset → `return kMicroDefault;`
    (1); env set → `v > 0 ? v & 3 : 0` exactly as before. `micro_alias()`
    (default 1) and `micro_chunk_override()` (unset → 0) unchanged; no kernel,
    no p10_long_dit.cpp change, no validated dense path change.
  - md5 before → after: `p11_attn_micro.cpp 078a63e494967905c75e4b125a49fed8 →
    a16ff95f999ac2be0e1fdd90cac661b8`; `p11_attn_micro.hpp
    c562e97e24d14d8a9c69c51ea02d421f → 47d1753b339022801293a640d1060190`;
    `p10_long_dit.cpp 53f5b71f18480dcb304ff926354b3682` (unchanged).
  - libp10dit.so md5 `7e504f86eab4915b77666a983e77d34f` (p81) → **`7451dda5
    97980f80c4d8cfe64706d4e7`** (p82; same 1,728,976 B; rc=0, 0 errors, the
    same 4 existing warnings).
- `p82_build.sh` / `p82_build.sh.diff` — p81_build.sh copy for p82
  (R=/tmp/xuan-xpu-p82, logs p82_build_p10.log / p82_build_p6.log; same icpx
  flags).
- `p82_run_cell.sh` / `p82_run_cell.sh.diff` — p81_run_cell.sh copy for p82
  (R=/tmp/xuan-xpu-p82, `--name xuan_p82_<tag>`, leftover label p82; gating
  logic unchanged). `P11_ATTN_MICRO` unset now means lib default 1.
- `p82_mon_summ.py` / `p82_mon_summ.py.diff` — p81_mon_summ.py copy (same
  parser incl. `vram_top3_mib`; docstring only).
- `p82_micro_flags_check.py` — ctypes check of the lib's exported
  `p11micro::micro_flags()/micro_alias()/micro_chunk_override()` (unset → 1;
  "0"→0, "1"→1, "2"→2, "3"→3, "4"→0, "5"→1, "-1"/"abc"/""→0; alias 1/0/1;
  chunk override 0/8192/0/0). Result on p82 lib: ALL PASS; on the p81 lib the
  default case is 0 (old behavior).
- `p82_ws_probe.py` — reset-only probe (open+reset(S=37740, M=2, chunk 0) +
  mem_info, no forward) showing p10_reset's chosen chunk from the ws size:
  unset/1/3+CHUNK=8192/0 → ws 2,808.2 MiB (chunk 8192); `MICRO=3` (chunk
  default) → ws 4,180.3 MiB (chunk 16384 + alias).

Environment actually used for the two gated 8-step runs (each single process /
handle / queue, `P10_VSCALE=0.000244140625` exported by the runner,
`P10_USE_FUSED_KV/MLP` unset = 0, timeout 900 s INT + 45 s grace, no retry):

- Run 1 (default): `env -u P11_ATTN_MICRO -u P11_ATTN_MICRO_ALIAS
  -u P11_ATTN_MICRO_CHUNK bash ./p82_run_cell.sh p82_default_res8 900 8
  res_multistep 0` → GATE PASS.
- Run 2 (B3): `env -u P11_ATTN_MICRO_ALIAS -u P10_USE_FUSED_KV
  -u P10_USE_FUSED_MLP P11_ATTN_MICRO=3 P11_ATTN_MICRO_CHUNK=8192 bash
  ./p82_run_cell.sh p82_m3_alias_chunk8192_res8 900 8 res_multistep 0` →
  GATE PASS.
