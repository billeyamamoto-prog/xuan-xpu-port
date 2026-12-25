# samples/p82_default_micro — Phase 82 (item 310): default `P11_ATTN_MICRO=1` + B3 micro3+alias

Phase 82 report: `XPU_PORT_PHASE82.md`. Patches: `xpu/phase82/patches/`.
B70 trees: `/tmp/xuan-xpu-p82` (from `cp -a /tmp/xuan-xpu-p81`; p81/p75
untouched), libp10dit.so md5 `7451dda597980f80c4d8cfe64706d4e7`.

Not copied here (B70 only, kept in `/tmp/xuan-xpu-p82`): the 84 MB `runs/*`
directories (mon.log / host_mem.log raw 2 s samples, `out/final_latents.pt`),
`build/`, `src/`, `site/`, `te_124f/`. `final_latents.pt` is not committed
(sha256 a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0 for
both runs).

## logs/
- `p82_build_p10.log`, `p82_build_p6.log` — icpx builds (rc=0, 0 errors, 4
  existing warnings in p10; 0 in p6).
- `p82_micro_flags_check.log` — lib-level ctypes check of the default and
  override semantics (ALL PASS; default flags=1, alias=1, chunk_override=0 →
  chunk 8192).
- `p82_smoke_default.log`, `p82_smoke_m0.log`, `p82_smoke_m1.log` — tiny-S
  ABI smoke (S=128, single process, p74_smoke.py, p82 lib): no-env default is
  bit-identical to explicit `P11_ATTN_MICRO=0` and `=1`; ws 28.9 MiB (alias
  effective vs the 34.2 MiB pre-alias p74 smoke). The p82 smoke payload differs
  from the p81 B0 smoke files in every byte, although the p82 no-env / m0 / m1
  outputs are byte-identical to each other — the p81 smoke ABI path is not
  reproducible byte-for-byte across libs (not a parity gate; the 8-step
  bit-identical gate is the real gate).
- `p82_ws_probe_{unset,0,1,3,3c8192}.log` — reset-only probes at S=37740,
  M=2, chunk_rows=0 (no forward): unset/0/1/3c8192 → ws 2,808.2 MiB (chunk
  8192); `P11_ATTN_MICRO=3` (chunk default) → ws 4,180.3 MiB (chunk 16384 +
  alias).
- `p82_health_{baseline,between,final,final2}.out` — xpu-smi / dmesg / docker
  health snapshots (resets=0, oops=0, oom=0, zombies=0, healthy=3, GPU idle
  228 MiB, host avail ~29 GiB, uptime continuous).

## runs/
- `p82_default_res8/` — Run 1: gated 8-step full-cell (1344×768, 124f, S=37740,
  seed 4242, res_multistep, `--stage dit`, chunk arg 0), **no P11_ATTN_MICRO
  env** (env snapshot: `<unset>` ×3) → lib default micro=1 + alias 1 + chunk
  8192. GATE PASS. forward avg 25,137.2 ms/step; attn 16,928.4 / kv 3,423.6 /
  mlp 3,409.0 / upload 38.5 / final 82.8 / embed 177.0 (ms/step); VRAM peak
  24,491 MiB; host avail min 27,487; power peak 395 W; latents sha256
  `a211c114…` = p81 B2 = p75 old_res8 bit-identical (relL2 0, cos 1,
  max_abs 0, finite).
- `p82_m3_alias_chunk8192_res8/` — Run 2 (B3): same cell with
  `P11_ATTN_MICRO=3 P11_ATTN_MICRO_CHUNK=8192` (alias unset → default 1)
  → chunk 8192 (ws 2,808.2 MiB) + bit1+bit2. GATE PASS. forward avg 25,177.2
  ms/step; attn 16,960.0 / kv 3,427.5 / mlp 3,411.6 / upload 38.7 / final 82.7
  / embed 176.5; VRAM peak 24,491 MiB; host avail min 27,391; power peak
  403 W; latents sha256 `a211c114…` bit-identical to Run 1 / p81 B2 / p75
  anchors.

Each run dir: `env_snapshot.txt`, `gate.log`, `rc.txt`, `wall.txt`, `run.log`,
`mon_summary.json`, `out/timings_dit.json`, `latents_cmp_*.json`.
