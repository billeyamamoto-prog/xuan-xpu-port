# Phase 92 (item 420) patches — FIX-1 applied to the p92 tree + Stage-A 1-step velocity A/B

Uncommitted. B70 tree: `/tmp/xuan-xpu-p92` (copy of p91; p91/p90/p89/p82/p75 untouched).
NIMNIM originals stay read-only under `/home/node/.orca/bots/nimnim/xpu-dit-attn-flash/`.

## Files

| file | md5 | purpose |
|---|---|---|
| `p11_spectral_p91fix_p11run.patch` | f1bad4b7f204a73979f479355cf7b151 | NIMNIM FIX-1 patch (verbatim copy; read-only original). Base layout `pre2/xpu/phase11/p11_run.py`; applies with `git apply -p1` at a root containing `xpu/phase11/p11_run.py` (p91 runner 4f4c518a…). |
| `test_spectral_p91_py.py` | ddd348cf1cef9474b4ba3bb2870d0c12 | NIMNIM host tests 8/8 (verbatim copy; PASS on B70 owner venv). |
| `p92_fix1_and_dump_p11run.diff` | 576cc328fbf58c45d9f9729f0d78d678 | p91 runner (4f4c518a) → p92 runner (dafb1dc8): FIX-1 + NIMNIM knobs + Phase-92 read-only dumps (`xv_full/ma_full/xv_low/ma_low_s<i>.f32`) + vrows dump `astype` fix. 12 removed / 78 added. `git apply -p1` verified → dafb1dc8. |
| `p11_run.p92.py.final` | dafb1dc8b26ab319c920038792ed9d5c | Final p92 runner copy (byte-reference). |
| `p92_selftest_runner.py` | 478094e0043b13e2961049daeabb517a | CPU-only static + mock-lib self-test (SELFTEST-P92: PASS). |
| `p92_run_ab1.sh` | 6609b1167dfd25b9a2bc0624c91b8cea | Gated 1-step A/B run script (spectral off|on only; P11_SPECTRAL_DUMP forced; timeout 600 s INT + 45 s grace; single process; baseline-clean check; no retry). |
| `p92_ab1_metrics.py` | 81fdd33dcca3f9dc37105656a4480c65 | CPU A/B metrics: eps0, tent-LPF band split, per-frame/per-channel, audio stats, NIMNIM thresholds. |

## Reproduce (B70)

```
cd /tmp/xuan-xpu-p92
/home/imbelliz/h3-intel/.venv-xpu/bin/python test_spectral_p91_py.py        # 8/8
/home/imbelliz/h3-intel/.venv-xpu/bin/python test_spectral_host_py.py       # 13/13
/home/imbelliz/h3-intel/.venv-xpu/bin/python p92_selftest_runner.py         # SELFTEST-P92: PASS
/home/imbelliz/h3-intel/.venv-xpu/bin/python p91_selftest_runner.py         # SELFTEST-RUNNER: PASS
# A/B (two 1-step gated runs; each ~19–37 s wall)
bash ./p92_run_ab1.sh spectral_ab1_off     600 1 res_multistep off
bash ./p92_run_ab1.sh spectral_ab1_on_fix1 600 1 res_multistep on
/home/imbelliz/h3-intel/.venv-xpu/bin/python p92_ab1_metrics.py \
  --off-dir runs/spectral_ab1_off/dump --on-dir runs/spectral_ab1_on_fix1/dump \
  --out runs/p92_ab1_metrics.json
```

## Notes

- `p92_run_ab1.sh` keeps the p91 `off` latents-sha parity gate (a211c114 = 8-step anchor) → a 1-step
  `off` run reports `GATE: FAIL` **only** for that parity line; health gates (rc, resets, oops, oom,
  zombies, healthy, finite, log) all PASS. Extend the gate to `steps==8` in Phase 93.
- vrows dump bug (NIMNIM patch): `vrows.astype(np.float32)` on a torch tensor raises → caught by the
  fail-closed `except` → full-res fallback (only when `P11_SPECTRAL_DUMP` is set). Fixed in the p92 diff.
- Results: `XPU_PORT_PHASE92.md`, samples in `samples/p92_spectral_diag/`.
