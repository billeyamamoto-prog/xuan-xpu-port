# Phase 21 bf16-attn GPU smoke (synthetic data, small shapes)

| file | contents |
|---|---|
| `logs/p21_plan_audit.log` | CPU-only launch-plan audit (`smoke_attn --plan`, no device touch): all 7 tiers accepted with `slm_bytes=0`, cap-probe and D>128 rejected |
| `logs/p21_attn_t1.log` | tier 1 (S=16,H=1,D=16, causal + non-causal): 2 PASS |
| `logs/p21_attn_t2.log` | tier 2 (S=32,H=1,D=32, causal + non-causal): 2 PASS |
| `logs/p21_attn_t3.log` | tier 3 (S=64,H=1,D=64, non-causal): 1 PASS |
| `logs/p21_attn_t4.log` | tier 4 (S=64,H=2,D=64, non-causal — the phase-20 crash shape): 1 PASS |
| `logs/p21_attn_t5.log` | tier 5 (S=256,H=2,D=64, non-causal — phase-21 max): 1 PASS |
| `logs/p21_attn_t6.log` | tier 6 (S=32,H=1,D=128 non-causal + S=64,H=2,D=128 causal): 2 PASS |
| `logs/p21_attn_t7.log` | tier 7 (S=128,H=2,D=128, non-causal): 1 PASS |
| `logs/p21_attn_tier5_all.log` | single-process run of tiers 1–5: 7 PASS / 0 FAIL |
| `logs/p21_build_smoke_attn.log` | icpx -fsycl build log (empty = clean, rc 0) |
| `logs/p21_spirv_audit.txt` | device SPIR-V audit: no Workgroup-storage pointer/variable, no barrier -> 0 SLM |
| `logs/b70_safety_final.txt` | final B70 state after all runs: GPU idle, 0 zombies, owner containers healthy, Engine reset count still 21, no new Oops |
| `logs/p21_incident_timeline.txt` | the two host-user segfaults seen in phase 21 before the host-reference fix (dmesg 94019/94077, both CPU fault, **no** xe reset) |
| `sync_snapshot_p21.sh` | copy `xpu/phase21/snapshot/` -> B70 `/tmp/xuan-xpu-p21` |
| `build_smoke_p21.sh` | compile `smoke_attn` on B70 with `icpx -fsycl` + run the CPU-only plan audit |
| `run_smoke_p21.sh` | run one smoke tier with pre/post xpu-smi / dmesg / zombie checks |

The phase-20 `smoke_attn` crash is covered in `XPU_PORT_PHASE20.md` §4; the
phase-21 fixed kernel + host-reference fix and the tier matrix are in
`XPU_PORT_PHASE21.md`.

No owner weights, no model files, no large shapes. One process, one queue,
device pointers only, <= 98,304 work-items per launch, VRAM < 2 GiB.
