# Phase 20 GPU smoke (synthetic data, small shapes)

| file | contents |
|---|---|
| `logs/smoke_elementwise_output.txt` | `xpu-elementwise` GPU smoke: 14/14 PASS (see report §3) |
| `logs/smoke_fusion_output.txt` | `xpu-fusion` GPU smoke: 7/7 PASS |
| `logs/smoke_attn_crash.txt` | `xpu-bf16-attn` smoke crash + xe engine reset lines (the stop event) |
| `logs/b70_safety_after_attn_crash.txt` | B70 xpu-smi / uptime / docker / dmesg snapshot right after the attn crash |
| `logs/b70_safety_final.txt` | B70 final state (10:31 UTC): GPU idle, 0 zombie, 3 healthy containers, Engine reset count 21 |
| `sync_snapshot_p20.sh` | copy `xpu/phase20/snapshot/` -> B70 `/tmp/xuan-xpu-p20` |
| `build_smoke_p20.sh` | compile the smoke binaries on B70 with `icpx -fsycl` |
| `run_smoke_p20.sh` | run one smoke binary with pre/post xpu-smi / dmesg / zombie checks |

No owner weights, no model files, no large shapes. One process, one queue,
device pointers only, <= 98,304 work-items per launch, VRAM < 2 GiB.

## Cleanup / note (10:31 UTC, after coordinator instruction)

- B70 `/tmp/xuan-xpu-p20`, `/tmp/smoke_{attn,elementwise,fusion}`, snapshot tarballs and
  API-probe scratch were removed; kept `/tmp/p20_{el,fusion,attn}.log`. Workspace
  `xpu/phase20/snapshot/` is the only snapshot source now — re-sync with
  `sync_snapshot_p20.sh` and rebuild with `build_smoke_p20.sh` before any re-run.
- **No GPU test was run after the 10:25 UTC stop.** A CPU-only g++ run of the
  `bf16_flash_reference_f32` math on the same synthetic data (S=64,H=2,D=64) completed
  (sum = 6.482669, n = 8192, no crash) — so the crash is not in the host reference math
  itself; the suspicion remains the new kernel's SLM/launch configuration (see
  `XPU_PORT_PHASE20.md` §2.5.2).
