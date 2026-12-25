# phase42 patches — standalone pipeline Stage A + staged staging (CPU-only)

Relative to the phase 40 snapshot (`/tmp/xuan-xpu-p40/snap`, the 29-module
phase-40 mixed snapshot), apply with `patch -p1 < p42_pipeline_stages.patch`
from the snapshot root (contains `xpu-pipeline/`, `xpu-pipeline-integration/`,
`xpu-cli-runner/`, `xpu-superbuild/`).

| patch | scope | notes |
|---|---|---|
| `p42_pipeline_stages.patch` | xpu-pipeline (new `pipeline_stages.hpp/.cpp`, new `stage_plan_manager.hpp/.cpp`, modified `xpu_pipeline.cpp`, `CMakeLists.txt`), xpu-pipeline-integration (`CMakeLists.txt`, new `tests/test_pipeline_stages.cpp`), xpu-cli-runner (`src/cli_runner.cpp`), xpu-superbuild (`CMakeLists.txt`) | Stage A contract + staged VRAM plan + stage transition state machine + DiT placeholder + VAE adapter seams; CLI `--use-real-modules` spec fix; ctest registration |

Verified on B70: `patch -p1 --dry-run` on a clean copy of the phase 40
snapshot → rc 0 (all 10 files check OK). Host build rc 0, ctest 21/21 pass
(20 original + new `xpu_pipeline_stages_test`, 115 assertions). No GPU, no
real weights. No commit.
