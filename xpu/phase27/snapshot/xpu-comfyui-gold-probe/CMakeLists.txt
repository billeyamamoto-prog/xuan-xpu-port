cmake_minimum_required(VERSION 3.24)
project(xpu_comfyui_gold_probe LANGUAGES NONE)

# Python-only module: no compilation. The xpu-validation-harness discovers this
# directory via `discover_modules()` (any xpu-* dir with python/ or build files)
# and treats build=[python], test=[python].
#
# The harness skips if Python/torch/comfy/gold are unavailable — never crashes.

# Document the expected harness metadata (also in
# xpu-validation-harness/config/modules.yaml):
#
#   - name: xpu-comfyui-gold-probe
#     build: [python]
#     test: [python]
#     needs_weights: true
#     needs_gold: true
#     needs_b70: false
#     needs_ffmpeg: false
#     skip_if: [no_gold]

# Python entry points (discovered by harness_core.py _run_python_test):
#   python/probe_compat.py      safe import shims
#   python/gold_probe.py        main probe (forward hooks, export npz/json)
#   python/parity_export.py     capture vs gold: relL2/maxdiff/shape/dtype/NaN

install(PROGRAMS python/gold_probe.py python/parity_export.py
        DESTINATION bin)
install(DIRECTORY python/ DESTINATION share/xpu-comfyui-gold-probe/python)
