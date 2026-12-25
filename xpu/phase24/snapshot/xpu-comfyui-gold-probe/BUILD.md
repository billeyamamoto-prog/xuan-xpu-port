# Build — xpu-comfyui-gold-probe

Python-only module. No C++ compiler, no DPC++, no B70, no GPU needed to author
or run the host portions. The probe itself runs on CPU or GPU depending on the
torch / ComfyUI configuration on the B70 owner venv.

## 1. Build

There is no compilation step. The module is "built" when the Python files parse
and import cleanly:

```bash
cd /home/node/.orca/bots/bot-2/xpu-comfyui-gold-probe
python3 -c "import ast; ast.parse(open('python/probe_compat.py').read()); ast.parse(open('python/gold_probe.py').read()); ast.parse(open('python/parity_export.py').read())"
echo "parse ok"
```

Optionally verify the safe-import shim imports without ComfyUI/torch:

```bash
python3 python/probe_compat.py 2>&1 | head -20   # prints capability summary if __main__ added
```

## 2. CMakeLists.txt (harness registration)

`CMakeLists.txt` registers this directory as an `xpu-*` module so the
`xpu-validation-harness` discovers it via `discover_modules()`. The harness
treats `build: [python]`, `test: [python]` and skips if Python/test files are
missing or dependencies are unavailable.

```bash
# From the harness dir:
python3 python/harness_core.py --modules xpu-comfyui-gold-probe --build python --test python
```

## 3. Compile status (honest)

No compiler / no B70 / no ComfyUI in this environment. Python syntax is
validated by `ast.parse` (above). The probe is declared and skipped off-B70;
run on the B70 owner venv with ComfyUI + public weights installed.

## 4. Integration into xuan-XPU port

See README.md §3 for harness `config/modules.yaml` entry and the probe /
parity CLI commands. Outputs (`<module>_captured.npz`, `probe_summary.json`,
parity JSON) land in `--out` and feed `xpu-validation-harness/python/
parity_check.py` directly.
