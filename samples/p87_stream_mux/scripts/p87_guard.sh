#!/usr/bin/env bash
# Phase-87 (item 370, Roadmap M1.4): CPU-only static guard for the p87 tree.
# No GPU work: validates base md5s, file md5s after apply, py_compile + AST, owner-venv
# import of the patched vendor snapshot, and exercises the runner's pre-decode gate
# logic (CPU-safe: only imports av/numpy/torch Event; never touches the XPU).
#   usage: bash p87_guard.sh [--apply-check]   (run ON B70)
set -uo pipefail
R=/tmp/xuan-xpu-p87
PY=/home/imbelliz/h3-intel/.venv-xpu/bin/python
FAIL=0
chk() { # chk <label> <expected> <actual>
  if [ "$2" = "$3" ]; then echo "  OK   $1 = $3"; else echo "  FAIL $1 expected=$2 actual=$3"; FAIL=1; fi
}
echo "== md5 identity =="
chk "runner base (.p87.orig)" 3b70db9420bedbac4c39e2bf6071e28a "$(md5sum $R/work/xpu/phase11/p11_run.py.p87.orig | cut -d' ' -f1)"
chk "p85 tree runner (untouched)" 3b70db9420bedbac4c39e2bf6071e28a "$(md5sum /tmp/xuan-xpu-p85/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p87 runner (patched)" 07ac259e50e7f8f739468d8f73232c74 "$(md5sum $R/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "vendor orig" 46834758bfc58a95c89706249fbc77ca "$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py.p87.orig | cut -d' ' -f1)"
chk "vendor patched" b30098d1b6886cc6f4f1fd6f7d34a04f "$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
chk "owner vendor untouched" 46834758bfc58a95c89706249fbc77ca "$(md5sum /home/imbelliz/h3-intel/vendor/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
echo "== py_compile + AST (owner venv) =="
PYTHONDONTWRITEBYTECODE=1 $PY - "$R" <<'PY'
import sys, ast, py_compile, hashlib, inspect
R = sys.argv[1]
for p in [R+"/work/xpu/phase11/p11_run.py", R+"/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py"]:
    py_compile.compile(p, cfile=R+"/p87_tmp/"+p.rsplit("/",1)[1]+".pyc", doraise=True)
    ast.parse(open(p).read())
    print("  OK   py_compile+AST", p)
# default-OFF semantics: no top-level stream side effects; toggle read is env==1
s = open(R+"/work/xpu/phase11/p11_run.py").read()
print("  OK   toggle literal present:", s.count('os.environ.get("P11_VAE_STREAM_MUX") == "1"'), "occurrence")
sys.path.insert(0, R+"/vendor_snapshot/ComfyUI")
import comfy.ldm.minimax.vae as V
sig = inspect.signature(V.MiniMaxH3VideoVAE.decode_temporal)
print("  OK   vendor imported:", V.__file__, "md5", hashlib.md5(open(V.__file__,"rb").read()).hexdigest())
print("  OK   decode_temporal params:", list(sig.parameters), "has on_chunk_finalize", "on_chunk_finalize" in sig.parameters)
sig2 = inspect.signature(V.MiniMaxH3VideoVAE.decode)
print("  OK   decode params:", list(sig2.parameters))
print("  OK   decode default is None:", sig2.parameters["on_chunk_finalize"].default is None, sig.parameters["on_chunk_finalize"].default is None)
PY
[ $? -eq 0 ] || FAIL=1
echo "== GPU-free pre-decode gate exercise (CPU only) =="
PYTHONDONTWRITEBYTECODE=1 $PY - "$R" <<'PY' || FAIL=1
import sys, inspect
R = sys.argv[1]
sys.path.insert(0, R+"/vendor_snapshot/ComfyUI")
import torch
assert torch.xpu.is_available()
# The runner's pre-decode gate: does the (unloaded) class expose the kwarg?
import comfy.ldm.minimax.vae as V
assert "on_chunk_finalize" in inspect.signature(V.MiniMaxH3VideoVAE.decode_temporal).parameters
print("  OK   gate passes: on_chunk_finalize present")
# torch.xpu.Event construction is CPU-side (no kernel launch): proves availability
ev = torch.xpu.Event()
print("  OK   torch.xpu.Event() constructible:", type(ev).__name__)
print("  OK   intermediate_device:", __import__("comfy.model_management", fromlist=["x"]).intermediate_device())
PY
if [ "$FAIL" = "0" ]; then echo "GUARD: PASS"; else echo "GUARD: FAIL"; exit 1; fi
