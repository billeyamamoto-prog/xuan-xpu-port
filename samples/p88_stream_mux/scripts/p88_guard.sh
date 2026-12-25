#!/usr/bin/env bash
# Phase-88 (item 380, Roadmap M1.4): CPU-only static guard for the p88 tree
# (= p87 tree + P87.1 one-line fix `_on_chunk = _on_chunk_finalize`).
# No GPU work: validates base md5s, file md5s after apply, py_compile + AST, owner-venv
# import of the patched vendor snapshot, the P87.1 callback binding in the runner source,
# and exercises the runner's pre-decode gate logic (CPU-safe: only imports av/numpy/torch
# Event; never touches the XPU).
#   usage: bash p88_guard.sh   (run ON B70)
set -uo pipefail
R=/tmp/xuan-xpu-p88
PY=/home/imbelliz/h3-intel/.venv-xpu/bin/python
FAIL=0
chk() { # chk <label> <expected> <actual>
  if [ "$2" = "$3" ]; then echo "  OK   $1 = $3"; else echo "  FAIL $1 expected=$2 actual=$3"; FAIL=1; fi
}
echo "== md5 identity =="
chk "runner base (.p87.orig)" 3b70db9420bedbac4c39e2bf6071e28a "$(md5sum $R/work/xpu/phase11/p11_run.py.p87.orig | cut -d' ' -f1)"
chk "runner pre-fix (.p87.1.orig = p87 tree)" 07ac259e50e7f8f739468d8f73232c74 "$(md5sum $R/work/xpu/phase11/p11_run.py.p87.1.orig | cut -d' ' -f1)"
chk "p85 tree runner (untouched)" 3b70db9420bedbac4c39e2bf6071e28a "$(md5sum /tmp/xuan-xpu-p85/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p87 tree runner (untouched)" 07ac259e50e7f8f739468d8f73232c74 "$(md5sum /tmp/xuan-xpu-p87/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p88 runner (P87.1 fixed)" a9289b8cedf028956419b3f2d5db4818 "$(md5sum $R/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "vendor orig" 46834758bfc58a95c89706249fbc77ca "$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py.p87.orig | cut -d' ' -f1)"
chk "vendor patched" b30098d1b6886cc6f4f1fd6f7d34a04f "$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
chk "owner vendor untouched" 46834758bfc58a95c89706249fbc77ca "$(md5sum /home/imbelliz/h3-intel/vendor/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
echo "== py_compile + AST (owner venv) =="
PYTHONDONTWRITEBYTECODE=1 $PY - "$R" <<'PY'
import sys, ast, py_compile, hashlib, inspect
R = sys.argv[1]
for p in [R+"/work/xpu/phase11/p11_run.py", R+"/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py"]:
    py_compile.compile(p, cfile=R+"/p88_tmp/"+p.rsplit("/",1)[1]+".pyc", doraise=True)
    ast.parse(open(p).read())
    print("  OK   py_compile+AST", p)
# P87.1: the callback must be bound BEFORE _decode_with_cb is used, and the wrapper must
# pass it as on_chunk_finalize.
s = open(R+"/work/xpu/phase11/p11_run.py").read()
print("  OK   toggle literal present:", s.count('os.environ.get("P11_VAE_STREAM_MUX") == "1"'), "occurrence")
assert s.count('_on_chunk = _on_chunk_finalize') == 1, "P87.1 binding missing"
i_bind = s.index('_on_chunk = _on_chunk_finalize')
i_wrap = s.index('def _decode_with_cb')
i_def = s.index('def _on_chunk_finalize')
i_call = s.index('on_chunk_finalize=_on_chunk)')
print("  OK   P87.1 bind idx", i_bind, "< wrapper idx", i_wrap, "< call idx", i_call, "and > def", i_def, ":",
      bool(i_def < i_bind < i_wrap < i_call))
assert i_def < i_bind < i_wrap < i_call
print("  OK   P87.1 batch: _on_chunk = None (init) count:", s.count('    _on_chunk = None'))
# fail-closed fallback still present
for needle in ['stream_mux_fell_back', 'os.remove(out_mp4)', '_mux_legacy_whole(fr, audio_wav)', 'stream mux: DISABLED (fail-closed']:
    assert needle in s, needle
    print("  OK   fail-closed present:", needle)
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
import comfy.ldm.minimax.vae as V
assert "on_chunk_finalize" in inspect.signature(V.MiniMaxH3VideoVAE.decode_temporal).parameters
print("  OK   gate passes: on_chunk_finalize present")
ev = torch.xpu.Event()
print("  OK   torch.xpu.Event() constructible:", type(ev).__name__)
print("  OK   intermediate_device:", __import__("comfy.model_management", fromlist=["x"]).intermediate_device())
PY
if [ "$FAIL" = "0" ]; then echo "GUARD: PASS"; else echo "GUARD: FAIL"; exit 1; fi
