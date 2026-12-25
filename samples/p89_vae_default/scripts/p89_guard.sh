#!/usr/bin/env bash
# Phase-89 (item 390, Roadmap M1.4 close-out): CPU-only static guard for the p89 tree
# (= p88 tree + default-ON flip for P11_VAE_STREAM_MUX / P11_VAE_ASYNC_IO / P11_VAE_AUDIO_THREAD).
# No GPU work: validates base md5s, file md5s after apply, py_compile + AST, owner-venv
# import of the patched vendor snapshot, the P87.1 callback binding, the default-ON toggles
# (and the explicit =0 opt-out), and exercises the pre-decode gate logic (CPU-safe).
#   usage: bash p89_guard.sh   (run ON B70)
set -uo pipefail
R=/tmp/xuan-xpu-p89
PY=/home/imbelliz/h3-intel/.venv-xpu/bin/python
FAIL=0
chk() { # chk <label> <expected> <actual>
  if [ "$2" = "$3" ]; then echo "  OK   $1 = $3"; else echo "  FAIL $1 expected=$2 actual=$3"; FAIL=1; fi
}
echo "== md5 identity =="
chk "runner base (.p87.orig)" 3b70db9420bedbac4c39e2bf6071e28a "$(md5sum $R/work/xpu/phase11/p11_run.py.p87.orig | cut -d' ' -f1)"
chk "runner pre-fix (.p87.1.orig = p87 tree)" 07ac259e50e7f8f739468d8f73232c74 "$(md5sum $R/work/xpu/phase11/p11_run.py.p87.1.orig | cut -d' ' -f1)"
chk "runner p88 validated (.p88.orig)" a9289b8cedf028956419b3f2d5db4818 "$(md5sum $R/work/xpu/phase11/p11_run.py.p88.orig | cut -d' ' -f1)"
chk "p88 tree runner (validated, untouched)" a9289b8cedf028956419b3f2d5db4818 "$(md5sum /tmp/xuan-xpu-p88/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p87 tree runner (untouched)" 07ac259e50e7f8f739468d8f73232c74 "$(md5sum /tmp/xuan-xpu-p87/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p85 tree runner (untouched)" 3b70db9420bedbac4c39e2bf6071e28a "$(md5sum /tmp/xuan-xpu-p85/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p89 runner (defaults ON, p88 + 6-line flip)" a0e85412d35e126956aa902782c81e97 "$(md5sum $R/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "vendor orig" 46834758bfc58a95c89706249fbc77ca "$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py.p87.orig | cut -d' ' -f1)"
chk "vendor patched" b30098d1b6886cc6f4f1fd6f7d34a04f "$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
chk "owner vendor untouched" 46834758bfc58a95c89706249fbc77ca "$(md5sum /home/imbelliz/h3-intel/vendor/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
chk "libp10dit.so untouched" 7451dda597980f80c4d8cfe64706d4e7 "$(md5sum $R/build/libp10dit.so | cut -d' ' -f1)"
echo "== py_compile + AST (owner venv) =="
PYTHONDONTWRITEBYTECODE=1 $PY - "$R" <<'PY'
import sys, ast, py_compile, hashlib, inspect
R = sys.argv[1]
for p in [R+"/work/xpu/phase11/p11_run.py", R+"/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py"]:
    py_compile.compile(p, cfile=R+"/p89_tmp/"+p.rsplit("/",1)[1]+".pyc", doraise=True)
    ast.parse(open(p).read())
    print("  OK   py_compile+AST", p)
s = open(R+"/work/xpu/phase11/p11_run.py").read()
# --- P89 default-ON toggles: unset -> ON, explicit "0" -> OFF, anything else -> ON ---
n_sm = s.count('os.environ.get("P11_VAE_STREAM_MUX", "1") != "0"')
n_ai = s.count('os.environ.get("P11_VAE_ASYNC_IO", "1") != "0"')
n_at = s.count('os.environ.get("P11_VAE_AUDIO_THREAD", "1") != "0"')
n_tm = s.count('os.environ.get("P11_VAE_TIMERS") == "1"')
print("  OK   default-ON literals: stream_mux", n_sm, "async_io", n_ai, "audio_thread", n_at, "; timers default-off", n_tm)
assert n_sm == 1 and n_ai == 1 and n_at == 1 and n_tm == 1, "default-ON literals missing"
assert 'os.environ.get("P11_VAE_STREAM_MUX") == "1"' not in s
assert '_stream_req = os.environ.get("P11_VAE_STREAM_MUX", "1") != "0"' in s
# --- P87.1 binding order still intact ---
assert s.count('_on_chunk = _on_chunk_finalize') == 1, "P87.1 binding missing"
i_bind = s.index('_on_chunk = _on_chunk_finalize')
i_wrap = s.index('def _decode_with_cb')
i_def = s.index('def _on_chunk_finalize')
i_call = s.index('on_chunk_finalize=_on_chunk)')
print("  OK   P87.1 bind idx", i_bind, "< wrapper idx", i_wrap, "< call idx", i_call, "and > def", i_def, ":",
      bool(i_def < i_bind < i_wrap < i_call))
assert i_def < i_bind < i_wrap < i_call
print("  OK   P87.1 batch: _on_chunk = None (init) count:", s.count('    _on_chunk = None'))
# --- fail-closed fallback still present (default ON must never emit a broken file) ---
for needle in ['stream_mux_fell_back', 'os.remove(out_mp4)', '_mux_legacy_whole(fr, audio_wav)', 'stream mux: DISABLED (fail-closed',
               'stream mux FAILED -> legacy whole-file fallback', 'stream consumer did not finish (join timeout)']:
    assert needle in s, needle
    print("  OK   fail-closed present:", needle)
# --- the only textual delta vs p88 is the toggle block (no other code change) ---
import difflib
p88 = open(R+"/work/xpu/phase11/p11_run.py.p88.orig").read()
d = [l for l in difflib.unified_diff(p88.splitlines(), s.splitlines(), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
print("  OK   diff vs p88 =", len(d), "lines (5 old + 7 new expected):", len([l for l in d if l.startswith("-")]), "removed,", len([l for l in d if l.startswith("+")]), "added")
assert len([l for l in d if l.startswith("-")]) == 5 and len([l for l in d if l.startswith("+")]) == 7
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
