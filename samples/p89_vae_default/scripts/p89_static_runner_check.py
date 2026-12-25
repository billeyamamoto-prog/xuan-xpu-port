#!/usr/bin/env python3
"""Phase-89 (item 390): CPU-only static check of the p89 runner (default-ON VAE toggles) and
the patched vendor snapshot hook, for the p89 tree (/tmp/xuan-xpu-p89).
No model load, no GPU work.

Proves with plain Python (no XPU kernel launch):
  * the P89 default-ON flip is the ONLY delta vs the validated p88 runner: unset env ->
    P11_VAE_STREAM_MUX / P11_VAE_ASYNC_IO / P11_VAE_AUDIO_THREAD ON; explicit "0" -> OFF;
    P11_VAE_TIMERS stays default OFF;
  * the P87.1 binding `_on_chunk = _on_chunk_finalize` is still placed after the definition
    and before the decode wrapper, and the wrapper passes on_chunk_finalize=_on_chunk;
  * the vendor snapshot decode_temporal still invokes the hook when the callback is non-None;
  * the fail-closed fallback (legacy whole-file mux) is still present for a failed stream.
usage: python3 p89_static_runner_check.py [/tmp/xuan-xpu-p89]
"""
import ast, sys, inspect, difflib, os

R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p89"
src = open(R + "/work/xpu/phase11/p11_run.py").read()
vae = open(R + "/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py").read()
ok = True


def chk(name, cond, detail=""):
    global ok
    print(("  OK   " if cond else "  FAIL ") + name + ((" = " + detail) if detail else ""))
    ok = ok and bool(cond)


# --- defaults (text-level; the env lookup never runs at import time) ---
chk("default-ON: stream_mux", src.count('os.environ.get("P11_VAE_STREAM_MUX", "1") != "0"') == 1)
chk("default-ON: async_io", src.count('os.environ.get("P11_VAE_ASYNC_IO", "1") != "0"') == 1)
chk("default-ON: audio_thread", src.count('os.environ.get("P11_VAE_AUDIO_THREAD", "1") != "0"') == 1)
chk("timers stays default OFF", src.count('os.environ.get("P11_VAE_TIMERS") == "1"') == 1)
chk("no old ==\"1\" stream literal remains", 'os.environ.get("P11_VAE_STREAM_MUX") == "1"' not in src)

# --- semantics: unset -> ON, "0" -> OFF, "1" -> ON, other -> ON (same expression as the runner) ---
def _sem(env):
    return env.get("P11_VAE_STREAM_MUX", "1") != "0", env.get("P11_VAE_ASYNC_IO", "1") != "0", env.get("P11_VAE_AUDIO_THREAD", "1") != "0"
chk("semantics: unset -> (True, True, True)", _sem({}) == (True, True, True))
chk("semantics: all =0 -> (False, False, False)", _sem({"P11_VAE_STREAM_MUX": "0", "P11_VAE_ASYNC_IO": "0", "P11_VAE_AUDIO_THREAD": "0"}) == (False, False, False))
chk("semantics: all =1 -> (True, True, True)", _sem({"P11_VAE_STREAM_MUX": "1", "P11_VAE_ASYNC_IO": "1", "P11_VAE_AUDIO_THREAD": "1"}) == (True, True, True))
chk("semantics: mixed =0 -> only the =0 one off", _sem({"P11_VAE_STREAM_MUX": "0"}) == (False, True, True))

# --- the only delta vs the validated p88 runner: the toggle block ---
p88 = open(R + "/work/xpu/phase11/p11_run.py.p88.orig").read()
d = [l for l in difflib.unified_diff(p88.splitlines(), src.splitlines(), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
chk("diff vs p88 = 5 removed + 7 added lines", len([l for l in d if l.startswith("-")]) == 5 and len([l for l in d if l.startswith("+")]) == 7)
chk("all changed lines belong to the toggle block", all(("P11_VAE_") in l or "P89" in l or "P11_VAE_TIMERS" in l or "P84 VAE-stage toggles" in l or "P11_VAE_STREAM_MUX\"" in l or "fail-closed" in l or "fallback to the legacy" in l or "measurement switch" in l or "stay" in l for l in d))

# runner binding order
i_def = src.index("def _on_chunk_finalize")
i_bind = src.index("_on_chunk = _on_chunk_finalize")
i_wrap = src.index("def _decode_with_cb")
i_call = src.index("on_chunk_finalize=_on_chunk)")
chk("P87.1: _on_chunk_finalize defined before binding", i_def < i_bind, f"{i_def} < {i_bind}")
chk("P87.1: binding before wrapper/call", i_bind < i_wrap < i_call, f"{i_bind} < {i_wrap} < {i_call}")
chk("P87.1: one binding site", src.count("_on_chunk = _on_chunk_finalize") == 1)
chk("fail-closed init still `_on_chunk = None`", "    _on_chunk = None\n" in src)
chk("wrapper passes kwarg", "on_chunk_finalize=_on_chunk" in src)
chk("fail-closed fallback present", all(n in src for n in ("stream_mux_fell_back", "os.remove(out_mp4)", "_mux_legacy_whole(fr, audio_wav)")))
chk("pre-decode fail-closed DISABLED path present", "stream mux: DISABLED (fail-closed" in src)

# the hook in the vendor snapshot: must be invoked (not None-guarded out when callback given)
hook = "if on_chunk_finalize is not None:"
chk("vendor decode_temporal guards hook on non-None callback", vae.count(hook) >= 1,
    f"{vae.count(hook)} occurrences")
chk("vendor hook calls on_chunk_finalize(dec, write_pos)", "on_chunk_finalize(dec, write_pos)" in vae)
chk("vendor decode_temporal kwarg present", "def decode_temporal(self, z, output_buffer=None, on_chunk_finalize=None):" in vae)
chk("vendor decode forwards callback", "return self.decode_temporal(z, output_buffer, on_chunk_finalize)" in vae)
chk("decode default None (off path byte-identical)", "output_buffer=None, on_chunk_finalize=None" in vae)
# AST parse both
ast.parse(src); ast.parse(vae)
chk("AST parse runner + vendor", True)

# optional: import the vendor snapshot (CPU-side class only) to confirm the signature
sys.path.insert(0, R + "/vendor_snapshot/ComfyUI")
try:
    import comfy.ldm.minimax.vae as V
    sig = inspect.signature(V.MiniMaxH3VideoVAE.decode_temporal)
    chk("vendor import: on_chunk_finalize kwarg", "on_chunk_finalize" in sig.parameters, str(list(sig.parameters)))
    chk("vendor import: default None", sig.parameters["on_chunk_finalize"].default is None)
except Exception as e:  # pragma: no cover
    chk("vendor import", False, repr(e))
print("STATIC-RUNNER-CHECK:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
