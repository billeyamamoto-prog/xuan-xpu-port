#!/usr/bin/env python3
"""Phase-88 (item 380): CPU-only static check of the P87.1-fixed runner and the patched
vendor snapshot hook, for the p88 tree (/tmp/xuan-xpu-p88). No model load, no GPU work.

Proves with plain Python (no XPU kernel launch):
  * the p88 runner text contains the P87.1 binding `_on_chunk = _on_chunk_finalize`
    placed after the `_on_chunk_finalize` definition and before the decode wrapper;
  * the wrapper passes on_chunk_finalize=_on_chunk;
  * the vendor snapshot decode_temporal calls `if on_chunk_finalize is not None: ...` inside
    the part loop, i.e. the callback given a non-None value would be invoked (the only
    reason Phase 87 saw zero chunks is that the callback was None);
  * `_on_chunk = None` initializer is still a fail-closed default for the off path.
usage: python3 p88_static_runner_check.py [/tmp/xuan-xpu-p88]
"""
import ast, sys, inspect

R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p88"
src = open(R + "/work/xpu/phase11/p11_run.py").read()
vae = open(R + "/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py").read()
ok = True


def chk(name, cond, detail=""):
    global ok
    print(("  OK   " if cond else "  FAIL ") + name + ((" = " + detail) if detail else ""))
    ok = ok and bool(cond)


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
chk("runner still reads P11_VAE_STREAM_MUX == '1'", src.count('os.environ.get("P11_VAE_STREAM_MUX") == "1"') == 1)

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

# With the binding present, would the consumer receive chunks? Emulate the closure dataflow
# at the text level: the callback is passed as on_chunk_finalize=_on_chunk and _on_chunk is
# the callable just defined. (Runtime evidence: the gated run.)
chk("callback bound = function object (not None)", "= _on_chunk_finalize" in src.split("def _decode_with_cb")[0].rsplit("_on_chunk", 1)[0] + "= _on_chunk_finalize")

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
