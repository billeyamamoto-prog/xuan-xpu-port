#!/usr/bin/env python3
"""Phase-6 build on B70: a library wrapping the phase-5 DiT + the cond path.

Writes /tmp/xuan-xpu-p6/src with the phase-5 sources plus p6_dit.cpp (the
c-ABI library: p6_open/reset/embed_batch/forward).  See p6_dit.cpp.
SPDX-License-Identifier: Apache-2.0
"""
import os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p6"
os.makedirs(os.path.join(OUT, "src"), exist_ok=True)
for f in os.listdir(SRC):
    if f.startswith("p5_") or f in ("xpu_i8_gemm.cpp", "fused_prologue_esimd.cpp", "adaln_xpu.cpp",
                                    "attn_dense_sycl.cpp", "attn_flash_sycl.cpp", "attn_dense_fast.cpp",
                                    "attn_dense_fast32.cpp", "attn_omni_bridge.cpp"):
        shutil.copy(os.path.join(SRC, f), os.path.join(OUT, "src", f))
shutil.copy(os.path.join(HERE, "p6_dit.cpp"), os.path.join(OUT, "src", "p6_dit.cpp"))
print("prepared", OUT, "files:", len(os.listdir(os.path.join(OUT, "src"))))
