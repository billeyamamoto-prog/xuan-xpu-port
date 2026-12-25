#!/usr/bin/env python3
"""Phase-10 build on B70: long-sequence chunked DiT library (libp10dit.so).

Copies the phase-5/6/7 sources (xpu/src + xpu/phase6/p6_dit.cpp) and the new
xpu/phase10/p10_long_dit.cpp into OUT (default /tmp/xuan-xpu-p10) and builds
libp10dit.so with icpx (SYCL + oneDNN 2026.1).

SPDX-License-Identifier: Apache-2.0
"""
import os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
# On B70 the repo is not available: pass P10_SITE=<dir with src/ and phase6/ and phase10/>
SITE = os.environ.get("P10_SITE", os.path.join(HERE, "..", ".."))
SRC = os.path.join(SITE, "src")
P6 = os.path.join(SITE, "phase6")
P10 = os.path.join(SITE, "phase10")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p10"
os.makedirs(os.path.join(OUT, "src"), exist_ok=True)
for f in os.listdir(SRC):
    if f.startswith("p5_") or f in ("xpu_i8_gemm.cpp", "fused_prologue_esimd.cpp", "adaln_xpu.cpp",
                                    "attn_dense_sycl.cpp", "attn_flash_sycl.cpp", "attn_dense_fast.cpp",
                                    "attn_dense_fast32.cpp", "attn_omni_bridge.cpp", "attn_p7_bridge.cpp"):
        shutil.copy(os.path.join(SRC, f), os.path.join(OUT, "src", f))
shutil.copy(os.path.join(P6, "p6_dit.cpp"), os.path.join(OUT, "src", "p6_dit.cpp"))
shutil.copy(os.path.join(P10, "p10_long_dit.cpp"), os.path.join(OUT, "src", "p10_long_dit.cpp"))
print("prepared", OUT)
