#!/usr/bin/env python3
"""Phase-12 build prep on B70: copy phase-5/6/10 sources + the new
xpu/phase12 sources into OUT (default /tmp/xuan-xpu-p12)/src and the python
helpers under OUT/site.  Mirrors xpu/phase10/p10_build.py.
SPDX-License-Identifier: Apache-2.0
"""
import os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.environ.get("P12_SITE", os.path.join(HERE, "..", ".."))
SRC = os.path.join(SITE, "src"); P6 = os.path.join(SITE, "phase6")
P10 = os.path.join(SITE, "phase10"); P12 = os.path.join(SITE, "phase12")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p12"
os.makedirs(os.path.join(OUT, "src"), exist_ok=True)
os.makedirs(os.path.join(OUT, "site", "phase6"), exist_ok=True)
os.makedirs(os.path.join(OUT, "site", "phase10"), exist_ok=True)
for f in os.listdir(SRC):
    if f.startswith("p5_") or f in ("xpu_i8_gemm.cpp", "fused_prologue_esimd.cpp", "adaln_xpu.cpp",
                                    "attn_dense_sycl.cpp", "attn_flash_sycl.cpp", "attn_dense_fast.cpp",
                                    "attn_dense_fast32.cpp", "attn_omni_bridge.cpp", "attn_p7_bridge.cpp"):
        shutil.copy(os.path.join(SRC, f), os.path.join(OUT, "src", f))
for f in ("p6_dit.cpp",):
    shutil.copy(os.path.join(P6, f), os.path.join(OUT, "src", f))
for f in ("p10_long_dit.cpp", "p10_run.py", "make_inputs.py", "spark_ref.py", "spark_ref_real.py"):
    shutil.copy(os.path.join(P10, f), os.path.join(OUT, "src", f) if f.endswith(".cpp") else os.path.join(OUT, "site", "phase10", f))
for f in ("attn_spark_xpu.cpp", "attn_spark_xpu_api.h", "p12_spark_test.cpp", "p12_sdp_probe.cpp", "p10_long_dit_spark.cpp"):
    shutil.copy(os.path.join(P12, f), os.path.join(OUT, "src", f))
for f in ("p12_prep.py", "p12_test.py", "p12_cmp_xuan.py", "p12_real_qkv.py", "p12_sem.py", "p12_p10_run.py", "xuan_ref.py", "build_p12.sh", "runmon.sh"):
    if os.path.exists(os.path.join(P12, f)):
        shutil.copy(os.path.join(P12, f), os.path.join(OUT, f))
shutil.copy(os.path.join(P6, "p6_layout.py"), os.path.join(OUT, "site", "phase6", "p6_layout.py"))
print("prepared", OUT)
