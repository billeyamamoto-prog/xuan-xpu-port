#!/usr/bin/env bash
# Phase-12 build on B70: libp12spark.so (Spark test/bench library) + libp10dit_spark.so
# (chunked long-seq DiT with P10_ATTN=spark option).
#   source /opt/intel/oneapi/setvars.sh
#   bash build_p12.sh [/tmp/xuan-xpu-p12]
set -eo pipefail
OUT="${1:-/tmp/xuan-xpu-p12}"
cd "$OUT"
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
DNNL_INC=/opt/intel/oneapi/dnnl/2026.1/include
DNNL_LIB=/opt/intel/oneapi/dnnl/2026.1/lib
mkdir -p build
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p12_spark_test.cpp -o build/libp12spark.so > build/build_p12spark.log 2>&1
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit.cpp -o build/libp10dit.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > build/build.log 2>&1
icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p10_long_dit_spark.cpp -o build/libp10ditspark.so \
  -I "$DNNL_INC" -L "$DNNL_LIB" -ldnnl -Wl,-rpath,"$DNNL_LIB" -ldl > build/build_spark.log 2>&1
echo "built $OUT/build/libp12spark.so + $OUT/build/libp10dit.so"
