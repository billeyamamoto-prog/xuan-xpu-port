#!/bin/bash
# phase 19: copy the real oneDNN 2026.1 CMake package next to the shim and
# regenerate the dnnl alias (idempotent).
set -e
SHIM="$(cd "$(dirname "$0")/../cmake_shim" && pwd)"
DNNL=/opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl
mkdir -p "$SHIM/dnnl"
cp "$DNNL/dnnl-config.cmake" "$SHIM/dnnl/dnnl-real-config.cmake"
cp "$DNNL/dnnl-targets.cmake" "$DNNL/dnnl-targets-release.cmake" "$DNNL/dnnl-config-version.cmake" "$SHIM/dnnl/" 2>/dev/null || true
sed -i 's#^get_filename_component(_IMPORT_PREFIX "${CMAKE_CURRENT_LIST_FILE}" REALPATH)#get_filename_component(_IMPORT_PREFIX "/opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl/dnnl-targets.cmake" REALPATH)#' "$SHIM/dnnl/dnnl-targets.cmake" 2>/dev/null || true
echo "cmake_shim ready: $SHIM"
