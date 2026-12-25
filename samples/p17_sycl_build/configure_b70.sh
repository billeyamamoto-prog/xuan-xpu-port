#!/bin/bash
# Configure the xpu-superbuild for B70 (icpx -fsycl, oneAPI 2026.2, oneDNN 2026.1).
# Phase 17: Intel oneAPI provides the IntelSYCL CMake package (IntelSYCL::SYCL_CXX),
# not a "SYCL" package (SYCL::sycl) nor a dnnl::dnnl target (the target is
# DNNL::dnnl).  We pass a cmake shim directory through CMAKE_PREFIX_PATH /
# CMAKE_MODULE_PATH that re-exports both spellings, so module CMakeLists need
# no further edits for configure.
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
SRC=${1:-/tmp/xuan-xpu-p17/xpu-superbuild}
BUILD=${2:-$SRC/build/b70}
SHIM=/tmp/xuan-xpu-p17/cmake_shim
rm -rf "$BUILD" "$SHIM"
mkdir -p "$SHIM/dnnl"

cat > "$SHIM/FindSYCL.cmake" <<'CMAKE'
# Phase-17 shim: map the generic "SYCL" package (SYCL::sycl) onto Intel
# oneAPI's IntelSYCL package (IntelSYCL::SYCL_CXX) and its SYCL libraries.
find_package(IntelSYCL QUIET)
find_library(SYCL_LIBRARY NAMES sycl HINTS /opt/intel/oneapi/compiler/2026.2/lib
             /opt/intel/oneapi/compiler/latest/lib)
if(NOT TARGET SYCL::sycl)
    add_library(SYCL::sycl INTERFACE IMPORTED GLOBAL)
    set_property(TARGET SYCL::sycl PROPERTY INTERFACE_COMPILE_OPTIONS -fsycl)
    set_property(TARGET SYCL::sycl PROPERTY INTERFACE_LINK_OPTIONS -fsycl)
endif()
set(SYCL_FOUND TRUE)
set(SYCL_INCLUDE_DIRS "" CACHE STRING "")
CMAKE

cat > "$SHIM/dnnl/dnnl-config.cmake" <<'CMAKE'
# Phase-17 shim: oneDNN 2026.1 installs target DNNL::dnnl, not dnnl::dnnl.
include("${CMAKE_CURRENT_LIST_DIR}/dnnl-real-config.cmake")
if(TARGET DNNL::dnnl AND NOT TARGET dnnl::dnnl)
    add_library(dnnl::dnnl ALIAS DNNL::dnnl)
endif()
if(TARGET DNNL::dnnl)
    get_target_property(_dnnl_inc DNNL::dnnl INTERFACE_INCLUDE_DIRECTORIES)
    set(dnnl_INCLUDE_DIRS "${_dnnl_inc}")
    set(dnnl_LIBRARIES DNNL::dnnl)
endif()
CMAKE
cp /opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl/dnnl-config.cmake "$SHIM/dnnl/dnnl-real-config.cmake"
cp /opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl/dnnl-targets.cmake "$SHIM/dnnl/"
cp /opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl/dnnl-targets-release.cmake "$SHIM/dnnl/" 2>/dev/null || true
cp /opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl/dnnl-config-version.cmake "$SHIM/dnnl/" 2>/dev/null || true
# the copied targets file resolves _IMPORT_PREFIX from its own location; the
# shim copy must point at the real install prefix.
sed -i 's#^get_filename_component(_IMPORT_PREFIX "${CMAKE_CURRENT_LIST_FILE}" REALPATH)#get_filename_component(_IMPORT_PREFIX "/opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl/dnnl-targets.cmake" REALPATH)#' "$SHIM/dnnl/dnnl-targets.cmake" 2>/dev/null || true

cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_PREFIX_PATH="$SHIM;$CMAKE_PREFIX_PATH" \
  -DCMAKE_MODULE_PATH="$SHIM" \
  -DXPU_BUILD_SYCL=ON -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON \
  -DXPU_USE_XMX_KERNELS=OFF \
  -DXPU_VAE_USE_ONEDNN=OFF \
  "$@"
