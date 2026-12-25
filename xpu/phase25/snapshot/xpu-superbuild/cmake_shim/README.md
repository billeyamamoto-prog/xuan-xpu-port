# cmake_shim — phase 19 (item 87)

Superbuild-local shim so the b70 preset configures with icpx -fsycl + oneDNN 2026.1
without touching the oneAPI install:

* FindSYCL.cmake — provides the SYCL::sycl INTERFACE target (compile/link -fsycl) if
  IntelSYCL package lookup does not expose it (oneAPI 2026.2 compiler id IntelLLVM).
* dnnl/dnnl-config.cmake — includes oneDNN 2026.1's real config (DNNL::dnnl) and adds
  a lowercase dnnl::dnnl alias plus dnnl_INCLUDE_DIRS / dnnl_LIBRARIES variables.
  Use -DCMAKE_PREFIX_PATH=<snapshot>/xpu-superbuild/cmake_shim or rely on the
  auto-detection in xpu-superbuild/CMakeLists.txt (XPU_USE_CMAKE_SHIM=ON default).
  The real oneDNN package files are copied from /opt/intel/oneapi/dnnl/2026.1/lib/cmake/dnnl
  by scripts/phase19_setup_shim.sh (not vendored here).
