# Phase 19: FindSYCL.cmake shim for oneAPI 2026.2 (icpx -fsycl, compiler id IntelLLVM).
# Provides the SYCL::sycl INTERFACE target the module CMakeLists expect even
# when IntelSYCL's packages are not visible through CMAKE_PREFIX_PATH.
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
