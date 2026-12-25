# Phase 19: dnnl-config.cmake shim: oneDNN 2026.1 installs its CMake package
# with target DNNL::dnnl, while the xpu modules link dnnl::dnnl (lowercase).
# Include the real package, then provide a lowercase alias + the variables.
include("${CMAKE_CURRENT_LIST_DIR}/dnnl-real-config.cmake")
if(TARGET DNNL::dnnl AND NOT TARGET dnnl::dnnl)
    add_library(dnnl::dnnl ALIAS DNNL::dnnl)
endif()
if(TARGET DNNL::dnnl)
    get_target_property(_dnnl_inc DNNL::dnnl INTERFACE_INCLUDE_DIRECTORIES)
    set(dnnl_INCLUDE_DIRS "${_dnnl_inc}")
    set(dnnl_LIBRARIES DNNL::dnnl)
endif()
