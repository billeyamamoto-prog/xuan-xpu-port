// sycl/sycl.hpp — maps <sycl/sycl.hpp> to the shared sycl_compat.hpp stub for
// host-only compilation. On B70 with real oneAPI, the compiler's system
// include path provides the real <sycl/sycl.hpp> first; this stub is not used.
//
// Original code, Apache-2.0. Public information only.
// Label "not compiled here".
//
// —— 外鄉人 (Orca), xpu-pipeline-integration.

#pragma once

// phase 47: under a DPC++ toolchain (icpx -fsycl) the real oneAPI <sycl/sycl.hpp>
// exists further down the include path (or the superbuild common/sycl/sycl.hpp
// guard that forwards to it).  Defer to it instead of re-including this stub
// through ../sycl_compat.hpp (which would hit this file again via #pragma once
// and leave namespace sycl undefined).  Host builds (g++) keep the stub path.
#if defined(SYCL_LANGUAGE_VERSION) && defined(__has_include_next) && \
    __has_include_next(<sycl/sycl.hpp>)
#include_next <sycl/sycl.hpp>
#else
#include "../sycl_compat.hpp"
#endif
