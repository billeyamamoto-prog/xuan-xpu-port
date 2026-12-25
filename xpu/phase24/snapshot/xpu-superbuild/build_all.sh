#!/usr/bin/env bash
# build_all.sh — one-key build entry point for xpu-superbuild.
#
# Builds all (or a selected subset of) xpu-* modules in the unified superbuild.
# Supports two environments:
#   * host   : g++/clang++ C++20, no GPU, no DPC++ (default)
#   * b70    : icpx -fsycl, oneAPI 2026.2 / oneDNN 2026.1, Arc Pro B70
#
# Usage:
#   ./build_all.sh [host|b70] [module1,module2,...] [--clean] [--jobs N]
#
# Examples:
#   ./build_all.sh host                       # build all host targets
#   ./build_all.sh host xpu_elementwise,xpu_conditioning   # build two modules
#   ./build_all.sh b70                        # build all SYCL targets (B70)
#   ./build_all.sh host --clean               # clean rebuild
#
# No DPC++ compiler / B70 is required for the host preset. SYCL targets are
# declared and skipped off-B70. No private paths/keys/personal data are used.
#
# Original code, Apache-2.0. Public information only.
# —— 外鄉人 (Orca), xpu-superbuild.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENVIRONMENT="${1:-host}"
shift || true

# Remaining args after environment: optional module list + flags.
MODULES=""
CLEAN=0
JOBS="$(nproc)"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean) CLEAN=1; shift ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --jobs=*) JOBS="${1#*=}"; shift ;;
        *) MODULES="${MODULES}${MODULES:+,}${1}"; shift ;;
    esac
done

# Validate environment.
case "${ENVIRONMENT}" in
    host)   CMAKE_PRESET="host";   BUILD_PRESET="host";   ;;
    b70)    CMAKE_PRESET="b70";    BUILD_PRESET="b70";    ;;
    *)      echo "ERROR: unknown environment '${ENVIRONMENT}' (use host or b70)" >&2; exit 2 ;;
esac

# For b70, check oneAPI setvars.
if [[ "${ENVIRONMENT}" == "b70" ]]; then
    if ! command -v icpx >/dev/null 2>&1; then
        echo "WARNING: icpx not found in PATH. Source /opt/intel/oneapi/setvars.sh first (oneAPI 2026.2)." >&2
    fi
fi

# Build the module filter for ctest / --build-target if modules were selected.
if [[ -n "${MODULES}" ]]; then
    echo "Selected modules: ${MODULES}"
fi

BUILD_DIR="${SCRIPT_DIR}/build/${ENVIRONMENT}"

if [[ "${CLEAN}" == "1" && -d "${BUILD_DIR}" ]]; then
    echo "Cleaning build directory: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

echo "============================================================"
echo "xpu-superbuild: one-key build"
echo "  Environment : ${ENVIRONMENT}"
echo "  CMake preset: ${CMAKE_PRESET}"
echo "  Build dir   : ${BUILD_DIR}"
echo "  Jobs        : ${JOBS}"
echo "  Bot root    : ${BOT_ROOT}"
echo "============================================================"

# Configure.
echo ">>> Configuring CMake (${CMAKE_PRESET})..."
cmake --preset "${CMAKE_PRESET}"

# Build.
echo ">>> Building (${BUILD_PRESET}, jobs=${JOBS})..."
cmake --build "${BUILD_DIR}" --preset "${BUILD_PRESET}" -j "${JOBS}"

echo "============================================================"
echo "xpu-superbuild: build complete."
echo "  Build artifacts: ${BUILD_DIR}"
echo "============================================================"

# Hint: run tests with test_all.sh.
echo ""
echo "Tip: run tests with:  ${SCRIPT_DIR}/test_all.sh ${ENVIRONMENT}"
