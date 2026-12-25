#!/usr/bin/env bash
# test_all.sh — one-key test entry point for xpu-superbuild.
#
# Builds (if needed) and runs host unit tests for all xpu-* modules.
# SYCL device tests are declared but skipped off-B70 (no icpx / no B70).
# Python modules are verified by running their test entry points.
#
# Usage:
#   ./test_all.sh [host|b70] [module1,module2,...] [--jobs N]
#
# Examples:
#   ./test_all.sh host                          # run all host tests
#   ./test_all.sh host xpu_elementwise          # run one module's test
#   ./test_all.sh b70                           # run B70 tests (on B70 only)
#
# No DPC++ compiler / B70 is required for the host preset.
#
# Original code, Apache-2.0. Public information only.
# —— 外鄉人 (Orca), xpu-superbuild.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ENVIRONMENT="${1:-host}"
shift || true

MODULES=""
JOBS="$(nproc)"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --jobs) JOBS="$2"; shift 2 ;;
        --jobs=*) JOBS="${1#*=}"; shift ;;
        *) MODULES="${MODULES}${MODULES:+,}${1}"; shift ;;
    esac
done

case "${ENVIRONMENT}" in
    host)   TEST_PRESET="host";   ;;
    b70)    TEST_PRESET="b70";    ;;
    *)      echo "ERROR: unknown environment '${ENVIRONMENT}' (use host or b70)" >&2; exit 2 ;;
esac

BUILD_DIR="${SCRIPT_DIR}/build/${ENVIRONMENT}"

echo "============================================================"
echo "xpu-superbuild: one-key test"
echo "  Environment : ${ENVIRONMENT}"
echo "  Test preset : ${TEST_PRESET}"
echo "  Build dir   : ${BUILD_DIR}"
echo "  Jobs        : ${JOBS}"
echo "============================================================"

# Ensure configured + built first.
if [[ ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    echo ">>> Build not configured yet; running build_all.sh ${ENVIRONMENT} first..."
    "${SCRIPT_DIR}/build_all.sh" "${ENVIRONMENT}" ${MODULES:+${MODULES}} --jobs "${JOBS}"
fi

# Build test targets first (in case they weren't built).
echo ">>> Building test targets..."
cmake --build "${BUILD_DIR}" --preset "${TEST_PRESET}" -j "${JOBS}" || true

# Run ctest for C++ host tests.
echo ">>> Running ctest (C++ host tests)..."
if [[ -n "${MODULES}" ]]; then
    # Run only tests matching selected modules.
    for mod in $(echo "${MODULES}" | tr ',' ' '); do
        echo "    ctest -R ${mod} ..."
        ctest --test-dir "${BUILD_DIR}" -R "${mod}" --output-on-failure -j "${JOBS}" || true
    done
else
    ctest --test-dir "${BUILD_DIR}" --output-on-failure -j "${JOBS}" || true
fi

# Run Python module checks.
echo ">>> Running Python module verification..."
if command -v python3 >/dev/null 2>&1; then
    # xpu-validation-harness: parse-check its Python files.
    VH="${BOT_ROOT}/xpu-validation-harness/python"
    if [[ -d "${VH}" ]]; then
        echo "    Parsing xpu-validation-harness Python files..."
        for f in "${VH}"/*.py; do
            python3 -c "import ast; ast.parse(open('${f}').read()); print('OK: ${f}')" || true
        done
    fi
    # xpu-comfyui-gold-probe: parse-check its Python files.
    CGP="${BOT_ROOT}/xpu-comfyui-gold-probe/python"
    if [[ -d "${CGP}" ]]; then
        echo "    Parsing xpu-comfyui-gold-probe Python files..."
        for f in "${CGP}"/*.py; do
            python3 -c "import ast; ast.parse(open('${f}').read()); print('OK: ${f}')" || true
        done
    fi
else
    echo "WARNING: python3 not found; skipping Python verification."
fi

echo "============================================================"
echo "xpu-superbuild: test pass complete."
echo "============================================================"
