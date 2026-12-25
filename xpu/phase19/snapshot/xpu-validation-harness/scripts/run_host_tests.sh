#!/usr/bin/env bash
# run_host_tests.sh — run host unit/smoke tests for one module.
#
# Usage:
#   run_host_tests.sh <module_dir> [timeout_s]
#
# Original code, Apache-2.0. Public information only.
set -euo pipefail

MOD_DIR="${1:?usage: run_host_tests.sh <module_dir> [timeout_s]}"
TIMEOUT="${2:-120}"

if [[ ! -d "$MOD_DIR" ]]; then
    echo "ERROR: module dir not found: $MOD_DIR" >&2
    exit 1
fi

CXX="${CXX:-g++}"
if ! command -v "$CXX" >/dev/null 2>&1; then
    echo "SKIP: no host C++ compiler ($CXX)" >&2
    exit 0
fi

TESTS_DIR="$MOD_DIR/tests"
if [[ ! -d "$TESTS_DIR" ]]; then
    echo "SKIP: no tests/ dir in $MOD_DIR" >&2
    exit 0
fi

INC_DIRS=()
[[ -d "$MOD_DIR/include" ]] && INC_DIRS+=("-I$MOD_DIR/include")
SRCS=()
for f in "$TESTS_DIR"/*test*.cpp "$TESTS_DIR"/*.cpp; do
    [[ -f "$f" ]] && SRCS+=("$f")
done
for f in "$MOD_DIR"/src/*.cpp; do
    [[ -f "$f" ]] && SRCS+=("$f")
done

if [[ ${#SRCS[@]} -eq 0 ]]; then
    echo "SKIP: no test sources in $MOD_DIR" >&2
    exit 0
fi

OUT_BIN="$MOD_DIR/build_host_test"
"$CXX" -O2 -std=c++20 -Wall -Wextra "${INC_DIRS[@]}" "${SRCS[@]}" -o "$OUT_BIN"
"$OUT_BIN"
echo "HOST TEST OK: $MOD_DIR"
