#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_PATH="$0"
if [[ "$SCRIPT_PATH" != /* ]]; then
  SCRIPT_PATH="$PWD/$SCRIPT_PATH"
fi

FIX=false
if [[ $# -gt 0 ]]; then
  if [[ "$1" = "check" ]]; then
    FIX=false
  elif [[ "$1" = "fix" ]]; then
    FIX=true
  else
    echo "Usage: $0 [check|fix] [build-dir]"
    exit 1
  fi
else
  FIX=false
fi

if [[ $# -gt 2 ]]; then
  echo "Usage: $0 [check|fix] [build-dir]"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"

BUILD_DIR="${2:-$PROJECT_ROOT/build}"
if [[ ! -d "$BUILD_DIR" ]]; then
  echo "Build directory not found: $BUILD_DIR"
  exit 1
fi
BUILD_DIR="$(cd "$BUILD_DIR" && pwd -P)"

if [[ ! -f "$BUILD_DIR/compile_commands.json" ]]; then
  echo "Compilation database not found: $BUILD_DIR/compile_commands.json"
  echo "Configure with CMAKE_EXPORT_COMPILE_COMMANDS=ON (e.g. cmake --preset dev)"
  exit 1
fi

escape_regex() {
  printf '%s' "$1" | sed 's/[][\.^$*+?(){}|]/\\&/g'
}

PROJECT_ROOT_RE="$(escape_regex "$PROJECT_ROOT")"
SOURCE_FILTER="^${PROJECT_ROOT_RE}/(include|tests|src|examples|benchmarks)/.*\\.(cpp|cc|cxx)$"
HEADER_FILTER="^${PROJECT_ROOT_RE}/(include|tests|src|examples|benchmarks)/.*"

RUN_CLANG_TIDY="${RUN_CLANG_TIDY:-run-clang-tidy}"
if ! command -v "$RUN_CLANG_TIDY" >/dev/null 2>&1; then
  echo "run-clang-tidy not found: $RUN_CLANG_TIDY"
  exit 1
fi

ARGS=(
  -p "$BUILD_DIR"
  -source-filter "$SOURCE_FILTER"
  -header-filter "$HEADER_FILTER"
  -quiet
)

# -hide-progress is only available in newer run-clang-tidy versions.
RUN_CLANG_TIDY_HELP="$("$RUN_CLANG_TIDY" --help 2>&1 || true)"
if [[ "$RUN_CLANG_TIDY_HELP" == *"-hide-progress"* ]]; then
  ARGS+=(-hide-progress)
fi

if [[ -n "${CLANG_TIDY_BIN:-}" ]]; then
  ARGS+=(-clang-tidy-binary "$CLANG_TIDY_BIN")
fi

if [[ $FIX = true ]]; then
  # Apply fixes serially to avoid concurrent edits to shared headers.
  ARGS+=(-j 1 -fix -format)
else
  ARGS+=(-j "${JOBS:-$(nproc)}" "-warnings-as-errors=*")
fi

"$RUN_CLANG_TIDY" "${ARGS[@]}"
