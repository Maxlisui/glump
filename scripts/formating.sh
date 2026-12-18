#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_PATH="$0"
if [[ "$SCRIPT_PATH" != /* ]]; then
  SCRIPT_PATH="$PWD/$SCRIPT_PATH"
fi

CHECK=false
WRITE=false

if [[ $# -gt 0 ]]; then
  if [[ "$1" = "check" ]]; then
    CHECK=true
  elif [[ "$1" = "write" ]]; then
    WRITE=true
  else
    echo "Usage: $0 [check|write]"
    exit 1
  fi
else
  CHECK=true
fi

SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

FILES=$(find "$PROJECT_ROOT" \
  -type d -name build -prune -false -o \
  -type d -name preset-builds -prune -false -o \
  \( -name "*.cpp" -o -name "*.hpp" \) -type f)

EXIT_CODE=0

if [[ $CHECK = true ]]; then
  for file in $FILES; do
    if ! diff -q <(clang-format "$file") "$file" >/dev/null; then
      echo "X Format mismatch: $file"
      EXIT_CODE=1
    fi
  done
fi

if [[ $WRITE = true ]]; then
  for file in $FILES; do
    if ! diff -q <(clang-format "$file") "$file" >/dev/null; then
      clang-format -i "$file"
      echo "Formatted: $file"
    fi
  done
fi

exit $EXIT_CODE
