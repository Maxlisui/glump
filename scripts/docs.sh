#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_PATH="$0"
if [[ "$SCRIPT_PATH" != /* ]]; then
  SCRIPT_PATH="$PWD/$SCRIPT_PATH"
fi

SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DOCS_DIR="$PROJECT_ROOT/docs"

SPHINX_BUILD="${SPHINX_BUILD:-$PROJECT_ROOT/.venv/bin/sphinx-build}"
if [[ ! -x "$SPHINX_BUILD" ]]; then
  SPHINX_BUILD="$(command -v sphinx-build || true)"
fi
if [[ -z "$SPHINX_BUILD" ]]; then
  echo "sphinx-build not found. Install requirements-docs.txt or set SPHINX_BUILD."
  exit 1
fi

if ! command -v doxygen >/dev/null 2>&1; then
  echo "doxygen not found. Install Doxygen or add it to PATH."
  exit 1
fi

cd "$DOCS_DIR"
rm -rf _build
mkdir -p _build/doxygen
doxygen Doxyfile
"$SPHINX_BUILD" -W --keep-going -b html . _build/html "$@"
