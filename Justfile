# SPDX-License-Identifier: Apache-2.0

set dotenv-load
set default-list := true

default_preset := "debug"

# Configure the provided preset
configure preset=default_preset:
  cmake --preset {{preset}}

_configure_test preset:
  cmake --preset {{preset}}-test

# Compile the provided preset
build preset=default_preset: (configure preset)
  cmake --build --preset {{preset}}

_build_test preset: (_configure_test preset)
  cmake --build --preset {{preset}}-test

# Run tests of the provided preset
test preset=default_preset: (_build_test preset)
  ctest --preset {{preset}}-test

# Run benchmarks and generate the HTML report
bench preset="bench": (build preset)
  #!/usr/bin/env bash
  set -euo pipefail
  python="${PYTHON:-}"
  if [[ -z "$python" && -x .venv/bin/python ]]; then
    python=.venv/bin/python
  fi
  exec "${python:-python3}" scripts/bench.py --preset {{preset}}

# Check/fix the formatting of the project
[arg('mode', pattern='check|write')]
format mode="check":
  ./scripts/formating.sh {{mode}}

# Check/fix static analysis of the project
[arg('mode', pattern='check|fix')]
tidy mode="check" preset=default_preset: (build preset)
  ./scripts/tidy.sh {{mode}} preset-builds/{{preset}}

# Build the documentation
docs:
  ./scripts/docs.sh

# Run a similar config which is run during CI
[parallel]
ci: format (tidy "check" "debug-acpp-test") (test "release-acpp")

