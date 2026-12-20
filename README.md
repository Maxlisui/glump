<!-- SPDX-License-Identifier: Apache-2.0 -->

# Glump

Glump is a header-only C++17 library for typed, zero-overhead data buffers,
views, and explicit execution abstractions, targeting CPU and SYCL backends.

## Documentation

Read the documentation in [`docs/`](docs/index.md), or browse the published
site at <https://maxlisui.github.io/glump/>. To build the local HTML site:

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
just docs
```

The generated site is written to `docs/_build/html`.

## Benchmarks

Install the Python dependencies and run the benchmark suite:

```sh
.venv/bin/pip install -r requirements.txt
just bench
```

The interactive HTML report is written to
`preset-builds/bench/benchmark-report.html`.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
