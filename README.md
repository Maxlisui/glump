<!-- SPDX-License-Identifier: Apache-2.0 -->

# Glump

Glump is a header-only C++17 library for typed, zero-overhead data buffers,
views, and explicit execution abstractions, targeting CPU and SYCL backends.

## At a glance

```cpp
#include <glump/glump.hpp>
#include <array>
#include <utility>

auto buffer = glump::make_buffer<double>(std::array{ 2, 3 });
glump::fill(glump::host, buffer, 0.0);

auto view = glump::host_view(glump::host, buffer);
view.at(0, 1) = 4.0;

const auto &const_buffer = buffer;
auto const_view = glump::host_view(glump::host, const_buffer);
double value = const_view.at(0, 1);
```

All operations that take an executor, execution handle, or host token follow
the same convention: **the token is the first argument**.

Refer to the [Documentation](https://maxlisui.github.io/glump/index.html)
for a more detailed overview of the functionality.

## CMake Integration

```cmake
cmake_minimum_required(VERSION 3.25)
project(app LANGUAGES CXX)

include(FetchContent)
FetchContent_Declare(
  glump
  GIT_REPOSITORY https://github.com/Maxlisui/glump.git
  GIT_TAG main
)
FetchContent_MakeAvailable(glump)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE glump::glump)
```

Use `glump::glump` for host/CPU code and `glump::sycl` for SYCL-enabled
translation units.

See
[Getting Started](https://maxlisui.github.io/glump/guides/getting-started.html)
in the documentation.

## Development

### Documentation

Building the documentation requires Python 3 with the dependencies listed in
[requirements.txt](requirements.txt).

It is recommended to create a new virtual environment.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
just docs
```

The generated site is written to `docs/_build/html`.

### Benchmarks

Running the Benchmarks requires Python 3 with the dependencies listed in
[requirements.txt](requirements.txt).

```sh
.venv/bin/pip install -r requirements.txt
just bench
```

The interactive HTML report is written to
`preset-builds/bench/benchmark-report.html`.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
