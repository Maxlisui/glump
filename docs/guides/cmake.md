<!-- SPDX-License-Identifier: Apache-2.0 -->

# CMake integration

## As a dependency

### With FetchContent

```cmake
include(FetchContent)
FetchContent_Declare(
  glump
  GIT_REPOSITORY https://github.com/Maxlisui/glump.git
  GIT_TAG main
)
FetchContent_MakeAvailable(glump)

target_link_libraries(app PRIVATE glump::glump)
# or, for SYCL-enabled translation units:
target_link_libraries(app PRIVATE glump::sycl)
```

`main` tracks development; pin a release tag or commit for reproducible builds
once available.

### Installed package

An installed Glump package is consumed with:

```cmake
find_package(Glump CONFIG REQUIRED)

target_link_libraries(app PRIVATE glump::glump)
# or, for SYCL-enabled translation units:
target_link_libraries(app PRIVATE glump::sycl)
```

### In-tree dependency

```cmake
add_subdirectory(path/to/glump)
target_link_libraries(app PRIVATE glump::glump)
```

## Build options

The repository options are defined in `cmake/GlumpOptions.cmake`:

- `GLUMP_BUILD_TESTS` — build the unit test suite (default `OFF`).
- `GLUMP_BUILD_SYCL_TESTS` — build SYCL tests when an implementation is found
  (default `ON`).
- `GLUMP_BUILD_EXAMPLES` — build the matrix-multiplication examples (default
  `OFF`).
- `GLUMP_BUILD_SYCL_EXAMPLES` — build SYCL examples when an implementation is
  found (default `ON`).
- `GLUMP_SYCL_IMPLEMENTATION` — `AdaptiveCpp` or `DPC++` for test/example
  builds (default `AdaptiveCpp`).
- `GLUMP_INSTALL` — generate install and package export rules (default `ON`
  when Glump is the top-level project).

## Development helpers

The `cmake/` directory contains the reusable setup:

- `GlumpOptions.cmake` — options and compile-command export.
- `GlumpTargets.cmake` — interface targets and aliases.
- `GlumpWarnings.cmake` — compiler warning policy.
- `GlumpTesting.cmake` — GoogleTest fetch and test helper.
- `GlumpSYCL.cmake` — implementation discovery and SYCL target helper.
- `GlumpInstall.cmake` — install/export and package config generation.

## Examples

With `GLUMP_BUILD_EXAMPLES=ON`, the host/CPU and (when available) SYCL matrix
multiplication examples are built under `examples/matrix_mul`. The example can
also be configured standalone against an installed Glump package:

```sh
cmake -S examples/matrix_mul -B build-example \
  -DCMAKE_PREFIX_PATH=/path/to/glump/install
cmake --build build-example
./build-example/matrix_mul
```
