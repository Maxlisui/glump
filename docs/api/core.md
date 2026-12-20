<!-- SPDX-License-Identifier: Apache-2.0 -->

# Core types

Fixed-size index and extent types shared by all data and execution APIs.
`glump::extent<Dim>` describes the shape of a buffer or launch, and
`glump::pos<Dim>` describes one multidimensional position; both are aliases of
`glump::extent_array<Dim>`. See {doc}`../guides/data-and-views` for usage.

```{doxygengroup} glump_core
:content-only:
```

## Configuration macros

- `GLUMP_DEBUG_ASSERT(condition)` — Debug assertion hook used for bounds and
  signedness checks. It can be overridden before including Glump headers.
  By default it expands to `assert(condition)` with MSVC, is disabled when
  `NDEBUG` is defined, and otherwise traps on GCC/Clang when `condition` is
  false.
- `GLUMP_HD` — Optional host/device annotation hook for SYCL device code. It
  is empty by default and reserved for compiler-specific annotations.
