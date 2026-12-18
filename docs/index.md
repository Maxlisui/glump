<!-- SPDX-License-Identifier: Apache-2.0 -->

# Glump

Glump is a header-only C++17 library for typed, zero-overhead data buffers,
views, and explicit execution abstractions. Its public API is built from
free-standing functions and a small set of compile-time customization points
so that host and SYCL backends can share the same vocabulary.

```{toctree}
:maxdepth: 2
:caption: Guides

guides/getting-started
guides/tokens-and-execution
guides/data-and-views
guides/sycl
guides/cmake
guides/extending
```

```{toctree}
:maxdepth: 2
:caption: API Reference

api/core
api/buffers
api/views
api/execution
```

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
