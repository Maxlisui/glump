<!-- SPDX-License-Identifier: Apache-2.0 -->

# Getting started

Glump is header-only: include `<glump/glump.hpp>` and compile with C++17 or
newer.

## A host buffer

```cpp
#include <glump/glump.hpp>

#include <array>

int main() {
  auto buffer = glump::make_buffer<double>(std::array{ 2, 3 });

  glump::fill(glump::host, buffer, 1.0);

  auto view = glump::host_view(glump::host, buffer);
  view.at(0, 1) = 2.0;

  const auto &const_buffer = buffer;
  auto const_view = glump::host_view(glump::host, const_buffer);
  return const_view.at(0, 1) == 2.0 ? 0 : 1;
}
```

`glump::host` is an explicit host-access token. There are no implicit host
operations: host access is always written as `glump::host`.

## Running on an executor

Executors open execution scopes. Inside a scope, the execution handle is used
for views and work submission:

```cpp
glump::executor_cpu executor{};

auto dependency = glump::execute(executor, [&](auto &execution) {
  auto view = glump::view(execution, buffer);
  glump::parallel_for(execution, glump::extents(buffer),
                      [view](const glump::pos<2> &index) {
                        view.at(index) *= 2.0;
                      });
});

glump::wait(dependency);
glump::wait(executor);
```

The same pattern works with `glump::executor_sycl` when SYCL support is
enabled. See {doc}`sycl` for the setup details.

## Key properties

- Buffers are move-only; copy is explicit through copy operations.
- Const buffers produce read-only views.
- `view` is only valid inside its execution scope; a SYCL `host_view` keeps its
  blocking host accessor alive for its own lifetime.
- Bounds checks on `extent_array::operator[]` and `data_view::at` are Debug-only.
- `parallel_for` and `single_task` are explicit; `for_each` is a serial
  traversal helper, not a parallel algorithm.
