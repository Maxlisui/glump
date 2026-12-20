<!-- SPDX-License-Identifier: Apache-2.0 -->

# Tokens and execution

Glump separates launch control from data access and uses explicit tokens.

## Token-first convention

Functions that take an executor, execution handle, or host token take it as
their **first argument**:

```cpp
glump::make_buffer<double>(executor, extents);
glump::view(execution, buffer);
glump::host_view(glump::host, buffer);
glump::fill(glump::host, buffer, 0.0);
glump::fill(execution, buffer, 0.0);
glump::copy_into(glump::host, buffer, destination);
glump::parallel_for(execution, extents, kernel);
```

## Host access

`execution_host` is an empty token and `glump::host` is the global constant:

```cpp
struct execution_host {};
inline constexpr execution_host host{};
```

It is used for synchronous host operations such as `host_view`, `fill`,
`clear`, `copy_from`, `copy_into`, `copy`, `clone`, `min_value`, and
`max_value`. Passing `glump::host` to `view` or an execution handle is not
supported; use the matching API for the access context.

## Executors and execution scopes

An executor is a long-lived submission source:

- `glump::executor_cpu` — CPU execution, no device queue.
- `glump::executor_sycl` — SYCL execution with a queue (when SYCL is enabled).

`glump::execute(executor, function)` invokes the callback with a scoped
execution handle and returns a backend dependency object. `glump::wait` accepts
either an executor or a dependency:

```cpp
auto dependency = glump::execute(executor, [&](auto &execution) {
  auto view = glump::view(execution, buffer);
  glump::single_task(execution, [view] {
    view.at(0) = 42;
  });
});

glump::wait(dependency); // wait for this submission
glump::wait(executor);   // wait for all work
```

An execution handle is only valid inside its callback (and, for SYCL, inside
the corresponding command group). Executors themselves are not accepted as
data-operation tokens.

`glump::wait(dependency)` waits for one submission; `glump::wait(executor)`
waits for all queued work. For SYCL, both wait paths use `wait_and_throw()`,
so asynchronous errors are reported when waiting. Because scoped operations
such as `copy_from`/`copy_into`, `copy`, `min_value`, and `max_value` may be
asynchronous, host buffers passed to them must stay valid until the dependency
completes. Scoped reductions write into a result buffer and never block; wait
on the dependency and copy the result out explicitly.

See {doc}`../api/execution` for the full reference, including the
`executor_traits`, `execution_traits`, and `dependency_traits` contracts.

## Work inside a scope

The scoped work API is:

- `glump::single_task(execution, function)`
- `glump::parallel_for(execution, extents, kernel)`

The kernel receives a `const glump::pos<Dim> &` index. Use `glump::extents(buffer)`
or pass a `std::array`/`glump::extent` explicitly. The CPU backend runs
`parallel_for` serially in row-major order; the SYCL backend records a
parallel kernel and supports dimensions 1–3. An extent with zero total
elements records no SYCL kernel.
