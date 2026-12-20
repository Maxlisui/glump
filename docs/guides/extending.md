<!-- SPDX-License-Identifier: Apache-2.0 -->

# Extending Glump

Traits-based compile-time dispatch is the extension mechanism. Public free
functions are thin forwarding wrappers; backends specialize the relevant
traits in namespace `glump`. The primary templates in
{doc}`../api/execution` and {doc}`../api/buffers` document the full contracts,
including parameter and return expectations.

## Trait families

- `executor_traits<Executor>` — launch-scope behavior:
  - `execution_type`
  - `dependency_type`
  - `template storage_type<T, Dim>`
  - static `execute(Executor&, Func&&)`
  - static `wait(Executor&)`
- `execution_traits<Execution>` — scoped work:
  - static `parallel_for(Execution&, const extent<Dim>&, Func&&)`
  - static `single_task(Execution&, Func&&)`
- `dependency_traits<Dependency>` — completion waiting:
  - `using wait_marker = void;`
  - static `wait(Dependency&)`
- `storage_traits<Storage>` — storage policy behavior and views. The built-in
  specializations provide `storage_type<T, Dim>`, creation (`make`,
  `make_for`), view factories (`make_host_view`, `make_view`), host/scope
  operations (`fill_host`/`fill`, `copy_from_host`/`copy_from`,
  `copy_into_host`/`copy_into`), buffer-to-buffer copying (`copy_host`/`copy`),
  and reductions (`min_value_host`/`min_value` and
  `max_value_host`/`max_value`). The scoped reduction hooks receive a mutable
  one-element result buffer and must record or perform the reduction without
  hiding host synchronization.

The exact trait surface is still evolving; the built-in implementations in
`include/glump/data/host.hpp` and `include/glump/data/sycl.hpp` are the
reference examples. `glump::detail` is implementation detail and should not be
used as an extension point.

## Adding a storage policy

A storage policy is a tag type with a `storage_traits<Policy>` specialization
in namespace `glump`. The specialization owns the backend object (through its
`storage_type<T, Dim>` alias) and implements the creation/view/operation hooks
used by the public free functions. The access-policy type passed to
`data_view` holds the actual pointer or accessor by value so views retain
zero-overhead access.

## SYCL and other backends

Keep backend-specific implementation details in the backend header and avoid
host-only library calls in device-callable paths. `GLUMP_HD` is reserved for
compiler-specific host/device annotation needs, and `GLUMP_DEBUG_ASSERT` is the
central Debug-check macro. Users of custom backends should include their
specialization before using the corresponding public operations.
