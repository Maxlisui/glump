<!-- SPDX-License-Identifier: Apache-2.0 -->

# Data and views

## Buffers

`glump::data_buffer<T, Dim, Storage>` owns typed, N-dimensional data. `T` must
not be const and `Dim` must be at least one. The default storage policy is
`glump::host_storage`; a convenience alias is:

```cpp
template <typename T, size_t Dim>
using host_buffer = data_buffer<T, Dim, host_storage>;
```

Buffers are move-only. Moving leaves the source empty:

```cpp
auto buffer = glump::make_buffer<double>(std::array{ 2, 3 });
auto moved = std::move(buffer);
// glump::empty(buffer) is true
```

Metadata operations are free functions:

```cpp
glump::size(buffer);
glump::empty(buffer);
glump::extents(buffer); // returns const glump::extent<Dim> &
```

## Creating buffers

Factory overloads accept either `std::array<Int, Dim>` or Glump's own extent
arrays:

```cpp
// Default host storage
auto host = glump::make_buffer<double>(std::array{ 2, 3 });

// Storage selected by the executor type
auto device = glump::make_buffer<double>(executor_sycl, std::array{ 2, 3 });

// Explicit storage policy and policy-specific arguments
auto explicit_host =
    glump::make_buffer<double, glump::host_storage>(std::array{ 2 }, values);
```

The executor-selected form uses the `storage_type<T, Dim>` alias template in
`executor_traits<Executor>`. The executor is also forwarded to storage
creation so backends such as USM can use its queue or device later.

## Views

`data_view<T, Dim, AccessPolicy>` owns the layout and delegates element access
to an access policy. A view is non-owning and holds the access mechanism by
value (for example a pointer or a SYCL accessor). The access policy must
expose a `reference` alias and `reference get(size_t flat, const pos<Dim> &)`;
see {doc}`../api/views` for the exact interface.

- `glump::host_view(glump::host, buffer)` creates a synchronous host view.
- `glump::view(execution, buffer)` creates a view for an active execution scope.
- A const buffer yields a read-only view; pass `std::as_const(buffer)` to get
  one explicitly.
- `at(index)` accepts a `glump::pos<Dim>` and is bounds-checked in Debug
  builds. Construct the position explicitly (for example
  `pos<2>{1, 2}`); `std::array` does not convert implicitly because the
  `extent_array` constructor is explicit.
- Variadic `at(x)`, `at(x, y)`, and `at(x, y, z)` overloads exist for 1D–3D
  views.
- `get_extents()` returns the view's shape as a const `glump::extent<Dim> &`.
- `for_each(function)` is a serial helper; it does not launch parallel work.
  It visits positions in row-major order and calls the function with
  `(const pos<Dim> &, reference)`.

```cpp
auto view = glump::host_view(glump::host, buffer);
view.at(1, 2) = 5.0;

const auto &const_buffer = buffer;
auto read_only = glump::host_view(glump::host, const_buffer);
double value = read_only.at(1, 2);
```

`glump::pos<Dim>` and `glump::extent<Dim>` are fixed-size array types with
`.data()`, `.size()`, iterators, equality, and bounds-checked `operator[]` in
Debug builds. Note that `extent_array::size()` is the rank (`Dim`), while
`glump::size(buffer)` is the total number of scalar elements. See
{doc}`../api/core`, {doc}`../api/buffers`, and {doc}`../api/views` for the full
API reference.

## Copying and reductions

`copy_from` and `copy_into` accept either raw pointers or contiguous ranges
exposing `data()` and `size()`, such as `std::vector` and `std::array`. The
range size must match `glump::size(buffer)`:

```cpp
std::vector<double> input{1.0, 2.0, 3.0, 4.0};
std::vector<double> output(4);

glump::copy_from(glump::host, buffer, input);
glump::copy_into(glump::host, buffer, output);
```

Buffer-to-buffer copying is available synchronously with the `glump::host`
token and asynchronously inside an execution scope. `clone` creates a new
buffer with the same shape, storage policy, and contents:

```cpp
glump::copy(glump::host, destination, source);
auto copy = glump::clone(glump::host, source);

glump::execute(execution, [&](auto &scope) {
  glump::copy(scope, destination, source);
});
```

`min_value(glump::host, buffer)` and `max_value(glump::host, buffer)` are
explicitly synchronous host reductions. Inside an execution scope,
`min_value(execution, input, result)` and `max_value(execution, input, result)`
write the minimum or maximum into a one-element result buffer and record
device work without waiting on the host. On SYCL these record a single
`sycl::reduction` kernel initialized to the appropriate floating-point infinity
or integral extremum; wait on the dependency and copy the result out
explicitly:

```cpp
auto result = glump::make_buffer<double>(std::array{1});
auto dependency = glump::execute(executor, [&](auto &scope) {
  glump::min_value(scope, input, result);
});
glump::wait(dependency);
glump::copy_into(glump::host, std::as_const(result), &minimum);
```

Scoped reductions never hide a blocking queue wait or host accessor. Reading a
SYCL result through `copy_into(glump::host, ...)` or `host_view` is where host
synchronization happens, and it is explicit in the API call.
