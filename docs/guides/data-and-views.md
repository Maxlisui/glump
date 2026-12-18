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
value (for example a pointer or a SYCL accessor).

- `glump::host_view(glump::host, buffer)` creates a synchronous host view.
- `glump::view(execution, buffer)` creates a view for an active execution scope.
- A const buffer yields a read-only view; pass `std::as_const(buffer)` to get
  one explicitly.
- `at(index)` accepts a `glump::pos<Dim>` (or a `std::array` that converts to
  one) and is bounds-checked in Debug builds.
- Variadic `at(x)`, `at(x, y)`, and `at(x, y, z)` overloads exist for 1D–3D
  views.
- `for_each(function)` is a serial helper; it does not launch parallel work.

```cpp
auto view = glump::host_view(glump::host, buffer);
view.at(1, 2) = 5.0;

const auto &const_buffer = buffer;
auto read_only = glump::host_view(glump::host, const_buffer);
double value = read_only.at(1, 2);
```

`glump::pos<Dim>` and `glump::extent<Dim>` are fixed-size array types with
`.data()`, `.size()`, iterators, equality, and bounds-checked `operator[]` in
Debug builds.
