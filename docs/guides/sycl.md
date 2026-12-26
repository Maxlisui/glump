<!-- SPDX-License-Identifier: Apache-2.0 -->

# SYCL support

SYCL support is opt-in through the separate `glump::sycl` CMake target (or by
defining `GLUMP_USE_SYCL=1` yourself).

## CMake consumer

```cmake
find_package(Glump CONFIG REQUIRED)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE glump::sycl)
```

`glump::sycl` links `glump::glump`, propagates `GLUMP_USE_SYCL=1`, and remains
impl-agnostic: the consumer's SYCL toolchain supplies the SYCL headers and
runtime. For AdaptiveCpp, compile through the `acpp` launcher; for DPC++, use
the usual `-fsycl`/IntelSYCL setup.

In the Glump source tree, the helper in `cmake/GlumpSYCL.cmake` is used by
tests and examples to apply the selected implementation's compiler-launch
rules. The installed package target does not depend on AdaptiveCpp or DPC++.

## Example

```cpp
#include <glump/glump.hpp>
#include <sycl/sycl.hpp>

#include <array>

int main() {
  sycl::queue queue;
  glump::executor_sycl executor{ queue };
  auto buffer = glump::make_buffer<double>(executor, std::array{ 4, 4 });
  glump::fill(glump::host, buffer, 0.0);

  auto dependency = glump::execute(executor, [&](auto &execution) {
    auto view = glump::view(execution, buffer);
    glump::parallel_for(execution, glump::extents(buffer),
                        [view](const glump::pos<2> &index) {
                          view.at(index) = 1.0;
                        });
  });
  glump::wait(dependency);

  auto host = glump::host_view(glump::host, buffer);
  double value = host.at(0, 0);
  return value == 1.0 ? 0 : 1;
}
```

`host_view` for SYCL storage owns a host accessor that synchronizes with the
device and blocks buffer access until the view is destroyed. Keep host views
short-lived and do not hold one across kernel submissions.

`view(execution, buffer)` owns a SYCL device accessor valid only inside the
execution scope and its kernels. Device accessor lifetime rules are preserved.
Inside a SYCL kernel, `for_each` on a device view is still a serial loop on the
device; use `parallel_for` when parallelism is intended.

SYCL buffers require a trivially copyable element type and 1–3 dimensions, and
are value-initialized on creation (zero-initialized for arithmetic types).
Scoped `copy_from`, `copy_into`, `copy`, `min_value`, and `max_value`
operations are asynchronous, so host pointers or ranges passed to them must
remain valid until the scope dependency completes. Scoped reductions record a
single SYCL reduction and write into a one-element result buffer without
blocking; host reductions and `clone(glump::host, buffer)` synchronize through
host accessors. See {doc}`../api/buffers`,
{doc}`../api/views`, and {doc}`../api/execution` for the detailed SYCL storage
and execution behavior.

## USM buffers

USM storage policies are `glump::sycl_usm_host_storage`,
`glump::sycl_usm_shared_storage`, and `glump::sycl_usm_device_storage`
(`glump::usm_storage<glump::usm_access>` aliases). They are created with a
`glump::executor_sycl`-backed queue or the convenience factories
`make_host_usm_buffer`, `make_shared_usm_buffer`, and
`make_device_usm_buffer`:

```cpp
glump::executor_sycl executor{
    sycl::queue{sycl::property_list{sycl::property::queue::in_order{}}}};

auto host_usm = glump::make_host_usm_buffer<int>(executor, std::array{4});
auto shared_usm = glump::make_shared_usm_buffer<int>(executor, std::array{4});
auto device_usm = glump::make_device_usm_buffer<int>(executor, std::array{4});

auto host_view = glump::host_view(glump::host, shared_usm);
auto device_view = glump::view(execution, device_usm);
```

USM storage requires an **in-order** `sycl::queue` (checked with
`GLUMP_DEBUG_ASSERT` in Debug builds). Unlike SYCL buffers, USM has no
accessor-based dependency tracking or access locking, so the in-order queue
orders sequential Glump submissions while host access to shared memory must be
sequenced explicitly by the user.

- **Host USM** (`sycl::malloc_host`) supports host views and host-token
  operations only; scoped device views and operations are compile-time errors.
- **Shared USM** (`sycl::malloc_shared`) supports both host and scoped device
  views/operations. Creating a host view waits for previously submitted work on
  the owning queue before exposing the pointer. The view is still a raw
  pointer: it does not lock out later kernel submissions, so keep it
  short-lived and do not access shared memory from the host while conflicting
  device work is in flight.
- **Device USM** (`sycl::malloc_device`) supports scoped device views and
  operations only; `host_view` is a compile-time error. Host-token operations
  (`fill`, `copy_from`, `copy_into`, `copy`, reductions) remain available as
  explicitly blocking queue submissions/copies, and `clone(glump::host, ...)`
  allocates on the source buffer's queue.

USM buffers hold a copy of their owning queue; their destructor waits on it
before calling `sycl::free`, and scoped copies use `sycl::handler::memcpy` or
kernels on that in-order queue. Using a USM buffer from another queue in the
same context is outside this automatic ordering guarantee. See
{doc}`../api/buffers` for the full operation list and capability rules.

## Toolchain notes

- **AdaptiveCpp:** the repository test build uses
  `GLUMP_SYCL_IMPLEMENTATION=AdaptiveCpp` and `glump_enable_sycl` to set launch
  rules. `GLUMP_USE_SYCL` can be defined directly when compiling with `acpp`.
  The Nix dev shell and CI use `ACPP_TARGETS=omp.library-only` because
  AdaptiveCpp 25.10 can crash in its accelerated-CPU `SubCfgFormationPass` on
  reduction kernels; override `ACPP_TARGETS=omp` to opt into the accelerated
  CPU flavor when using a toolchain without that issue.
- **DPC++:** select `GLUMP_SYCL_IMPLEMENTATION=DPC++` in the Glump test build;
  the CMake branch exists and will need validation once exercised.
- **Debug CUDA builds:** Glump's own device paths avoid libstdc++'s
  `std::array::operator[]` assertions. User kernel code can index
  `glump::pos`/`glump::extent` safely; if you use `std::array` directly in
  device code with an unoptimized libstdc++ build, you may need
  `_GLIBCXX_NO_ASSERTIONS` or an optimized build.
