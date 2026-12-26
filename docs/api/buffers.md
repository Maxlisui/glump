<!-- SPDX-License-Identifier: Apache-2.0 -->

# Buffers and operations

Buffer owners, storage policy tags, factories, metadata, and data operations.
Buffers own their elements through a storage policy: `host_storage` uses a
`std::vector<T>`, `sycl_storage` wraps a `sycl::buffer<T, Dim>`, and the USM
policies (`sycl_usm_host_storage`, `sycl_usm_shared_storage`,
`sycl_usm_device_storage`) own host, shared, or device SYCL USM allocations.
The
free functions below forward to the `storage_traits<Storage>` specialization;
host operations take `glump::host` first, and scoped operations take an
execution handle first. See {doc}`../guides/data-and-views` and
{doc}`../guides/extending`.

```{doxygengroup} glump_buffers
:content-only:
```
