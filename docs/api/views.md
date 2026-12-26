<!-- SPDX-License-Identifier: Apache-2.0 -->

# Views

Non-owning views and context-specific view creation functions. A
`glump::data_view` stores its shape, row-major strides, and an access policy by
value; the underlying data remains owned by the buffer. Host views use a raw
pointer policy (also shared by USM views), while scoped SYCL buffer views own a
device accessor valid only for the enclosing command group. See
{doc}`../guides/data-and-views` and {doc}`../guides/sycl`.

```{doxygengroup} glump_views
:content-only:
```
