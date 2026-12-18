// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(GLUMP_USE_SYCL) && GLUMP_USE_SYCL

#include "glump/data/buffer.hpp"
#include "glump/execution/sycl.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>

namespace glump {

/** @ingroup glump_buffers */
struct sycl_storage {};

namespace detail {

template <typename T, size_t Dim>
using sycl_device_accessor_t = std::conditional_t<
    std::is_const_v<T>,
    sycl::accessor<std::remove_const_t<T>, Dim, sycl::access::mode::read>,
    sycl::
        accessor<std::remove_const_t<T>, Dim, sycl::access::mode::read_write>>;

template <typename T, size_t Dim>
using sycl_host_accessor_t = std::conditional_t<
    std::is_const_v<T>,
    sycl::host_accessor<std::remove_const_t<T>, Dim, sycl::access::mode::read>,
    sycl::host_accessor<std::remove_const_t<T>,
                        Dim,
                        sycl::access::mode::read_write>>;

template <typename T, size_t Dim> struct sycl_buffer_storage {
  explicit sycl_buffer_storage(const extent<Dim> &extents)
      : buffer(std::make_unique<sycl::buffer<T, Dim>>(
            sycl_range_from_extents(extents))) {
    static_assert(!std::is_const_v<T>,
                  "SYCL buffer storage requires non-const T");
    static_assert(std::is_trivially_copyable_v<T>,
                  "SYCL buffers require trivially copyable T");
    static_assert(Dim >= 1 && Dim <= 3, "SYCL buffers support 1-3 dimensions");

    const size_t total = flat_size(extents);
    if (total == 0) {
      return;
    }

    const sycl::host_accessor<T, Dim, sycl::access::mode::read_write> access(
        *buffer);
    std::fill(access.get_pointer(), access.get_pointer() + total, T{});
  }

  sycl_buffer_storage(sycl_buffer_storage &&) noexcept            = default;
  sycl_buffer_storage &operator=(sycl_buffer_storage &&) noexcept = default;

  sycl_buffer_storage(const sycl_buffer_storage &)            = delete;
  sycl_buffer_storage &operator=(const sycl_buffer_storage &) = delete;

  ~sycl_buffer_storage() = default;

  std::unique_ptr<sycl::buffer<T, Dim>> buffer;
};

} // namespace detail

template <typename T, size_t Dim, typename Accessor>
class sycl_accessor_access {
public:
  using reference = typename Accessor::reference;

  explicit sycl_accessor_access(Accessor &&accessor)
      : accessor_(std::move(accessor)) {
  }

  [[nodiscard]] reference get(size_t /*unused*/, const pos<Dim> &index) const {
    return accessor_[detail::sycl_id_from_pos(index)];
  }

private:
  Accessor accessor_;
};

template <> struct storage_traits<sycl_storage> {
  template <typename T, size_t Dim>
  using storage_type = detail::sycl_buffer_storage<T, Dim>;

  template <typename T, size_t Dim, typename... Args>
  static storage_type<T, Dim> make(const extent<Dim> &extents,
                                   Args &&.../*unused*/) {
    static_assert(sizeof...(Args) == 0,
                  "sycl_storage does not accept extra creation arguments");
    return storage_type<T, Dim>(extents);
  }

  template <typename T, size_t Dim, typename Executor, typename... Args>
  static storage_type<T, Dim>
  make_for(Executor & /*unused*/, const extent<Dim> &extents, Args &&...args) {
    return make<T, Dim>(extents, std::forward<Args>(args)...);
  }

  template <typename T, size_t Dim>
  static data_view<
      T,
      Dim,
      sycl_accessor_access<T, Dim, detail::sycl_host_accessor_t<T, Dim>>>
  make_host_view(data_buffer<T, Dim, sycl_storage> &buffer) {
    auto &storage       = detail::buffer_access::storage(buffer);
    using accessor_type = detail::sycl_host_accessor_t<T, Dim>;
    accessor_type accessor(*storage.buffer);
    return {
        detail::buffer_access::extents(buffer),
        sycl_accessor_access<T, Dim, accessor_type>{std::move(accessor)},
    };
  }

  template <typename T, size_t Dim>
  static data_view<
      const T,
      Dim,
      sycl_accessor_access<const T,
                           Dim,
                           detail::sycl_host_accessor_t<const T, Dim>>>
  make_host_view(const data_buffer<T, Dim, sycl_storage> &buffer) {
    const auto &storage = detail::buffer_access::storage(buffer);
    using accessor_type = detail::sycl_host_accessor_t<const T, Dim>;
    accessor_type accessor(*storage.buffer);
    return {
        detail::buffer_access::extents(buffer),
        sycl_accessor_access<const T, Dim, accessor_type>{std::move(accessor)},
    };
  }

  template <typename T, size_t Dim>
  static data_view<
      T,
      Dim,
      sycl_accessor_access<T, Dim, detail::sycl_device_accessor_t<T, Dim>>>
  make_view(execution_sycl                    &execution,
            data_buffer<T, Dim, sycl_storage> &buffer) {
    auto &storage       = detail::buffer_access::storage(buffer);
    using accessor_type = detail::sycl_device_accessor_t<T, Dim>;
    return {
        detail::buffer_access::extents(buffer),
        sycl_accessor_access<T, Dim, accessor_type>{
            accessor_type(*storage.buffer, *execution.handler_),
        },
    };
  }

  template <typename T, size_t Dim>
  static data_view<
      const T,
      Dim,
      sycl_accessor_access<const T,
                           Dim,
                           detail::sycl_device_accessor_t<const T, Dim>>>
  make_view(execution_sycl                          &execution,
            const data_buffer<T, Dim, sycl_storage> &buffer) {
    const auto &storage = detail::buffer_access::storage(buffer);
    using accessor_type = detail::sycl_device_accessor_t<const T, Dim>;
    return {
        detail::buffer_access::extents(buffer),
        sycl_accessor_access<const T, Dim, accessor_type>{
            accessor_type(*storage.buffer, *execution.handler_),
        },
    };
  }

  template <typename T, size_t Dim>
  static void fill_host(data_buffer<T, Dim, sycl_storage> &buffer,
                        const T                           &value) {
    if (empty(buffer)) {
      return;
    }
    auto &storage = detail::buffer_access::storage(buffer);
    const sycl::host_accessor<T, Dim, sycl::access::mode::read_write> accessor(
        *storage.buffer);
    const size_t total = size(buffer);
    std::fill(accessor.get_pointer(), accessor.get_pointer() + total, value);
  }

  template <typename T, size_t Dim>
  static void fill(execution_sycl                    &execution,
                   data_buffer<T, Dim, sycl_storage> &buffer,
                   const T                           &value) {
    if (empty(buffer)) {
      return;
    }
    const auto view = make_view(execution, buffer);
    parallel_for(
        execution, extents(buffer), [view, value](const pos<Dim> &index) {
          view.at(index) = value;
        });
  }

  template <typename T, size_t Dim>
  static void copy_from_host(data_buffer<T, Dim, sycl_storage> &buffer,
                             const T                           *src) {
    const size_t total = size(buffer);
    assert(src != nullptr || total == 0);
    if (total == 0) {
      return;
    }
    auto &storage = detail::buffer_access::storage(buffer);
    const sycl::host_accessor<T, Dim, sycl::access::mode::read_write> accessor(
        *storage.buffer);
    std::copy(src, src + total, accessor.get_pointer());
  }

  template <typename T, size_t Dim>
  static void copy_from(execution_sycl                    &execution,
                        data_buffer<T, Dim, sycl_storage> &buffer,
                        const T                           *src) {
    const size_t total = size(buffer);
    assert(src != nullptr || total == 0);
    if (total == 0) {
      return;
    }
    auto &storage       = detail::buffer_access::storage(buffer);
    using accessor_type = detail::sycl_device_accessor_t<T, Dim>;
    const accessor_type accessor(*storage.buffer, *execution.handler_);
    execution.handler_->copy(src, accessor);
  }

  template <typename T, size_t Dim>
  static void copy_into_host(const data_buffer<T, Dim, sycl_storage> &buffer,
                             T                                       *dst) {
    const size_t total = size(buffer);
    assert(dst != nullptr || total == 0);
    if (total == 0) {
      return;
    }
    const auto &storage = detail::buffer_access::storage(buffer);
    using accessor_type = detail::sycl_host_accessor_t<const T, Dim>;
    const accessor_type accessor(*storage.buffer);
    const T            *source = accessor.get_pointer();
    std::copy(source, source + total, dst);
  }

  template <typename T, size_t Dim>
  static void copy_into(execution_sycl                          &execution,
                        const data_buffer<T, Dim, sycl_storage> &buffer,
                        T                                       *dst) {
    const size_t total = size(buffer);
    assert(dst != nullptr || total == 0);
    if (total == 0) {
      return;
    }
    const auto &storage = detail::buffer_access::storage(buffer);
    using accessor_type = detail::sycl_device_accessor_t<const T, Dim>;
    const accessor_type accessor(*storage.buffer, *execution.handler_);
    execution.handler_->copy(accessor, dst);
  }
};

} // namespace glump

#endif
