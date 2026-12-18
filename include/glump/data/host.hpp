// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "glump/data/buffer.hpp"
#include "glump/execution/cpu.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <utility>
#include <vector>

namespace glump {

/** @ingroup glump_buffers */
struct host_storage {};

template <typename T, size_t Dim> class host_pointer_access {
public:
  using reference = T &;

  explicit host_pointer_access(T *pointer) noexcept : pointer_(pointer) {
  }

  [[nodiscard]] reference get(size_t flat,
                              const pos<Dim> & /*unused*/) const noexcept {
    return pointer_[flat];
  }

private:
  T *pointer_;
};

template <> struct storage_traits<host_storage> {
  template <typename T, size_t Dim> using storage_type = std::vector<T>;

  template <typename T, size_t Dim, typename... Args>
  static storage_type<T, Dim> make(const extent<Dim> &extents, Args &&...args) {
    if constexpr (sizeof...(Args) == 0) {
      return storage_type<T, Dim>(detail::flat_size(extents));
    } else {
      storage_type<T, Dim> result(std::forward<Args>(args)...);
      assert(result.size() == detail::flat_size(extents));
      return result;
    }
  }

  template <typename T, size_t Dim, typename Executor, typename... Args>
  static storage_type<T, Dim>
  make_for(Executor & /*unused*/, const extent<Dim> &extents, Args &&...args) {
    return make<T, Dim>(extents, std::forward<Args>(args)...);
  }

  template <typename T, size_t Dim>
  static data_view<T, Dim, host_pointer_access<T, Dim>>
  make_host_view(data_buffer<T, Dim, host_storage> &buffer) {
    auto &storage = detail::buffer_access::storage(buffer);
    return {
        detail::buffer_access::extents(buffer),
        host_pointer_access<T, Dim>{storage.data()},
    };
  }

  template <typename T, size_t Dim>
  static data_view<const T, Dim, host_pointer_access<const T, Dim>>
  make_host_view(const data_buffer<T, Dim, host_storage> &buffer) {
    const auto &storage = detail::buffer_access::storage(buffer);
    return {
        detail::buffer_access::extents(buffer),
        host_pointer_access<const T, Dim>{storage.data()},
    };
  }

  template <typename T, size_t Dim>
  static data_view<T, Dim, host_pointer_access<T, Dim>>
  make_view(execution_cpu & /*unused*/,
            data_buffer<T, Dim, host_storage> &buffer) {
    return make_host_view(buffer);
  }

  template <typename T, size_t Dim>
  static data_view<const T, Dim, host_pointer_access<const T, Dim>>
  make_view(execution_cpu & /*unused*/,
            const data_buffer<T, Dim, host_storage> &buffer) {
    return make_host_view(buffer);
  }

  template <typename T, size_t Dim>
  static void fill_host(data_buffer<T, Dim, host_storage> &buffer,
                        const T                           &value) {
    auto &storage = detail::buffer_access::storage(buffer);
    std::fill(storage.begin(), storage.end(), value);
  }

  template <typename T, size_t Dim>
  static void fill(execution_cpu & /*unused*/,
                   data_buffer<T, Dim, host_storage> &buffer,
                   const T                           &value) {
    fill_host(buffer, value);
  }

  template <typename T, size_t Dim>
  static void copy_from_host(data_buffer<T, Dim, host_storage> &buffer,
                             const T                           *src) {
    auto        &storage = detail::buffer_access::storage(buffer);
    const size_t length  = storage.size();
    assert(src != nullptr || length == 0);
    if (length != 0) {
      std::copy(src, src + length, storage.begin());
    }
  }

  template <typename T, size_t Dim>
  static void copy_from(execution_cpu & /*unused*/,
                        data_buffer<T, Dim, host_storage> &buffer,
                        const T                           *src) {
    copy_from_host(buffer, src);
  }

  template <typename T, size_t Dim>
  static void copy_into_host(const data_buffer<T, Dim, host_storage> &buffer,
                             T                                       *dst) {
    const auto  &storage = detail::buffer_access::storage(buffer);
    const size_t length  = storage.size();
    assert(dst != nullptr || length == 0);
    if (length != 0) {
      std::copy(storage.begin(), storage.end(), dst);
    }
  }

  template <typename T, size_t Dim>
  static void copy_into(execution_cpu & /*unused*/,
                        const data_buffer<T, Dim, host_storage> &buffer,
                        T                                       *dst) {
    copy_into_host(buffer, dst);
  }
};

} // namespace glump
