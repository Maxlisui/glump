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

/**
 * @ingroup glump_buffers
 * @brief Tag type selecting host storage backed by `std::vector<T>`.
 *
 * @ref glump::storage_traits<host_storage> stores elements in a
 * `std::vector<T>` sized to the product of the extents. Host buffers are
 * allocated immediately, support all dimensions, and can be viewed from
 * @ref glump::host, @ref glump::execution_cpu, or directly with
 * @ref glump::host_view. This is the default storage policy of
 * @ref glump::data_buffer and @ref glump::make_buffer.
 *
 * @see glump::data_buffer, glump::host_buffer, glump::host_view
 */
struct host_storage {};

/**
 * @ingroup glump_views
 * @brief Host access policy holding a raw pointer.
 *
 * Used as the access policy of host views created by
 * @ref glump::host_view and @ref glump::view for host storage. The policy is
 * non-owning and accesses `pointer[flat]`, ignoring the multidimensional
 * position because host storage is contiguous in row-major order.
 *
 * @tparam T Element type; const-qualified for read-only views.
 * @tparam Dim Number of dimensions.
 */
template <typename T, size_t Dim> class host_pointer_access {
public:
  /// Reference type returned by @ref get; `T &` (or `const U &` when `T` is
  /// const).
  using reference = T &;

  /**
   * @brief Wraps a pointer to the first element.
   *
   * @param pointer Non-owning pointer to contiguous storage. It must remain
   *                valid while the view is used.
   */
  explicit host_pointer_access(T *pointer) noexcept : pointer_(pointer) {
  }

  /**
   * @brief Returns a reference to an element by flat offset.
   *
   * @param flat Row-major element offset within the viewed storage.
   * @return Reference to `pointer_[flat]`.
   *
   * The multidimensional position accepted by @ref get is ignored by this
   * policy; host storage is contiguous and addressed by `flat` alone.
   */
  [[nodiscard]] reference get(size_t flat,
                              const pos<Dim> & /*unused*/) const noexcept {
    return pointer_[flat];
  }

private:
  T *pointer_;
};

namespace detail {

template <bool Minimum, typename T, size_t Dim>
T reduce_host_value(const data_buffer<T, Dim, host_storage> &buffer) {
  const auto &storage = buffer_access::storage(buffer);
  assert(!storage.empty());
  if (storage.empty()) {
    return T{};
  }
  T result = storage.front();
  for (const auto &element : storage) {
    if constexpr (Minimum) {
      if (element < result) {
        result = element;
      }
    } else {
      if (result < element) {
        result = element;
      }
    }
  }
  return result;
}

} // namespace detail

/**
 * @ingroup glump_buffers
 * @brief Storage traits implementation for @ref glump::host_storage.
 *
 * Stores elements in a contiguous `std::vector<T>` and implements view
 * creation and operations synchronously on the host. It is the reference
 * implementation of the @ref glump::storage_traits contract: host views hold a
 * @ref glump::host_pointer_access, scoped views over
 * @ref glump::execution_cpu are host views, and all host and scoped operations
 * execute immediately on the calling thread.
 */
template <> struct storage_traits<host_storage> {
  /// Backing container type for host storage.
  template <typename T, size_t Dim> using storage_type = std::vector<T>;

  /**
   * @brief Convenience alias for a host view.
   *
   * Equivalent to `data_view<T, Dim, host_pointer_access<T, Dim>>`.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   */
  template <typename T, size_t Dim>
  using host_view_type = data_view<T, Dim, host_pointer_access<T, Dim>>;

  /**
   * @brief Convenience alias for a device view.
   *
   * For the host storage policy this is equivalent to `host_view_type`.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   */
  template <typename T, size_t Dim>
  using device_view_type = data_view<T, Dim, host_pointer_access<T, Dim>>;

  /**
   * @brief Allocates host storage for an extent.
   *
   * With no extra arguments, creates a `std::vector<T>` of
   * `flat_size(extents)` value-initialized elements. Additional arguments are
   * forwarded to the `std::vector<T>` constructor and the resulting size must
   * equal `flat_size(extents)` (checked with an assertion).
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @tparam Args Vector constructor argument types.
   * @param extents Shape of the buffer.
   * @param args Optional `std::vector<T>` constructor arguments.
   * @return Allocated vector with `flat_size(extents)` elements.
   */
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

  /**
   * @brief Allocates host storage, ignoring the executor.
   *
   * Host allocation needs no executor state; forwards directly to @ref make.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @tparam Executor Executor type (unused).
   * @tparam Args Vector constructor argument types.
   * @param extents Shape of the buffer.
   * @param args Optional `std::vector<T>` constructor arguments.
   * @return Allocated vector with `flat_size(extents)` elements.
   */
  template <typename T, size_t Dim, typename Executor, typename... Args>
  static storage_type<T, Dim>
  make_for(Executor & /*unused*/, const extent<Dim> &extents, Args &&...args) {
    return make<T, Dim>(extents, std::forward<Args>(args)...);
  }

  /**
   * @brief Creates a mutable host view over a buffer's vector storage.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Buffer whose storage is viewed.
   * @return View holding the vector's data pointer.
   */
  template <typename T, size_t Dim>
  static host_view_type<T, Dim>
  make_host_view(data_buffer<T, Dim, host_storage> &buffer) {
    auto &storage = detail::buffer_access::storage(buffer);
    return {
        detail::buffer_access::extents(buffer),
        host_pointer_access<T, Dim>{storage.data()},
    };
  }

  /**
   * @brief Creates a read-only host view over a const buffer's storage.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Const buffer whose storage is viewed.
   * @return Read-only view holding a const data pointer.
   */
  template <typename T, size_t Dim>
  static host_view_type<const T, Dim>
  make_host_view(const data_buffer<T, Dim, host_storage> &buffer) {
    const auto &storage = detail::buffer_access::storage(buffer);
    return {
        detail::buffer_access::extents(buffer),
        host_pointer_access<const T, Dim>{storage.data()},
    };
  }

  /**
   * @brief Creates a mutable view for a CPU execution scope.
   *
   * Host storage requires no scope-specific accessor, so this is equivalent to
   * @ref make_host_view.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Buffer whose storage is viewed.
   * @return Mutable host view.
   */
  template <typename T, size_t Dim>
  static host_view_type<T, Dim>
  make_view(execution_cpu & /*unused*/,
            data_buffer<T, Dim, host_storage> &buffer) {
    return make_host_view(buffer);
  }

  /**
   * @brief Creates a read-only view for a CPU execution scope.
   *
   * Equivalent to the const @ref make_host_view overload.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Const buffer whose storage is viewed.
   * @return Read-only host view.
   */
  template <typename T, size_t Dim>
  static host_view_type<const T, Dim>
  make_view(execution_cpu & /*unused*/, const host_buffer<T, Dim> &buffer) {
    return make_host_view(buffer);
  }

  /**
   * @brief Fills host storage synchronously using `std::fill`.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Buffer to fill.
   * @param value Value assigned to all elements.
   */
  template <typename T, size_t Dim>
  static void fill_host(host_buffer<T, Dim> &buffer, const T &value) {
    auto &storage = detail::buffer_access::storage(buffer);
    std::fill(storage.begin(), storage.end(), value);
  }

  /**
   * @brief Fills host storage inside a CPU execution scope.
   *
   * CPU execution is synchronous, so this forwards to @ref fill_host.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Buffer to fill.
   * @param value Value assigned to all elements.
   */
  template <typename T, size_t Dim>
  static void fill(execution_cpu & /*unused*/,
                   host_buffer<T, Dim> &buffer,
                   const T             &value) {
    fill_host(buffer, value);
  }

  /**
   * @brief Copies from host memory into host storage.
   *
   * Copies `storage.size()` elements from `src` with `std::copy`. A null `src`
   * is allowed only when the buffer is empty; Debug builds assert this.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Destination buffer.
   * @param src Source pointer to `size(buffer)` contiguous elements.
   */
  template <typename T, size_t Dim>
  static void copy_from_host(host_buffer<T, Dim> &buffer, const T *src) {
    auto &storage = detail::buffer_access::storage(buffer);

    const size_t size = storage.size();

    assert(src != nullptr || size == 0);
    if (size != 0) {
      std::copy(src, src + size, storage.begin());
    }
  }

  /**
   * @brief Copies from host memory inside a CPU execution scope.
   *
   * Forwards to @ref copy_from_host.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Destination buffer.
   * @param src Source host pointer.
   */
  template <typename T, size_t Dim>
  static void copy_from(execution_cpu & /*unused*/,
                        host_buffer<T, Dim> &buffer,
                        const T             *src) {
    copy_from_host(buffer, src);
  }

  /**
   * @brief Copies host storage into host memory.
   *
   * Copies `storage.size()` elements to `dst` with `std::copy`. A null `dst` is
   * allowed only when the buffer is empty; Debug builds assert this.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Source buffer.
   * @param dst Destination pointer for `size(buffer)` elements.
   */
  template <typename T, size_t Dim>
  static void copy_into_host(const host_buffer<T, Dim> &buffer, T *dst) {
    const auto &storage = detail::buffer_access::storage(buffer);

    const size_t size = storage.size();

    assert(dst != nullptr || size == 0);
    if (size != 0) {
      std::copy(storage.begin(), storage.end(), dst);
    }
  }

  /**
   * @brief Copies host storage into host memory inside a CPU scope.
   *
   * Forwards to @ref copy_into_host.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Source buffer.
   * @param dst Destination host pointer.
   */
  template <typename T, size_t Dim>
  static void copy_into(execution_cpu & /*unused*/,
                        const host_buffer<T, Dim> &buffer,
                        T                         *dst) {
    copy_into_host(buffer, dst);
  }

  /**
   * @brief Copies one host buffer into another synchronously.
   *
   * Copies all elements between the underlying vectors. Both buffers must have
   * the same size; copying a buffer onto itself is a no-op.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param destination Buffer receiving the elements.
   * @param source Source buffer.
   */
  template <typename T, size_t Dim>
  static void copy_host(host_buffer<T, Dim>       &destination,
                        const host_buffer<T, Dim> &source) {
    if (&destination == &source) {
      return;
    }

    auto &destination_storage  = detail::buffer_access::storage(destination);
    const auto &source_storage = detail::buffer_access::storage(source);

    assert(destination_storage.size() == source_storage.size());

    std::copy(source_storage.begin(),
              source_storage.end(),
              destination_storage.begin());
  }

  /**
   * @brief Copies one host buffer into another inside a CPU scope.
   *
   * CPU execution is synchronous, so this forwards to @ref copy_host.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param execution Unused CPU execution handle.
   * @param destination Buffer receiving the elements.
   * @param source Source buffer.
   */
  template <typename T, size_t Dim>
  static void copy(execution_cpu & /*unused*/,
                   host_buffer<T, Dim>       &destination,
                   const host_buffer<T, Dim> &source) {
    copy_host(destination, source);
  }

  /**
   * @brief Computes the minimum element of a host buffer.
   *
   * Scans the underlying vector with `operator<`. The buffer must not be
   * empty; Debug builds assert this.
   *
   * @tparam T Element type supporting `operator<`.
   * @tparam Dim Number of dimensions.
   * @param buffer Non-empty buffer to reduce.
   * @return Minimum element value.
   */
  template <typename T, size_t Dim>
  static T min_value_host(const host_buffer<T, Dim> &buffer) {
    return detail::reduce_host_value<true>(buffer);
  }

  /**
   * @brief Computes the maximum element of a host buffer.
   *
   * Scans the underlying vector with `operator<`. The buffer must not be
   * empty; Debug builds assert this.
   *
   * @tparam T Element type supporting `operator<`.
   * @tparam Dim Number of dimensions.
   * @param buffer Non-empty buffer to reduce.
   * @return Maximum element value.
   */
  template <typename T, size_t Dim>
  static T max_value_host(const host_buffer<T, Dim> &buffer) {
    return detail::reduce_host_value<false>(buffer);
  }

  /**
   * @brief Reduces a host buffer to its minimum inside a CPU scope.
   *
   * Computes the minimum synchronously and stores it in the single element of
   * `result`.
   *
   * @tparam T Element type supporting `operator<`.
   * @tparam Dim Number of dimensions of the input.
   * @param execution Unused CPU execution handle.
   * @param input Non-empty input buffer to reduce.
   * @param result One-element result buffer.
   */
  template <typename T, size_t Dim>
  static void min_value(execution_cpu & /*unused*/,
                        const host_buffer<T, Dim> &input,
                        host_buffer<T, 1>         &result) {
    auto &result_storage = detail::buffer_access::storage(result);

    assert(result_storage.size() == 1);

    result_storage[0] = min_value_host(input);
  }

  /**
   * @brief Reduces a host buffer to its maximum inside a CPU scope.
   *
   * Computes the maximum synchronously and stores it in the single element of
   * `result`.
   *
   * @tparam T Element type supporting `operator<`.
   * @tparam Dim Number of dimensions of the input.
   * @param execution Unused CPU execution handle.
   * @param input Non-empty input buffer to reduce.
   * @param result One-element result buffer.
   */
  template <typename T, size_t Dim>
  static void max_value(execution_cpu & /*unused*/,
                        const host_buffer<T, Dim> &input,
                        host_buffer<T, 1>         &result) {
    auto &result_storage = detail::buffer_access::storage(result);

    assert(result_storage.size() == 1);

    result_storage[0] = max_value_host(input);
  }
};

} // namespace glump
