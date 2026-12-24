// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(GLUMP_USE_SYCL) && GLUMP_USE_SYCL

#include "glump/data/buffer.hpp"
#include "glump/execution/sycl.hpp"
#include "glump/sycl/sycl.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace glump {

/**
 * @ingroup glump_buffers
 * @brief Tag type selecting SYCL buffer storage.
 *
 * @ref glump::storage_traits<sycl_storage> owns a `sycl::buffer<T, Dim>` and
 * exposes SYCL host/device accessors through views and operations. Use it with
 * @ref glump::executor_sycl to create buffers directly, or pass the tag
 * explicitly to @ref glump::make_buffer. Element types must be trivially
 * copyable, dimensions are limited to 1-3, and buffers are value-initialized
 * on creation (zero-initialized for arithmetic element types).
 *
 * @note Available only when `GLUMP_USE_SYCL` is enabled.
 * @see glump::executor_sycl, glump::execution_sycl, glump::sycl_accessor_access
 */
struct sycl_storage {};

namespace detail {

template <bool Minimum, typename T> constexpr T reduction_identity() noexcept {
  if constexpr (Minimum) {
    if constexpr (std::is_floating_point_v<T>) {
      return std::numeric_limits<T>::infinity();
    } else {
      return std::numeric_limits<T>::max();
    }
  } else {
    if constexpr (std::is_floating_point_v<T>) {
      return -std::numeric_limits<T>::infinity();
    } else {
      return std::numeric_limits<T>::lowest();
    }
  }
}

template <bool Minimum, typename T>
constexpr T reduction_combine(const T &lhs, const T &rhs) noexcept {
  if constexpr (Minimum) {
    return rhs < lhs ? rhs : lhs;
  } else {
    return lhs < rhs ? rhs : lhs;
  }
}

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

template <bool Minimum, typename T, size_t Dim>
T sycl_reduce_host_value(const data_buffer<T, Dim, sycl_storage> &buffer) {
  const size_t total = size(buffer);
  assert(total != 0);
  if (total == 0) {
    return T{};
  }
  const auto &storage = buffer_access::storage(buffer);
  using accessor_type = sycl_host_accessor_t<const T, Dim>;
  const accessor_type accessor(*storage.buffer);
  const T            *elements = accessor.get_pointer();
  T                   result   = elements[0];
  for (size_t index = 1; index < total; ++index) {
    result = reduction_combine<Minimum>(result, elements[index]);
  }
  return result;
}

template <bool Minimum, typename T, size_t Dim>
void sycl_reduce_value(sycl::handler                           &handler,
                       const data_buffer<T, Dim, sycl_storage> &input,
                       data_buffer<T, 1, sycl_storage>         &result) {
  static_assert(std::is_arithmetic_v<T>,
                "SYCL reductions require an arithmetic element type");

  const size_t total = size(input);

  assert(total != 0);
  assert(size(result) == 1);
  if (total == 0) {
    return;
  }

  const auto &input_storage  = buffer_access::storage(input);
  auto       &result_storage = buffer_access::storage(result);

  using input_accessor_type = sycl::accessor<T, Dim, sycl::access::mode::read>;
  using result_accessor_type =
      sycl::accessor<T, 1, sycl::access::mode::read_write>;

  const input_accessor_type  input_accessor(*input_storage.buffer, handler);
  const result_accessor_type result_accessor(*result_storage.buffer, handler);

  const auto range    = sycl_range_from_extents(extents(input));
  const T    identity = reduction_identity<Minimum, T>();
  const auto properties =
      sycl::property_list{sycl::property::reduction::initialize_to_identity{}};

  if constexpr (Minimum) {
    const auto reduction = sycl::reduction(
        result_accessor, identity, sycl::minimum<>{}, properties);

    handler.parallel_for(range, reduction, [=](auto index, auto &reducer) {
      reducer.combine(input_accessor[index]);
    });
  } else {
    const auto reduction = sycl::reduction(
        result_accessor, identity, sycl::maximum<>{}, properties);

    handler.parallel_for(range, reduction, [=](auto index, auto &reducer) {
      reducer.combine(input_accessor[index]);
    });
  }
}

} // namespace detail

/**
 * @ingroup glump_views
 * @brief SYCL accessor-backed view policy.
 *
 * Stores a SYCL accessor (host accessor or device accessor) by value and
 * translates a multidimensional position into an accessor subscript. The flat
 * offset is ignored because SYCL accessors perform their own multidimensional
 * indexing.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Accessor Concrete `sycl::accessor` or `sycl::host_accessor` type.
 */
template <typename T, size_t Dim, typename Accessor>
class sycl_accessor_access {
public:
  /// Reference type exposed by the underlying accessor.
  using reference = typename Accessor::reference;

  /**
   * @brief Moves an accessor into the policy.
   *
   * @param accessor Accessor whose lifetime defines the validity of the view.
   */
  explicit sycl_accessor_access(Accessor &&accessor)
      : accessor_(std::move(accessor)) {
  }

  /**
   * @brief Accesses an element by multidimensional position.
   *
   * @param index Position converted to a `sycl::id<Dim>`.
   * @return Reference to the accessor element.
   *
   * The flat row-major offset accepted by @ref get is ignored because SYCL
   * accessors perform their own multidimensional indexing.
   */
  [[nodiscard]] reference get(size_t /*unused*/, const pos<Dim> &index) const {
    return accessor_[detail::sycl_id_from_pos(index)];
  }

private:
  Accessor accessor_;
};

/**
 * @ingroup glump_buffers
 * @brief Storage traits implementation for @ref glump::sycl_storage.
 *
 * Owns a `sycl::buffer<T, Dim>` inside a move-only storage object and maps
 * Glump views and operations onto SYCL host and device accessors:
 * - host views own a `sycl::host_accessor` and block/synchronize with queue
 *   work until the view is destroyed;
 * - scoped views own a `sycl::accessor` bound to the command group's
 *   `sycl::handler` and are valid only while that command group is recorded;
 * - host operations (`fill_host`, `copy_from_host`, `copy_into_host`)
 *   synchronize through host accessors;
 * - scoped operations (`fill`, `copy_from`, `copy_into`) record kernels or
 *   explicit copies on the handler and complete asynchronously with the
 *   enclosing scope.
 *
 * `T` must be trivially copyable and `Dim` must be in `[1, 3]`; construction
 * value-initializes the buffer contents (zero-initializing arithmetic types).
 * No extra creation arguments are accepted. The executor passed to `make_for`
 * is currently not used to select a SYCL context; the buffer uses the SYCL
 * runtime's default context selection.
 */
template <> struct storage_traits<sycl_storage> {
private:
  template <typename T, size_t Dim, typename Accessor>
  using accessor_view_type =
      data_view<T, Dim, sycl_accessor_access<T, Dim, Accessor>>;

public:
  /// Owning storage type wrapping a `sycl::buffer<T, Dim>`.
  template <typename T, size_t Dim>
  using storage_type = detail::sycl_buffer_storage<T, Dim>;

  /**
   * @brief Convenience alias for a host view.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   */
  template <typename T, size_t Dim>
  using host_view_type =
      accessor_view_type<T, Dim, detail::sycl_host_accessor_t<T, Dim>>;

  /**
   * @brief Convenience alias for a device view.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   */
  template <typename T, size_t Dim>
  using device_view_type =
      accessor_view_type<T, Dim, detail::sycl_device_accessor_t<T, Dim>>;

  /**
   * @brief Allocates and value-initializes a SYCL buffer.
   *
   * Element values are zero-initialized for arithmetic types.
   *
   * @tparam T Trivially copyable element type.
   * @tparam Dim Number of dimensions in `[1, 3]`.
   * @tparam Args Must be empty.
   * @param extents Shape of the buffer.
   * @return Storage owning the new `sycl::buffer`.
   */
  template <typename T, size_t Dim, typename... Args>
  static storage_type<T, Dim> make(const extent<Dim> &extents,
                                   Args &&.../*unused*/) {
    static_assert(sizeof...(Args) == 0,
                  "sycl_storage does not accept extra creation arguments");
    return storage_type<T, Dim>(extents);
  }

  /**
   * @brief Allocates SYCL storage for an executor.
   *
   * The executor is currently ignored; forwards to @ref make.
   *
   * @tparam T Trivially copyable element type.
   * @tparam Dim Number of dimensions in `[1, 3]`.
   * @tparam Executor Executor type (unused).
   * @tparam Args Must be empty.
   * @param extents Shape of the buffer.
   * @param args Must be empty; forwarded to @ref make.
   * @return Storage owning the new `sycl::buffer`.
   */
  template <typename T, size_t Dim, typename Executor, typename... Args>
  static storage_type<T, Dim>
  make_for(Executor & /*unused*/, const extent<Dim> &extents, Args &&...args) {
    return make<T, Dim>(extents, std::forward<Args>(args)...);
  }

  /**
   * @brief Creates a mutable host view owning a write host accessor.
   *
   * The accessor synchronizes with queued work and blocks conflicting
   * accelerator access until the returned view (and its accessor) is destroyed.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Buffer to view.
   * @return Host view owning a read-write `sycl::host_accessor`.
   */
  template <typename T, size_t Dim>
  static host_view_type<T, Dim>
  make_host_view(data_buffer<T, Dim, sycl_storage> &buffer) {
    using accessor_type = detail::sycl_host_accessor_t<T, Dim>;

    auto &storage = detail::buffer_access::storage(buffer);

    accessor_type accessor(*storage.buffer);
    return {
        detail::buffer_access::extents(buffer),
        sycl_accessor_access<T, Dim, accessor_type>{std::move(accessor)},
    };
  }

  /**
   * @brief Creates a read-only host view owning a read host accessor.
   *
   * The accessor synchronizes with queued work and blocks conflicting
   * accelerator access until the returned view is destroyed.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Const buffer to view.
   * @return Read-only host view owning a read-only `sycl::host_accessor`.
   */
  template <typename T, size_t Dim>
  static host_view_type<const T, Dim>
  make_host_view(const data_buffer<T, Dim, sycl_storage> &buffer) {
    using accessor_type = detail::sycl_host_accessor_t<const T, Dim>;

    const auto &storage = detail::buffer_access::storage(buffer);

    accessor_type accessor(*storage.buffer);
    return {
        detail::buffer_access::extents(buffer),
        sycl_accessor_access<const T, Dim, accessor_type>{std::move(accessor)},
    };
  }

  /**
   * @brief Creates a mutable device view bound to the execution handler.
   *
   * The returned view owns a read-write `sycl::accessor` associated with the
   * command group of `execution`. It must not outlive the execution callback
   * or its command group; pass it by value into kernels.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param execution Active SYCL execution handle providing the handler.
   * @param buffer Buffer to view.
   * @return Mutable device view owning a read-write device accessor.
   */
  template <typename T, size_t Dim>
  static device_view_type<T, Dim>
  make_view(execution_sycl                    &execution,
            data_buffer<T, Dim, sycl_storage> &buffer) {
    using accessor_type = detail::sycl_device_accessor_t<T, Dim>;

    auto &storage = detail::buffer_access::storage(buffer);

    return {
        detail::buffer_access::extents(buffer),
        sycl_accessor_access<T, Dim, accessor_type>{
            accessor_type(*storage.buffer, *execution.handler_),
        },
    };
  }

  /**
   * @brief Creates a read-only device view bound to the execution handler.
   *
   * The returned view owns a read-only `sycl::accessor` associated with the
   * command group of `execution` and is valid only inside that scope.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param execution Active SYCL execution handle providing the handler.
   * @param buffer Const buffer to view.
   * @return Read-only device view owning a read-only device accessor.
   */
  template <typename T, size_t Dim>
  static device_view_type<const T, Dim>
  make_view(execution_sycl                          &execution,
            const data_buffer<T, Dim, sycl_storage> &buffer) {
    using accessor_type = detail::sycl_device_accessor_t<const T, Dim>;

    const auto &storage = detail::buffer_access::storage(buffer);

    return {
        detail::buffer_access::extents(buffer),
        sycl_accessor_access<const T, Dim, accessor_type>{
            accessor_type(*storage.buffer, *execution.handler_),
        },
    };
  }

  /**
   * @brief Fills a SYCL buffer synchronously through a host accessor.
   *
   * Empty buffers are ignored. The host accessor synchronizes with queued
   * accelerator work and blocks incompatible buffer accesses until the
   * function returns.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Buffer to fill.
   * @param value Value assigned to every element.
   */
  template <typename T, size_t Dim>
  static void fill_host(data_buffer<T, Dim, sycl_storage> &buffer,
                        const T                           &value) {
    if (empty(buffer)) {
      return;
    }

    auto &storage = detail::buffer_access::storage(buffer);

    using accessor_type =
        sycl::host_accessor<T, Dim, sycl::access::mode::read_write>;

    const accessor_type accessor(*storage.buffer);
    const size_t        total = size(buffer);

    std::fill(accessor.get_pointer(), accessor.get_pointer() + total, value);
  }

  /**
   * @brief Records a fill kernel in a SYCL execution scope.
   *
   * Empty buffers are ignored. Otherwise creates a device view and records a
   * single kernel that writes `value` to every element; completion is tied to
   * the enclosing command group's event. The kernel executes on the device
   * after the scope is submitted.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param execution Active SYCL execution handle.
   * @param buffer Buffer to fill.
   * @param value Value assigned to every element.
   */
  template <typename T, size_t Dim>
  static void fill(execution_sycl                    &execution,
                   data_buffer<T, Dim, sycl_storage> &buffer,
                   const T                           &value) {
    if (empty(buffer)) {
      return;
    }

    const auto view = make_view(execution, buffer);

    parallel_for(execution, extents(buffer), [=](const pos<Dim> &index) {
      view.at(index) = value;
    });
  }

  /**
   * @brief Copies host memory into a SYCL buffer synchronously.
   *
   * Empty buffers are ignored. Otherwise locks the buffer through a
   * read-write host accessor, synchronizes with prior work, and copies
   * `size(buffer)` elements from `src`. A null `src` is allowed only for an
   * empty buffer (asserted in Debug builds).
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Destination buffer.
   * @param src Host pointer to `size(buffer)` elements.
   */
  template <typename T, size_t Dim>
  static void copy_from_host(data_buffer<T, Dim, sycl_storage> &buffer,
                             const T                           *src) {
    const size_t total = size(buffer);

    assert(src != nullptr || total == 0);
    if (total == 0) {
      return;
    }

    auto &storage = detail::buffer_access::storage(buffer);

    using accessor_type =
        sycl::host_accessor<T, Dim, sycl::access::mode::read_write>;

    const accessor_type accessor(*storage.buffer);

    std::copy(src, src + total, accessor.get_pointer());
  }

  /**
   * @brief Records an asynchronous copy from host memory into a SYCL buffer.
   *
   * Uses `sycl::handler::copy` into a read-write device accessor. Empty buffers
   * are ignored; for non-empty buffers `src` must remain valid and unmodified
   * until the enclosing dependency completes. A null `src` is allowed only for
   * an empty buffer.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param execution Active SYCL execution handle.
   * @param buffer Destination buffer.
   * @param src Host source pointer.
   */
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

  /**
   * @brief Copies a SYCL buffer into host memory synchronously.
   *
   * Empty buffers are ignored. Otherwise locks the buffer through a read-only
   * host accessor, synchronizes with prior work, and copies `size(buffer)`
   * elements into `dst`. A null `dst` is allowed only for an empty buffer.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param buffer Const source buffer.
   * @param dst Host destination pointer.
   */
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

    const T *source = accessor.get_pointer();

    std::copy(source, source + total, dst);
  }

  /**
   * @brief Records an asynchronous copy from a SYCL buffer into host memory.
   *
   * Uses `sycl::handler::copy` from a read-only device accessor. Empty buffers
   * are ignored; for non-empty buffers `dst` must remain valid and not be read
   * until the enclosing dependency completes. A null `dst` is allowed only for
   * an empty buffer.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param execution Active SYCL execution handle.
   * @param buffer Const source buffer.
   * @param dst Host destination pointer.
   */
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

  /**
   * @brief Copies one SYCL buffer into another synchronously on the host.
   *
   * Empty buffers are ignored and copying a buffer onto itself is a no-op.
   * Otherwise locks both buffers through host accessors, synchronizing with
   * queued work and blocking conflicting device accesses until the copy
   * completes.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param destination Buffer receiving the elements.
   * @param source Source buffer.
   */
  template <typename T, size_t Dim>
  static void copy_host(data_buffer<T, Dim, sycl_storage>       &destination,
                        const data_buffer<T, Dim, sycl_storage> &source) {
    if (&destination == &source) {
      return;
    }

    const size_t total = size(destination);

    assert(total == size(source));
    if (total == 0) {
      return;
    }

    auto       &dst_storage = detail::buffer_access::storage(destination);
    const auto &src_storage = detail::buffer_access::storage(source);

    using dst_accessor_type =
        sycl::host_accessor<T, Dim, sycl::access::mode::read_write>;
    using src_accessor_type =
        sycl::host_accessor<T, Dim, sycl::access::mode::read>;

    const dst_accessor_type dst_accessor(*dst_storage.buffer);
    const src_accessor_type src_accessor(*src_storage.buffer);

    T       *dst = dst_accessor.get_pointer();
    const T *src = src_accessor.get_pointer();

    std::copy(src, src + total, dst);
  }

  /**
   * @brief Records an asynchronous copy between two SYCL buffers.
   *
   * Empty buffers are ignored and copying a buffer onto itself is a no-op.
   * Otherwise records a parallel kernel on the execution handler that writes
   * the source elements into the destination; completion is tied to the
   * enclosing command group's event without waiting on the host.
   *
   * @tparam T Element type.
   * @tparam Dim Number of dimensions.
   * @param execution Active SYCL execution handle.
   * @param destination Buffer receiving the elements.
   * @param source Source buffer.
   */
  template <typename T, size_t Dim>
  static void copy(execution_sycl                          &execution,
                   data_buffer<T, Dim, sycl_storage>       &destination,
                   const data_buffer<T, Dim, sycl_storage> &source) {
    if (&destination == &source) {
      return;
    }

    const size_t total = size(destination);

    assert(total == size(source));
    if (total == 0) {
      return;
    }

    const auto src_view = make_view(execution, source);
    const auto dst_view = make_view(execution, destination);

    parallel_for(execution, extents(destination), [=](const pos<Dim> &index) {
      dst_view.at(index) = src_view.at(index);
    });
  }

  /**
   * @brief Computes the minimum element of a SYCL buffer synchronously.
   *
   * Empty buffers are rejected by a Debug assertion. Otherwise the scan runs
   * through a blocking read-only host accessor, synchronizing with queued work
   * and blocking conflicting device accesses until the scan finishes.
   *
   * @tparam T Element type supporting `operator<`.
   * @tparam Dim Number of dimensions.
   * @param buffer Non-empty buffer to reduce.
   * @return Minimum element value.
   */
  template <typename T, size_t Dim>
  static T min_value_host(const data_buffer<T, Dim, sycl_storage> &buffer) {
    return detail::sycl_reduce_host_value<true>(buffer);
  }

  /**
   * @brief Computes the maximum element of a SYCL buffer synchronously.
   *
   * Empty buffers are rejected by a Debug assertion. Otherwise the scan runs
   * through a blocking read-only host accessor, synchronizing with queued work
   * and blocking conflicting device accesses until the scan finishes.
   *
   * @tparam T Element type supporting `operator<`.
   * @tparam Dim Number of dimensions.
   * @param buffer Non-empty buffer to reduce.
   * @return Maximum element value.
   */
  template <typename T, size_t Dim>
  static T max_value_host(const data_buffer<T, Dim, sycl_storage> &buffer) {
    return detail::sycl_reduce_host_value<false>(buffer);
  }

  /**
   * @brief Records a parallel minimum reduction on the SYCL handler.
   *
   * Empty inputs are rejected by a Debug assertion. Otherwise records a single
   * `sycl::handler::parallel_for` using a SYCL reduction (`sycl::minimum<>`,
   * initialized to `std::numeric_limits<T>::infinity()` for floating-point
   * types and `std::numeric_limits<T>::max()` otherwise) that writes the
   * minimum into the single element of `result`.
   *
   * The operation is asynchronous: it never waits for the queue, creates a
   * temporary buffer, or reads the result back to the host. Wait on the
   * enclosing dependency and explicitly copy the result out before observing
   * it.
   *
   * @tparam T Arithmetic element type.
   * @tparam Dim Number of dimensions of the input.
   * @param execution Active SYCL execution handle.
   * @param input Non-empty input buffer to reduce.
   * @param result One-element result buffer.
   */
  template <typename T, size_t Dim>
  static void min_value(execution_sycl                          &execution,
                        const data_buffer<T, Dim, sycl_storage> &input,
                        data_buffer<T, 1, sycl_storage>         &result) {

    detail::sycl_reduce_value<true>(*execution.handler_, input, result);
  }

  /**
   * @brief Records a parallel maximum reduction on the SYCL handler.
   *
   * Empty inputs are rejected by a Debug assertion. Otherwise records a single
   * `sycl::handler::parallel_for` using a SYCL reduction (`sycl::maximum<>`,
   * initialized to `-std::numeric_limits<T>::infinity()` for floating-point
   * types and `std::numeric_limits<T>::lowest()` otherwise) that writes the
   * maximum into the single element of `result`.
   *
   * The operation is asynchronous: it never waits for the queue, creates a
   * temporary buffer, or reads the result back to the host. Wait on the
   * enclosing dependency and explicitly copy the result out before observing
   * it.
   *
   * @tparam T Arithmetic element type.
   * @tparam Dim Number of dimensions of the input.
   * @param execution Active SYCL execution handle.
   * @param input Non-empty input buffer to reduce.
   * @param result One-element result buffer.
   */
  template <typename T, size_t Dim>
  static void max_value(execution_sycl                          &execution,
                        const data_buffer<T, Dim, sycl_storage> &input,
                        data_buffer<T, 1, sycl_storage>         &result) {
    detail::sycl_reduce_value<false>(*execution.handler_, input, result);
  }
};

} // namespace glump

#endif
