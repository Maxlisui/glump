// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(GLUMP_USE_SYCL) && GLUMP_USE_SYCL

#include "glump/data/buffer.hpp"
#include "glump/data/host.hpp"
#include "glump/execution/sycl.hpp"
#include "glump/sycl/sycl.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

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

/**
 * @ingroup glump_buffers
 * @brief Access capability of a SYCL USM storage policy.
 *
 * Determines where allocations made by @ref glump::usm_storage can be
 * accessed: host memory is accessible only on the host, shared memory is
 * accessible from both host and device, and device memory is accessible only
 * from device kernels.
 */
enum class usm_access : std::uint8_t {
  host,   ///< Host-only USM (`sycl::malloc_host`).
  shared, ///< Host- and device-accessible USM (`sycl::malloc_shared`).
  device, ///< Device-only USM (`sycl::malloc_device`).
};

/**
 * @ingroup glump_buffers
 * @brief Tag type selecting a SYCL USM storage policy.
 *
 * @ref glump::storage_traits<usm_storage<Access>> allocates USM memory using
 * the matching `sycl::malloc_*` function on the queue of a
 * @ref glump::executor_sycl. USM allocations require an in-order queue; create
 * them through @ref glump::make_host_usm_buffer,
 * @ref glump::make_shared_usm_buffer, @ref glump::make_device_usm_buffer, or
 * `make_buffer<T, Storage>(executor, extents)`. The three access modes are
 * exposed as the aliases @ref glump::sycl_usm_host_storage,
 * @ref glump::sycl_usm_shared_storage, and
 * @ref glump::sycl_usm_device_storage.
 *
 * Host-accessible policies can create host views; device-accessible policies
 * can create scoped views. A shared allocation supports both view kinds.
 * USM has no accessor-based dependency tracking: scoped operations on the same
 * in-order queue are ordered by submission, while host access through a host
 * view is synchronized on view creation but otherwise must not overlap queued
 * device work. See @ref glump::storage_traits<usm_storage<Access>>.
 *
 * @tparam Access USM access mode defining the allocation's capabilities.
 */
template <usm_access Access> struct usm_storage {
  /// Access mode encoded by this policy.
  static constexpr usm_access access = Access;
  /// Whether host views and direct host access are valid for this policy.
  static constexpr bool host_accessible = Access != usm_access::device;
  /// Whether scoped device views and kernel access are valid for this policy.
  static constexpr bool device_accessible = Access != usm_access::host;
};

/// @ingroup glump_buffers
/// @brief Tag selecting host-only USM storage (`sycl::malloc_host`).
using sycl_usm_host_storage = usm_storage<usm_access::host>;
/// @ingroup glump_buffers
/// @brief Tag selecting shared USM storage (`sycl::malloc_shared`).
using sycl_usm_shared_storage = usm_storage<usm_access::shared>;
/// @ingroup glump_buffers
/// @brief Tag selecting device-only USM storage (`sycl::malloc_device`).
using sycl_usm_device_storage = usm_storage<usm_access::device>;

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

template <typename> inline constexpr bool always_false_v = false;

template <usm_access Access, typename T>
T *usm_allocate(const sycl::queue &queue, size_t count) {
  if constexpr (Access == usm_access::host) {
    return sycl::malloc_host<T>(count, queue);
  } else if constexpr (Access == usm_access::shared) {
    return sycl::malloc_shared<T>(count, queue);
  } else {
    return sycl::malloc_device<T>(count, queue);
  }
}

template <typename T> struct sycl_usm_deleter {
  mutable sycl::queue queue;

  void operator()(T *pointer) const {
    if (pointer == nullptr) {
      return;
    }

    queue.wait();
    sycl::free(pointer, queue.get_context());
  }
};

template <typename T>
void usm_blocking_fill(sycl::queue &queue,
                       T           *pointer,
                       size_t       count,
                       const T     &value) {
  if (count == 0) {
    return;
  }

  const auto range = sycl::range<1>{count};

  auto event = queue.submit([&](auto &handler) {
    handler.parallel_for(range, [=](auto index) { pointer[index[0]] = value; });
  });

  event.wait_and_throw();
}

template <typename T>
void usm_blocking_memcpy(sycl::queue &queue,
                         T           *destination,
                         const T     *source,
                         size_t       count) {
  if (count == 0) {
    return;
  }

  void       *dst = static_cast<void *>(destination);
  const void *src = static_cast<const void *>(source);

  auto event = queue.memcpy(dst, src, count * sizeof(T));

  event.wait_and_throw();
}

template <usm_access Access, typename T, size_t Dim>
struct sycl_usm_buffer_storage {
  using allocation_type = std::unique_ptr<T, sycl_usm_deleter<T>>;
  using pointer         = typename allocation_type::pointer;

  static_assert(!std::is_const_v<T>, "SYCL USM storage requires non-const T");
  static_assert(std::is_trivially_copyable_v<T>,
                "SYCL USM storage requires trivially copyable T");
  static_assert(Dim >= 1 && Dim <= 3,
                "SYCL USM storage supports 1-3 dimensions");

  sycl_usm_buffer_storage(const extent<Dim> &extents, const sycl::queue &queue)
      : allocation(nullptr, sycl_usm_deleter<T>{queue}) {
    const size_t total = flat_size(extents);

    if (total == 0) {
      return;
    }

    T *pointer = usm_allocate<Access, T>(queue, total);
    if (pointer == nullptr) {
      throw std::bad_alloc{};
    }

    allocation.reset(pointer);

    if constexpr (Access == usm_access::device) {
      auto fill_queue = queue;
      usm_blocking_fill(fill_queue, pointer, total, T{});
    } else {
      std::fill_n(pointer, total, T{});
    }
  }

  sycl_usm_buffer_storage(sycl_usm_buffer_storage &&)            = default;
  sycl_usm_buffer_storage &operator=(sycl_usm_buffer_storage &&) = default;

  sycl_usm_buffer_storage(const sycl_usm_buffer_storage &)            = delete;
  sycl_usm_buffer_storage &operator=(const sycl_usm_buffer_storage &) = delete;

  ~sycl_usm_buffer_storage() = default;

  allocation_type allocation;
};

template <typename Storage>
sycl::queue &usm_queue(const Storage &storage) noexcept {
  return storage.allocation.get_deleter().queue;
}

template <typename Storage>
typename Storage::pointer usm_data(const Storage &storage) noexcept {
  return storage.allocation.get();
}

template <bool Minimum, typename T>
T usm_reduce_scan(const T *elements, size_t total) {
  T result = elements[0];

  for (size_t index = 1; index < total; ++index) {
    result = reduction_combine<Minimum>(result, elements[index]);
  }

  return result;
}

template <bool Minimum, usm_access Access, typename T, size_t Dim>
T usm_reduce_host_value(
    const data_buffer<T, Dim, usm_storage<Access>> &buffer) {
  const size_t total = size(buffer);

  assert(total != 0);
  if (total == 0) {
    return T{};
  }

  const auto &storage = buffer_access::storage(buffer);
  if constexpr (Access == usm_access::device) {
    auto queue        = usm_queue(storage);
    auto storage_data = usm_data(storage);

    std::vector<T> host_values(total);
    usm_blocking_memcpy(queue, host_values.data(), storage_data, total);

    return usm_reduce_scan<Minimum>(host_values.data(), total);
  } else {
    if constexpr (Access == usm_access::shared) {
      usm_queue(storage).wait_and_throw();
    }

    return usm_reduce_scan<Minimum>(usm_data(storage), total);
  }
}

template <bool Minimum, usm_access Access, typename T, size_t Dim>
void usm_reduce_value(sycl::handler                                  &handler,
                      const data_buffer<T, Dim, usm_storage<Access>> &input,
                      data_buffer<T, 1, usm_storage<Access>>         &result) {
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

  const T *input_pointer  = usm_data(input_storage);
  T       *result_pointer = usm_data(result_storage);

  const auto range    = sycl_range_from_extents(extents(input));
  const T    identity = reduction_identity<Minimum, T>();
  const auto properties =
      sycl::property_list{sycl::property::reduction::initialize_to_identity{}};

  if constexpr (Minimum) {
    const auto reduction = sycl::reduction(
        result_pointer, identity, sycl::minimum<>{}, properties);

    handler.parallel_for(range, reduction, [=](auto index, auto &reducer) {
      reducer.combine(input_pointer[index.get_linear_id()]);
    });
  } else {
    const auto reduction = sycl::reduction(
        result_pointer, identity, sycl::maximum<>{}, properties);

    handler.parallel_for(range, reduction, [=](auto index, auto &reducer) {
      reducer.combine(input_pointer[index.get_linear_id()]);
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

/**
 * @ingroup glump_buffers
 * @brief Storage traits implementation for @ref glump::usm_storage.
 *
 * Owns a USM allocation created with `sycl::malloc_host`,
 * `sycl::malloc_shared`, or `sycl::malloc_device` according to `Access`.
 * Buffers must be created with an @ref glump::executor_sycl (or one of the
 * `make_*_usm_buffer` helpers), and the executor's queue must be in-order. The
 * storage keeps a copy of that queue, uses it for blocking host operations and
 * asynchronous USM copies, and waits on it before freeing the allocation.
 *
 * Capabilities follow `Access`:
 * - @ref glump::usm_access::host supports host views and host operations
 *   only; scoped device views and operations are rejected at compile time.
 * - @ref glump::usm_access::shared supports both host and device
 *   views/operations.
 * - @ref glump::usm_access::device supports device views and operations only;
 *   host views are rejected at compile time, while `host`-token operations
 *   perform explicit blocking copies or kernels through the owning queue.
 *
 * Creating a shared host view waits for previously submitted work on the
 * owning queue before exposing the pointer. Because USM has no accessor
 * machinery, the returned view is a raw pointer and cannot block conflicting
 * accelerator access until it is destroyed; keep it short-lived and do not
 * access the buffer from the host while device work is in flight.
 *
 * @tparam Access USM access mode of the storage policy.
 */
template <usm_access Access> struct storage_traits<usm_storage<Access>> {
  /**
   * @brief Owning USM storage type.
   * @tparam T Trivially copyable element type.
   * @tparam Dim Number of dimensions in `[1, 3]`.
   */
  template <typename T, size_t Dim>
  using storage_type = detail::sycl_usm_buffer_storage<Access, T, Dim>;

  /// Host view type; a pointer view over host-accessible USM data.
  template <typename T, size_t Dim>
  using host_view_type = data_view<T, Dim, host_pointer_access<T, Dim>>;

  /// Device view type; a pointer view over device-accessible USM data.
  template <typename T, size_t Dim>
  using device_view_type = data_view<T, Dim, host_pointer_access<T, Dim>>;

  /**
   * @brief Rejects executor-less creation.
   *
   * USM allocations are bound to the context and queue of a
   * @ref glump::executor_sycl, so the `make` overload without an executor is
   * not available.
   */
  template <typename T, size_t Dim, typename... Args>
  static storage_type<T, Dim> make(const extent<Dim> & /*unused*/,
                                   Args &&.../*unused*/) {
    static_assert(detail::always_false_v<T>,
                  "SYCL USM storage requires glump::executor_sycl; use "
                  "make_*_usm_buffer or make_buffer<T, Storage>(executor, "
                  "extents)");
    return storage_type<T, Dim>(extent<Dim>{}, sycl::queue{});
  }

  /**
   * @brief Allocates and value-initializes USM storage for a SYCL executor.
   *
   * Requires an @ref glump::executor_sycl whose queue is in-order (checked
   * with `GLUMP_DEBUG_ASSERT` in Debug builds). No extra creation arguments
   * are accepted. Elements are value-initialized to `T{}`.
   *
   * @tparam T Trivially copyable element type.
   * @tparam Dim Number of dimensions in `[1, 3]`.
   * @tparam Executor Must be @ref glump::executor_sycl.
   * @tparam Args Must be empty.
   * @param executor SYCL executor providing the allocation queue.
   * @param extents Shape of the buffer.
   * @return Storage owning the USM allocation.
   */
  template <typename T, size_t Dim, typename Executor, typename... Args>
  static storage_type<T, Dim> make_for(Executor          &executor,
                                       const extent<Dim> &extents,
                                       Args &&.../*unused*/) {
    static_assert(
        std::is_same_v<detail::remove_cvref_t<Executor>, executor_sycl>,
        "SYCL USM storage requires glump::executor_sycl");
    static_assert(sizeof...(Args) == 0,
                  "SYCL USM storage does not accept extra creation arguments");

    constexpr auto is_executor_sycl =
        std::is_same_v<detail::remove_cvref_t<Executor>, executor_sycl>;

    if constexpr (is_executor_sycl) {
      auto &queue = executor.queue_;
      // USM storage requires an in-order queue for ordered submissions.
      GLUMP_DEBUG_ASSERT(queue.is_in_order());
      return storage_type<T, Dim>(extents, queue);
    } else {
      return storage_type<T, Dim>(extents, sycl::queue{});
    }
  }

  /**
   * @brief Creates a mutable host view over host-accessible USM memory.
   *
   * For shared USM, waits for previously submitted work on the owning queue
   * before returning the view. Device-only USM is rejected at compile time.
   * The returned view is a raw pointer and does not prevent later conflicting
   * kernel submissions; keep it short-lived.
   */
  template <typename T, size_t Dim>
  static host_view_type<T, Dim>
  make_host_view(data_buffer<T, Dim, usm_storage<Access>> &buffer) {
    static_assert(Access != usm_access::device,
                  "sycl_usm_device_storage is not host-accessible; use "
                  "copy_into(host, ...) or a scoped copy");

    auto &storage = detail::buffer_access::storage(buffer);

    if constexpr (Access == usm_access::shared) {
      detail::usm_queue(storage).wait_and_throw();
    }

    return {
        detail::buffer_access::extents(buffer),
        host_pointer_access<T, Dim>{detail::usm_data(storage)},
    };
  }

  /**
   * @brief Creates a read-only host view over host-accessible USM memory.
   *
   * Same synchronization and capability rules as the mutable overload.
   */
  template <typename T, size_t Dim>
  static host_view_type<const T, Dim>
  make_host_view(const data_buffer<T, Dim, usm_storage<Access>> &buffer) {
    static_assert(Access != usm_access::device,
                  "sycl_usm_device_storage is not host-accessible; use "
                  "copy_into(host, ...) or a scoped copy");

    const auto &storage = detail::buffer_access::storage(buffer);

    if constexpr (Access == usm_access::shared) {
      detail::usm_queue(storage).wait_and_throw();
    }

    return {
        detail::buffer_access::extents(buffer),
        host_pointer_access<const T, Dim>{detail::usm_data(storage)},
    };
  }

  /**
   * @brief Creates a mutable pointer view for device-accessible USM memory.
   *
   * The execution handle is not needed to bind an accessor because USM
   * memory is addressed directly; the parameter is kept for API uniformity.
   * Host-only USM is rejected at compile time. The view is valid for the
   * lifetime of the allocation and is ordered with other submissions only by
   * the in-order queue.
   */
  template <typename T, size_t Dim>
  static device_view_type<T, Dim>
  make_view(execution_sycl & /*unused*/,
            data_buffer<T, Dim, usm_storage<Access>> &buffer) {
    static_assert(Access != usm_access::host,
                  "sycl_usm_host_storage is not device-accessible");

    auto &storage = detail::buffer_access::storage(buffer);

    return {
        detail::buffer_access::extents(buffer),
        host_pointer_access<T, Dim>{detail::usm_data(storage)},
    };
  }

  /**
   * @brief Creates a read-only pointer view for device-accessible USM memory.
   */
  template <typename T, size_t Dim>
  static device_view_type<const T, Dim>
  make_view(execution_sycl & /*unused*/,
            const data_buffer<T, Dim, usm_storage<Access>> &buffer) {
    static_assert(Access != usm_access::host,
                  "sycl_usm_host_storage is not device-accessible");

    const auto &storage = detail::buffer_access::storage(buffer);

    return {
        detail::buffer_access::extents(buffer),
        host_pointer_access<const T, Dim>{detail::usm_data(storage)},
    };
  }

  /**
   * @brief Fills a USM buffer synchronously.
   *
   * Host and shared allocations are filled directly on the host after
   * synchronizing the owning queue for shared memory. Device-only allocations
   * record a fill kernel on the owning queue and wait for its completion.
   */
  template <typename T, size_t Dim>
  static void fill_host(data_buffer<T, Dim, usm_storage<Access>> &buffer,
                        const T                                  &value) {
    const size_t total = size(buffer);
    if (total == 0) {
      return;
    }

    auto &storage = detail::buffer_access::storage(buffer);
    T    *data    = detail::usm_data(storage);

    if constexpr (Access == usm_access::device) {
      detail::usm_blocking_fill(detail::usm_queue(storage), data, total, value);
    } else {
      if constexpr (Access == usm_access::shared) {
        detail::usm_queue(storage).wait_and_throw();
      }

      std::fill_n(data, total, value);
    }
  }

  /**
   * @brief Records a fill kernel for device-accessible USM storage.
   *
   * Host-only USM is rejected at compile time. Completion is tied to the
   * enclosing command group.
   */
  template <typename T, size_t Dim>
  static void fill(execution_sycl                           &execution,
                   data_buffer<T, Dim, usm_storage<Access>> &buffer,
                   const T                                  &value) {
    static_assert(Access != usm_access::host,
                  "sycl_usm_host_storage is not device-accessible");

    if (empty(buffer)) {
      return;
    }

    const auto view = make_view(execution, buffer);
    parallel_for(execution, extents(buffer), [=](const pos<Dim> &index) {
      view.at(index) = value;
    });
  }

  /**
   * @brief Copies host memory into a USM buffer synchronously.
   *
   * Shared and host-accessible allocations copy directly after synchronizing
   * the owning queue when needed. Device-only allocations enqueue a copy on
   * the owning queue and wait for completion. A null `src` is allowed only
   * for an empty buffer.
   */
  template <typename T, size_t Dim>
  static void copy_from_host(data_buffer<T, Dim, usm_storage<Access>> &buffer,
                             const T                                  *src) {
    const size_t total = size(buffer);

    assert(src != nullptr || total == 0);
    if (total == 0) {
      return;
    }

    auto &storage = detail::buffer_access::storage(buffer);
    T    *data    = detail::usm_data(storage);

    if constexpr (Access == usm_access::device) {
      detail::usm_blocking_memcpy(detail::usm_queue(storage), data, src, total);
    } else {
      if constexpr (Access == usm_access::shared) {
        detail::usm_queue(storage).wait_and_throw();
      }

      std::copy(src, src + total, data);
    }
  }

  /**
   * @brief Records an asynchronous host-to-USM copy on the SYCL handler.
   *
   * Host-only USM is rejected at compile time. The source pointer must remain
   * valid and unmodified until the enclosing dependency completes.
   */
  template <typename T, size_t Dim>
  static void copy_from(execution_sycl                           &execution,
                        data_buffer<T, Dim, usm_storage<Access>> &buffer,
                        const T                                  *src) {
    static_assert(Access != usm_access::host,
                  "sycl_usm_host_storage is not device-accessible");

    const size_t total = size(buffer);

    assert(src != nullptr || total == 0);
    if (total == 0) {
      return;
    }

    auto &storage = detail::buffer_access::storage(buffer);

    auto       *destination = static_cast<void *>(detail::usm_data(storage));
    const auto *source      = static_cast<const void *>(src);

    execution.handler_->memcpy(destination, source, total * sizeof(T));
  }

  /**
   * @brief Copies a USM buffer into host memory synchronously.
   *
   * Shared and host-accessible allocations copy directly after synchronizing
   * the owning queue when needed. Device-only allocations enqueue a copy on
   * the owning queue and wait for completion. Accepts a const buffer.
   */
  template <typename T, size_t Dim>
  static void
  copy_into_host(const data_buffer<T, Dim, usm_storage<Access>> &buffer,
                 T                                              *dst) {
    const size_t total = size(buffer);
    assert(dst != nullptr || total == 0);
    if (total == 0) {
      return;
    }

    const auto &storage = detail::buffer_access::storage(buffer);
    const T    *data    = detail::usm_data(storage);

    if constexpr (Access == usm_access::device) {
      detail::usm_blocking_memcpy(detail::usm_queue(storage), dst, data, total);
    } else {
      if constexpr (Access == usm_access::shared) {
        detail::usm_queue(storage).wait_and_throw();
      }

      std::copy(data, data + total, dst);
    }
  }

  /**
   * @brief Records an asynchronous USM-to-host copy on the SYCL handler.
   *
   * Host-only USM is rejected at compile time. The destination pointer must
   * remain valid and must not be read until the enclosing dependency completes.
   */
  template <typename T, size_t Dim>
  static void copy_into(execution_sycl &execution,
                        const data_buffer<T, Dim, usm_storage<Access>> &buffer,
                        T                                              *dst) {
    static_assert(Access != usm_access::host,
                  "sycl_usm_host_storage is not device-accessible");

    const size_t total = size(buffer);

    assert(dst != nullptr || total == 0);
    if (total == 0) {
      return;
    }

    const auto &storage = detail::buffer_access::storage(buffer);

    auto       *destination = static_cast<void *>(dst);
    const void *source = static_cast<const void *>(detail::usm_data(storage));

    execution.handler_->memcpy(destination, source, total * sizeof(T));
  }

  /**
   * @brief Copies one USM buffer into another synchronously.
   *
   * Both buffers use the same USM access policy. Device-only storage enqueues
   * a copy on the destination queue and waits; host-accessible storage copies
   * directly after synchronizing the relevant owning queues.
   */
  template <typename T, size_t Dim>
  static void
  copy_host(data_buffer<T, Dim, usm_storage<Access>>       &destination,
            const data_buffer<T, Dim, usm_storage<Access>> &source) {
    if (&destination == &source) {
      return;
    }

    const size_t total = size(destination);

    assert(total == size(source));
    if (total == 0) {
      return;
    }

    auto &destination_storage  = detail::buffer_access::storage(destination);
    const auto &source_storage = detail::buffer_access::storage(source);

    T       *destination_data = detail::usm_data(destination_storage);
    const T *source_data      = detail::usm_data(source_storage);

    if constexpr (Access == usm_access::device) {
      detail::usm_queue(source_storage).wait_and_throw();

      detail::usm_blocking_memcpy(detail::usm_queue(destination_storage),
                                  destination_data,
                                  source_data,
                                  total);
    } else {
      if constexpr (Access == usm_access::shared) {
        detail::usm_queue(destination_storage).wait_and_throw();
        detail::usm_queue(source_storage).wait_and_throw();
      }

      std::copy(source_data, source_data + total, destination_data);
    }
  }

  /**
   * @brief Records an asynchronous copy between two USM buffers.
   *
   * Host-only USM is rejected at compile time.
   */
  template <typename T, size_t Dim>
  static void copy(execution_sycl                                 &execution,
                   data_buffer<T, Dim, usm_storage<Access>>       &destination,
                   const data_buffer<T, Dim, usm_storage<Access>> &source) {
    static_assert(Access != usm_access::host,
                  "sycl_usm_host_storage is not device-accessible");

    if (&destination == &source) {
      return;
    }

    const size_t total = size(destination);

    assert(total == size(source));
    if (total == 0) {
      return;
    }

    auto &destination_storage  = detail::buffer_access::storage(destination);
    const auto &source_storage = detail::buffer_access::storage(source);

    auto *dst = static_cast<void *>(detail::usm_data(destination_storage));
    const auto *src =
        static_cast<const void *>(detail::usm_data(source_storage));

    execution.handler_->memcpy(dst, src, total * sizeof(T));
  }

  /**
   * @brief Computes the minimum element of a USM buffer synchronously.
   *
   * Host-accessible allocations scan directly (synchronizing the owning queue
   * for shared memory); device-only allocations copy to host scratch memory
   * and scan there, blocking until the copy completes.
   */
  template <typename T, size_t Dim>
  static T
  min_value_host(const data_buffer<T, Dim, usm_storage<Access>> &buffer) {
    return detail::usm_reduce_host_value<true>(buffer);
  }

  /**
   * @brief Computes the maximum element of a USM buffer synchronously.
   *
   * Same synchronization behavior as @ref min_value_host.
   */
  template <typename T, size_t Dim>
  static T
  max_value_host(const data_buffer<T, Dim, usm_storage<Access>> &buffer) {
    return detail::usm_reduce_host_value<false>(buffer);
  }

  /**
   * @brief Records a parallel minimum reduction over a USM buffer.
   *
   * Host-only USM is rejected at compile time. Uses a USM-pointer
   * `sycl::reduction` on the execution handler and writes asynchronously into
   * the single element of `result` without waiting on the queue.
   */
  template <typename T, size_t Dim>
  static void min_value(execution_sycl &execution,
                        const data_buffer<T, Dim, usm_storage<Access>> &input,
                        data_buffer<T, 1, usm_storage<Access>> &result) {
    static_assert(Access != usm_access::host,
                  "sycl_usm_host_storage is not device-accessible");

    detail::usm_reduce_value<true>(*execution.handler_, input, result);
  }

  /**
   * @brief Records a parallel maximum reduction over a USM buffer.
   *
   * Same requirements and asynchronous behavior as @ref min_value.
   */
  template <typename T, size_t Dim>
  static void max_value(execution_sycl &execution,
                        const data_buffer<T, Dim, usm_storage<Access>> &input,
                        data_buffer<T, 1, usm_storage<Access>> &result) {
    static_assert(Access != usm_access::host,
                  "sycl_usm_host_storage is not device-accessible");

    detail::usm_reduce_value<false>(*execution.handler_, input, result);
  }
};

/**
 * @ingroup glump_buffers
 * @brief Clones a USM buffer on the same queue that owns its allocation.
 *
 * Unlike the generic @ref glump::clone overload, USM creation needs the
 * executor queue, so the copy is allocated against the source buffer's owning
 * queue and synchronously populated through the host path.
 */
template <typename T, size_t Dim, usm_access Access>
auto clone(execution_host /*unused*/,
           const data_buffer<T, Dim, usm_storage<Access>> &source)
    -> data_buffer<T, Dim, usm_storage<Access>> {
  const auto &source_storage = detail::buffer_access::storage(source);

  detail::sycl_usm_buffer_storage<Access, T, Dim> storage(
      extents(source), detail::usm_queue(source_storage));

  data_buffer<T, Dim, usm_storage<Access>> result(extents(source),
                                                  std::move(storage));

  storage_traits<usm_storage<Access>>::copy_host(result, source);

  return result;
}

/**
 * @ingroup glump_buffers
 * @brief Creates a host-only USM buffer for a SYCL executor.
 *
 * Equivalent to `make_buffer<T, sycl_usm_host_storage>(executor, extents)`.
 * The executor's queue must be in-order. Elements are value-initialized.
 */
template <typename T,
          typename Extents,
          std::enable_if_t<detail::is_extent_like_arg_v<Extents>, int> = 0>
data_buffer_extent_t<T, sycl_usm_host_storage, Extents>
make_host_usm_buffer(executor_sycl &executor, const Extents &extents) {
  return make_buffer<T, sycl_usm_host_storage>(executor, extents);
}

/**
 * @ingroup glump_buffers
 * @brief Creates a shared USM buffer for a SYCL executor.
 *
 * Equivalent to `make_buffer<T, sycl_usm_shared_storage>(executor, extents)`.
 * The executor's queue must be in-order. Elements are value-initialized.
 */
template <typename T,
          typename Extents,
          std::enable_if_t<detail::is_extent_like_arg_v<Extents>, int> = 0>
data_buffer_extent_t<T, sycl_usm_shared_storage, Extents>
make_shared_usm_buffer(executor_sycl &executor, const Extents &extents) {
  return make_buffer<T, sycl_usm_shared_storage>(executor, extents);
}

/**
 * @ingroup glump_buffers
 * @brief Creates a device-only USM buffer for a SYCL executor.
 *
 * Equivalent to `make_buffer<T, sycl_usm_device_storage>(executor, extents)`.
 * The executor's queue must be in-order. Elements are value-initialized.
 */
template <typename T,
          typename Extents,
          std::enable_if_t<detail::is_extent_like_arg_v<Extents>, int> = 0>
data_buffer_extent_t<T, sycl_usm_device_storage, Extents>
make_device_usm_buffer(executor_sycl &executor, const Extents &extents) {
  return make_buffer<T, sycl_usm_device_storage>(executor, extents);
}

} // namespace glump

#endif
