// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "glump/core.hpp"
#include "glump/data/view.hpp"
#include "glump/detail/indexing.hpp"
#include "glump/execution/execution.hpp"

#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace glump {

template <typename T, size_t Dim, typename Storage> class data_buffer;

namespace detail {

struct buffer_access {
  template <typename Buffer>
  static const auto &extents(const Buffer &buffer) noexcept {
    return buffer.extents_;
  }

  template <typename Buffer> static auto &storage(Buffer &buffer) noexcept {
    return buffer.storage_;
  }

  template <typename Buffer>
  static const auto &storage(const Buffer &buffer) noexcept {
    return buffer.storage_;
  }
};

template <typename T>
using remove_cvref_t = std::remove_cv_t<std::remove_reference_t<T>>;

template <typename Execution>
inline constexpr bool is_host_execution_v =
    std::is_same_v<remove_cvref_t<Execution>, execution_host>;

template <typename Execution>
inline constexpr bool is_scoped_execution_v = !is_host_execution_v<Execution>;

template <typename Extents>
inline constexpr bool is_extent_like_arg_v = decay_is_extent_like_v<Extents>;

template <typename Executor, typename T, size_t Dim>
using storage_for_t = typename executor_traits<
    remove_cvref_t<Executor>>::template storage_type<T, Dim>;

template <typename Executor, typename T, typename Extents>
using storage_for_extent_t =
    storage_for_t<Executor, T, detail::decay_extent_dim_v<Extents>>;

template <typename Range>
using range_const_data_t = decltype(std::declval<const Range &>().data());

template <typename Range>
using range_mutable_data_t = decltype(std::declval<Range &>().data());

template <typename Range>
using range_size_t = decltype(std::declval<const Range &>().size());

template <typename Range, typename T, typename = void>
struct is_copy_source_range : std::false_type {};

template <typename Range, typename T>
struct is_copy_source_range<
    Range,
    T,
    std::void_t<range_const_data_t<Range>, range_size_t<Range>>>
    : std::bool_constant<
          std::is_convertible_v<range_const_data_t<Range>, const T *> &&
          std::is_convertible_v<range_size_t<Range>, size_t>> {};

template <typename Range, typename T, typename = void>
struct is_copy_destination_range : std::false_type {};

template <typename Range, typename T>
struct is_copy_destination_range<
    Range,
    T,
    std::void_t<range_mutable_data_t<Range>, range_size_t<Range>>>
    : std::bool_constant<std::is_same_v<range_mutable_data_t<Range>, T *> &&
                         std::is_convertible_v<range_size_t<Range>, size_t>> {};

template <typename Range, typename T>
inline constexpr bool is_copy_source_range_v =
    is_copy_source_range<Range, T>::value;

template <typename Range, typename T>
inline constexpr bool is_copy_destination_range_v =
    is_copy_destination_range<Range, T>::value;

template <typename T, size_t Dim, typename Storage, typename... Args>
data_buffer<T, Dim, Storage> make_buffer_impl(const extent<Dim> &extents,
                                              Args &&...args) {
  using storage_traits_type = storage_traits<Storage>;
  auto storage              = storage_traits_type::template make<T, Dim>(
      extents, std::forward<Args>(args)...);
  return data_buffer<T, Dim, Storage>{extents, std::move(storage)};
}

template <typename T,
          size_t Dim,
          typename Storage,
          typename Executor,
          typename... Args>
data_buffer<T, Dim, Storage> make_buffer_with_executor_impl(
    Executor &executor, const extent<Dim> &extents, Args &&...args) {
  using storage_traits_type = storage_traits<Storage>;
  auto storage              = storage_traits_type::template make_for<T, Dim>(
      executor, extents, std::forward<Args>(args)...);
  return data_buffer<T, Dim, Storage>{extents, std::move(storage)};
}

} // namespace detail

/** @addtogroup glump_buffers
 *  @{
 */

/**
 * @brief Owning, move-only, typed N-dimensional buffer.
 *
 * A buffer combines an @ref glump::extent with a storage object supplied by
 * `storage_traits<Storage>`. The default @ref glump::host_storage owns a
 * `std::vector<T>`; @ref glump::sycl_storage owns a `sycl::buffer<T, Dim>`.
 * Buffers are created with the @ref glump::make_buffer factories; direct
 * construction is available for storage implementations.
 *
 * Buffers are move-only. Moving from a buffer transfers its storage and resets
 * the source extents to all zeros, so the moved-from buffer reports
 * `size() == 0` and `empty() == true`. The `make_buffer` factories without
 * storage constructor arguments value-initialize the elements through the
 * storage policy (zero-initializing arithmetic types).
 *
 * @tparam T Element type. Must not be const-qualified; SYCL storage
 * additionally requires `T` to be trivially copyable.
 * @tparam Dim Number of dimensions, at least one. SYCL storage supports 1-3.
 * @tparam Storage Storage policy tag. Defaults to @ref glump::host_storage.
 *
 * @note The class exposes metadata; use @ref glump::size, @ref glump::empty,
 *       and @ref glump::extents to query it, and @ref glump::host_view,
 *       @ref glump::view, or the data operations to access elements.
 * @see glump::make_buffer, glump::host_buffer, glump::host_storage,
 *      glump::sycl_storage
 */
template <typename T, size_t Dim, typename Storage = host_storage>
class data_buffer {
  static_assert(!std::is_const_v<T>, "data_buffer stores non-const T");
  static_assert(Dim > 0, "data_buffer requires at least one dimension");

public:
  /// Element type stored by the buffer.
  using value_type = T;
  /// Storage policy tag passed as `Storage`.
  using storage_policy = Storage;
  /// Concrete storage object owned by the buffer.
  using storage_type =
      typename storage_traits<Storage>::template storage_type<T, Dim>;
  /// Extent type matching the buffer rank.
  using extent_type = extent<Dim>;
  /// Number of dimensions, equal to `Dim`.
  static constexpr size_t dimension = Dim;

  /**
   * @brief Constructs a buffer with storage allocated by the policy.
   *
   * Delegates to `storage_traits<Storage>::make<T, Dim>(extents)` and
   * value-initializes the elements. Prefer @ref glump::make_buffer.
   *
   * @param extents Size of each dimension.
   */
  explicit data_buffer(const extent<Dim> &extents)
      : extents_(extents),
        storage_(storage_traits<Storage>::template make<T, Dim>(extents)) {
  }

  /**
   * @brief Constructs a buffer from an existing storage object.
   *
   * @param extents Size of each dimension; must match the contents of
   *                `storage`.
   * @param storage Storage object to adopt by move.
   */
  data_buffer(const extent<Dim> &extents, storage_type storage)
      : extents_(extents), storage_(std::move(storage)) {
  }

  /**
   * @brief Moves a buffer, leaving the source empty.
   *
   * @param other Buffer whose storage is transferred.
   */
  data_buffer(data_buffer &&other) noexcept(
      std::is_nothrow_move_constructible_v<storage_type>)
      : extents_(other.extents_), storage_(std::move(other.storage_)) {
    other.extents_ = {};
  }

  /**
   * @brief Move-assigns a buffer, leaving the source empty.
   *
   * @param other Buffer whose storage is transferred.
   * @return `*this`.
   */
  data_buffer &operator=(data_buffer &&other) noexcept(
      std::is_nothrow_move_assignable_v<storage_type>) {
    if (this != &other) {
      extents_       = other.extents_;
      storage_       = std::move(other.storage_);
      other.extents_ = {};
    }
    return *this;
  }

  data_buffer(const data_buffer &)            = delete;
  data_buffer &operator=(const data_buffer &) = delete;

  ~data_buffer() = default;

private:
  friend struct detail::buffer_access;

  extent<Dim>  extents_;
  storage_type storage_;
};

/**
 * @brief Convenience alias for a buffer using host storage.
 *
 * Equivalent to `data_buffer<T, Dim, host_storage>`.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 */
template <typename T, size_t Dim>
using host_buffer = data_buffer<T, Dim, host_storage>;

/**
 * @brief Convenience alias for a buffer using host storage and an
 * extent-like argument.
 *
 * @tparam T Element type.
 * @tparam Extents Extent-like argument type.
 */
template <typename T, typename Extents>
using host_buffer_extent_t =
    host_buffer<T, detail::decay_extent_dim_v<Extents>>;

/**
 * @brief Convenience alias for a buffer using a storage policy and an
 * extent-like argument.
 *
 * @tparam T Element type.
 * @tparam Storage Storage policy tag.
 * @tparam Extents Extent-like argument type.
 */
template <typename T, typename Storage, typename Extents>
using data_buffer_extent_t =
    data_buffer<T, detail::decay_extent_dim_v<Extents>, Storage>;

/**
 * @brief Convenience alias for a buffer using the storage policy
 * of the provided executor and an extent-like argument.
 *
 * @tparam T Element type.
 * @tparam Executor Executor type selecting the storage policy.
 * @tparam Extents Extent-like argument type.
 */
template <typename T, typename Executor, typename Extents>
using data_buffer_storage_for_t =
    data_buffer<T,
                detail::decay_extent_dim_v<Extents>,
                detail::storage_for_extent_t<Executor, T, Extents>>;

/**
 * @brief Returns the total number of scalar elements in a buffer.
 *
 * Computes the product of all dimensions in @ref glump::extents. The result is
 * zero if any dimension is zero or if the buffer has been moved from.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Buffer to inspect.
 * @return Product of all extents; zero for an empty buffer.
 */
template <typename T, size_t Dim, typename Storage>
[[nodiscard]] size_t size(const data_buffer<T, Dim, Storage> &buffer) noexcept {
  return detail::flat_size(detail::buffer_access::extents(buffer));
}

/**
 * @brief Tests whether a buffer contains no elements.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Buffer to inspect.
 * @return `true` when the element count reported by @ref glump::size is zero,
 *         including moved-from buffers and buffers with a zero-sized
 *         dimension.
 */
template <typename T, size_t Dim, typename Storage>
[[nodiscard]] bool empty(const data_buffer<T, Dim, Storage> &buffer) noexcept {
  return size(buffer) == 0;
}

/**
 * @brief Returns a reference to the extent shape of a buffer.
 *
 * The reference points into the buffer and remains valid only while the buffer
 * is alive and not move-assigned. A moved-from buffer has all-zero extents.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Buffer to inspect.
 * @return Const reference to the buffer's `extent<Dim>`.
 */
template <typename T, size_t Dim, typename Storage>
[[nodiscard]] const extent<Dim> &
extents(const data_buffer<T, Dim, Storage> &buffer) noexcept {
  return detail::buffer_access::extents(buffer);
}

/**
 * @ingroup glump_buffers
 * @brief Creates a host-storage buffer from an extent-like argument.
 *
 * The extent may be a @ref glump::extent or a `std::array` of integral,
 * non-boolean values. The returned host buffer value-initializes all elements
 * to `T{}`.
 *
 * @tparam T Element type; must not be const-qualified.
 * @tparam Extents Extent-like argument type.
 * @param extents Dimension lengths.
 * @return Host-storage buffer with the given shape.
 * @see glump::make_buffer, glump::data_buffer, glump::host_storage
 */
template <typename T,
          typename Extents,
          std::enable_if_t<detail::is_extent_like_arg_v<Extents>, int> = 0>
host_buffer_extent_t<T, Extents> make_buffer(const Extents &extents) {
  constexpr size_t Dim = detail::decay_extent_dim_v<Extents>;

  return detail::make_buffer_impl<T, Dim, host_storage>(
      detail::to_extent(extents));
}

/**
 * @ingroup glump_buffers
 * @brief Creates a buffer whose storage is selected by an executor.
 *
 * The storage type is `executor_traits<Executor>::storage_type<T, Dim>`, and
 * creation forwards to `storage_traits<Storage>::make_for<T, Dim>(executor,
 * extents)`. For @ref glump::executor_cpu this produces host storage; for
 * @ref glump::executor_sycl this produces @ref glump::sycl_storage.
 *
 * The executor is forwarded to the storage policy so backends such as USM can
 * use its queue or device during allocation. Built-in policies currently only
 * need the extents. The resulting buffer is value-initialized.
 *
 * @tparam T Element type; must not be const-qualified.
 * @tparam Executor Executor type selecting the storage policy.
 * @tparam Extents Extent-like argument type.
 * @param executor Executor used to select (and potentially configure) storage.
 * @param extents Dimension lengths.
 * @return Buffer using the executor's storage policy.
 * @see glump::executor_traits, glump::storage_traits, glump::make_buffer
 */
template <typename T,
          typename Executor,
          typename Extents,
          std::enable_if_t<detail::is_extent_like_arg_v<Extents>, int> = 0>
data_buffer_storage_for_t<T, Executor, Extents>
make_buffer(Executor &executor, const Extents &extents) {
  constexpr size_t Dim = detail::decay_extent_dim_v<Extents>;
  using storage_type   = detail::storage_for_t<Executor, T, Dim>;

  return detail::make_buffer_with_executor_impl<T, Dim, storage_type>(
      executor, detail::to_extent(extents));
}

/**
 * @ingroup glump_buffers
 * @brief Creates a buffer with an explicit storage policy and policy arguments.
 *
 * Forwards `args` to `storage_traits<Storage>::make<T, Dim>(extents, args...)`.
 * With @ref glump::host_storage, arguments are forwarded to the
 * `std::vector<T>` constructor and must produce exactly @ref glump::size
 * elements (checked with an assertion). With no extra arguments the elements
 * are value-initialized. With @ref glump::sycl_storage, no extra arguments are
 * accepted. With @ref glump::sycl_storage, no extra arguments are accepted and
 * the buffer is value-initialized.
 *
 * @tparam T Element type; must not be const-qualified.
 * @tparam Storage Storage policy tag.
 * @tparam Extents Extent-like argument type.
 * @tparam Args Storage-policy-specific constructor arguments.
 * @param extents Dimension lengths.
 * @param args Arguments forwarded to the storage policy.
 * @return Buffer with the requested storage policy.
 * @see glump::storage_traits, glump::make_buffer
 */
template <typename T,
          typename Storage,
          typename Extents,
          std::enable_if_t<detail::is_extent_like_arg_v<Extents>, int> = 0,
          typename... Args>
data_buffer_extent_t<T, Storage, Extents> make_buffer(const Extents &extents,
                                                      Args &&...args) {
  constexpr size_t Dim = detail::decay_extent_dim_v<Extents>;

  return detail::make_buffer_impl<T, Dim, Storage>(detail::to_extent(extents),
                                                   std::forward<Args>(args)...);
}

/**
 * @ingroup glump_buffers
 * @brief Creates a buffer with explicit storage and an executor.
 *
 * Forwards to
 * `storage_traits<Storage>::make_for<T, Dim>(executor, extents, args...)`.
 * This overload is useful when the storage policy is explicit but the executor
 * may still configure allocation, such as a future USM policy.
 *
 * @tparam T Element type; must not be const-qualified.
 * @tparam Storage Storage policy tag.
 * @tparam Executor Executor type.
 * @tparam Extents Extent-like argument type.
 * @tparam Args Storage-policy-specific constructor arguments.
 * @param executor Executor made available to the storage policy.
 * @param extents Dimension lengths.
 * @param args Arguments forwarded to the storage policy.
 * @return Buffer with the requested storage policy.
 * @see glump::storage_traits, glump::make_buffer
 */
template <typename T,
          typename Storage,
          typename Executor,
          typename Extents,
          std::enable_if_t<detail::is_extent_like_arg_v<Extents>, int> = 0,
          typename... Args>
data_buffer_extent_t<T, Storage, Extents>
make_buffer(Executor &executor, const Extents &extents, Args &&...args) {
  constexpr size_t Dim = detail::decay_extent_dim_v<Extents>;

  return detail::make_buffer_with_executor_impl<T, Dim, Storage>(
      executor, detail::to_extent(extents), std::forward<Args>(args)...);
}

/** @} */

// Data access

/** @addtogroup glump_views
 *  @{
 */

/**
 * @ingroup glump_views
 * @brief Creates a view usable inside an active execution scope.
 *
 * Delegates to `storage_traits<Storage>::make_view(execution, buffer)`.
 * With @ref glump::execution_cpu the result is a host pointer view; with
 * @ref glump::execution_sycl it owns a device accessor bound to the command
 * group's `sycl::handler`.
 *
 * The view is only valid for the lifetime of the execution scope and, for
 * SYCL, its command group; do not store it beyond the callback passed to
 * @ref glump::execute. Pass the view by value into kernels.
 *
 * @tparam Execution Execution handle type (for example
 *                   @ref glump::execution_cpu or @ref glump::execution_sycl).
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param execution Active execution handle.
 * @param buffer Buffer to view; must remain alive while the view is used.
 * @return Mutable view with the storage policy's accessor.
 * @see glump::host_view, glump::data_view, glump::execute
 */
template <typename Execution, typename T, size_t Dim, typename Storage>
typename storage_traits<Storage>::template device_view_type<T, Dim>
view(Execution &execution, data_buffer<T, Dim, Storage> &buffer) {
  return storage_traits<Storage>::make_view(execution, buffer);
}

/**
 * @ingroup glump_views
 * @brief Creates a read-only view usable inside an active execution scope.
 *
 * The const overload produces a view over `const T` (read-only accessor for
 * SYCL). Scope and lifetime rules match the mutable overload.
 *
 * @tparam Execution Execution handle type.
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param execution Active execution handle.
 * @param buffer Const buffer to view.
 * @return Read-only view.
 * @see glump::view, glump::host_view
 */
template <typename Execution, typename T, size_t Dim, typename Storage>
typename storage_traits<Storage>::template device_view_type<const T, Dim>
view(Execution &execution, const data_buffer<T, Dim, Storage> &buffer) {
  return storage_traits<Storage>::make_view(execution, buffer);
}

/**
 * @ingroup glump_views
 * @brief Creates a synchronous host view of a buffer.
 *
 * Delegates to `storage_traits<Storage>::make_host_view(buffer)`. For host
 * storage the view holds a raw pointer into the buffer. For
 * @ref glump::sycl_storage the view owns a `sycl::host_accessor`, which
 * synchronizes with queued work and blocks conflicting accelerator accesses
 * until the view is destroyed; keep such views short-lived and do not hold
 * them across kernel submissions.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Mutable buffer to view.
 * @return Host-accessible mutable view.
 * @see glump::host, glump::view, glump::data_view
 */
template <typename T, size_t Dim, typename Storage>
typename storage_traits<Storage>::template host_view_type<T, Dim>
host_view(execution_host /*unused*/, data_buffer<T, Dim, Storage> &buffer) {
  return storage_traits<Storage>::make_host_view(buffer);
}

/**
 * @ingroup glump_views
 * @brief Creates a read-only synchronous host view of a const buffer.
 *
 * The returned view exposes `const T` references. For SYCL storage it owns a
 * read-only `sycl::host_accessor` with the same synchronization and lifetime
 * rules as the mutable overload.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Const buffer to view.
 * @return Host-accessible read-only view.
 * @see glump::host_view, glump::view
 */
template <typename T, size_t Dim, typename Storage>
typename storage_traits<Storage>::template host_view_type<const T, Dim>
host_view(execution_host /*unused*/,
          const data_buffer<T, Dim, Storage> &buffer) {
  return storage_traits<Storage>::make_host_view(buffer);
}

/** @} */

// Operations

/** @addtogroup glump_buffers
 *  @{
 */

/**
 * @ingroup glump_buffers
 * @brief Fills a buffer with a value synchronously on the host.
 *
 * Sets every element to `value`. With @ref glump::host_storage this is a
 * direct `std::fill`; with @ref glump::sycl_storage it writes through a
 * blocking host accessor, so it synchronizes with previous work. For an
 * already empty buffer this is a no-op.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Buffer to fill.
 * @param value Value assigned to every element.
 * @see glump::fill, glump::clear
 */
template <typename T, size_t Dim, typename Storage>
void fill(execution_host /*unused*/,
          data_buffer<T, Dim, Storage> &buffer,
          const T                      &value) {
  storage_traits<Storage>::fill_host(buffer, value);
}

/**
 * @ingroup glump_buffers
 * @brief Fills a buffer from inside an execution scope.
 *
 * For @ref glump::execution_cpu, writes every element directly on the calling
 * thread. For @ref glump::execution_sycl, records a kernel on the execution
 * handle that writes `value` to all elements; the operation completes when the
 * enclosing scope's dependency is waited on. Empty buffers are ignored.
 *
 * The token-first overload excludes @ref glump::execution_host; pass
 * @ref glump::host to select the synchronous host overload instead.
 *
 * @tparam Execution Execution handle type, excluding @ref
 * glump::execution_host.
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param execution Active execution handle.
 * @param buffer Buffer to fill.
 * @param value Value assigned to every element.
 * @see glump::fill, glump::execute, glump::wait
 */
template <typename Execution,
          typename T,
          size_t Dim,
          typename Storage,
          std::enable_if_t<detail::is_scoped_execution_v<Execution>, int> = 0>
void fill(Execution                    &execution,
          data_buffer<T, Dim, Storage> &buffer,
          const T                      &value) {
  storage_traits<Storage>::fill(execution, buffer, value);
}

/**
 * @ingroup glump_buffers
 * @brief Clears a buffer synchronously on the host.
 *
 * Equivalent to `fill(host, buffer, T{})`, assigning each element its
 * value-initialized value. For SYCL storage this synchronizes through a host
 * accessor.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param token Host access token; pass @ref glump::host.
 * @param buffer Buffer to clear.
 * @see glump::fill
 */
template <typename T, size_t Dim, typename Storage>
void clear(execution_host token, data_buffer<T, Dim, Storage> &buffer) {
  fill(token, buffer, T{});
}

/**
 * @ingroup glump_buffers
 * @brief Clears a buffer from inside an execution scope.
 *
 * Equivalent to `fill(execution, buffer, T{})`. For SYCL, submission is
 * asynchronous relative to the host; wait on the enclosing dependency before
 * reading the result from the host.
 *
 * @tparam Execution Execution handle type, excluding @ref
 * glump::execution_host.
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param execution Active execution handle.
 * @param buffer Buffer to clear.
 * @see glump::fill, glump::wait
 */
template <typename Execution,
          typename T,
          size_t Dim,
          typename Storage,
          std::enable_if_t<detail::is_scoped_execution_v<Execution>, int> = 0>
void clear(Execution &execution, data_buffer<T, Dim, Storage> &buffer) {
  fill(execution, buffer, T{});
}

/**
 * @ingroup glump_buffers
 * @brief Copies host memory into a buffer synchronously.
 *
 * Copies the number of elements returned by @ref glump::size from the
 * contiguous range starting at `src`. `src` must be non-null and readable for
 * that many elements unless the buffer is empty, in which case it is not
 * accessed and may be null (Debug builds assert this). For SYCL storage the
 * copy is performed through a blocking host accessor and synchronizes with
 * prior work.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Destination buffer.
 * @param src Pointer to at least `size(buffer)` contiguous values.
 * @see glump::copy_from, glump::copy_into
 */
template <typename T, size_t Dim, typename Storage>
void copy_from(execution_host /*unused*/,
               data_buffer<T, Dim, Storage> &buffer,
               const T                      *src) {
  storage_traits<Storage>::copy_from_host(buffer, src);
}

/**
 * @ingroup glump_buffers
 * @brief Copies a contiguous host range into a buffer synchronously.
 *
 * Convenience overload for contiguous ranges exposing `data()` and `size()`,
 * such as `std::vector<T>` and `std::array<T, N>`. The range must contain
 * exactly @ref glump::size elements (checked with `GLUMP_DEBUG_ASSERT` in
 * Debug builds); the elements are then copied from `range.data()` as in the
 * raw-pointer overload.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @tparam Range Contiguous range type whose element type is `T`.
 * @param buffer Destination buffer.
 * @param range Source range with `size(buffer)` contiguous elements.
 * @see glump::copy_from, glump::copy_into
 */
template <typename T,
          size_t Dim,
          typename Storage,
          typename Range,
          std::enable_if_t<detail::is_copy_source_range_v<Range, T>, int> = 0>
void copy_from(execution_host /*unused*/,
               data_buffer<T, Dim, Storage> &buffer,
               const Range                  &range) {
  GLUMP_DEBUG_ASSERT(range.size() == size(buffer));
  copy_from(execution_host{}, buffer, range.data());
}

/**
 * @ingroup glump_buffers
 * @brief Copies host memory into a buffer from inside an execution scope.
 *
 * For @ref glump::execution_cpu, copies immediately on the calling thread.
 * For @ref glump::execution_sycl, records an asynchronous copy from `src` into
 * the device buffer. The source range must remain valid and unmodified until
 * the enclosing dependency completes. A null `src` is permitted only for an
 * empty buffer.
 *
 * @tparam Execution Execution handle type, excluding @ref
 * glump::execution_host.
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param execution Active execution handle.
 * @param buffer Destination buffer.
 * @param src Host pointer to at least `size(buffer)` contiguous values.
 * @see glump::copy_from, glump::wait
 */
template <typename Execution,
          typename T,
          size_t Dim,
          typename Storage,
          std::enable_if_t<detail::is_scoped_execution_v<Execution>, int> = 0>
void copy_from(Execution                    &execution,
               data_buffer<T, Dim, Storage> &buffer,
               const T                      *src) {
  storage_traits<Storage>::copy_from(execution, buffer, src);
}

/**
 * @ingroup glump_buffers
 * @brief Copies a contiguous host range into a buffer inside a scope.
 *
 * Convenience overload for contiguous ranges exposing `data()` and `size()`,
 * such as `std::vector<T>` and `std::array<T, N>`. The range must contain
 * exactly @ref glump::size elements (checked with `GLUMP_DEBUG_ASSERT` in
 * Debug builds). The range must be an lvalue; temporaries are rejected because
 * asynchronous backends retain a pointer to its storage, which must remain
 * valid and unmodified until the enclosing dependency completes.
 *
 * @tparam Execution Execution handle type, excluding @ref
 * glump::execution_host.
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @tparam Range Contiguous range type whose element type is `T`.
 * @param execution Active execution handle.
 * @param buffer Destination buffer.
 * @param range Source range with `size(buffer)` contiguous elements.
 * @see glump::copy_from, glump::wait
 */
template <typename Execution,
          typename T,
          size_t Dim,
          typename Storage,
          typename Range,
          std::enable_if_t<detail::is_scoped_execution_v<Execution> &&
                               detail::is_copy_source_range_v<Range, T>,
                           int> = 0>
void copy_from(Execution                    &execution,
               data_buffer<T, Dim, Storage> &buffer,
               Range                        &range) {
  GLUMP_DEBUG_ASSERT(range.size() == size(buffer));
  copy_from(execution, buffer, range.data());
}

/**
 * @ingroup glump_buffers
 * @brief Copies a buffer into host memory synchronously.
 *
 * Copies the number of elements returned by @ref glump::size to the
 * contiguous range starting at `dst`. `dst` must be writable for that many
 * elements unless the buffer is empty, in which case it is not accessed and
 * may be null (Debug builds assert this). Accepts a const buffer. For SYCL
 * storage the copy reads through a blocking host accessor.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Source buffer.
 * @param dst Pointer to at least `size(buffer)` writable elements.
 * @see glump::copy_into, glump::copy_from
 */
template <typename T, size_t Dim, typename Storage>
void copy_into(execution_host /*unused*/,
               const data_buffer<T, Dim, Storage> &buffer,
               T                                  *dst) {
  storage_traits<Storage>::copy_into_host(buffer, dst);
}

/**
 * @ingroup glump_buffers
 * @brief Copies a buffer into a contiguous host range synchronously.
 *
 * Convenience overload for contiguous mutable ranges exposing `data()` and
 * `size()`, such as `std::vector<T>` and `std::array<T, N>`. The range must
 * contain exactly @ref glump::size elements (checked with
 * `GLUMP_DEBUG_ASSERT` in Debug builds); the elements are then copied to
 * `range.data()` as in the raw-pointer overload.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @tparam Range Contiguous mutable range type whose element type is `T`.
 * @param buffer Source buffer.
 * @param range Destination range with `size(buffer)` writable elements.
 * @see glump::copy_into, glump::copy_from
 */
template <
    typename T,
    size_t Dim,
    typename Storage,
    typename Range,
    std::enable_if_t<detail::is_copy_destination_range_v<Range, T>, int> = 0>
void copy_into(execution_host /*unused*/,
               const data_buffer<T, Dim, Storage> &buffer,
               Range                              &range) {
  GLUMP_DEBUG_ASSERT(range.size() == size(buffer));
  copy_into(execution_host{}, buffer, range.data());
}

/**
 * @ingroup glump_buffers
 * @brief Copies a buffer into host memory from inside an execution scope.
 *
 * For @ref glump::execution_cpu, copies immediately. For
 * @ref glump::execution_sycl, records an asynchronous copy from the device
 * buffer to `dst`. The destination range must remain valid and must not be
 * read until the enclosing dependency completes. A null `dst` is permitted
 * only for an empty buffer. The buffer is taken by const reference and is
 * accessed read-only.
 *
 * @tparam Execution Execution handle type, excluding @ref
 * glump::execution_host.
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param execution Active execution handle.
 * @param buffer Source buffer.
 * @param dst Host pointer to at least `size(buffer)` writable elements.
 * @see glump::copy_into, glump::wait
 */
template <typename Execution,
          typename T,
          size_t Dim,
          typename Storage,
          std::enable_if_t<detail::is_scoped_execution_v<Execution>, int> = 0>
void copy_into(Execution                          &execution,
               const data_buffer<T, Dim, Storage> &buffer,
               T                                  *dst) {
  storage_traits<Storage>::copy_into(execution, buffer, dst);
}

/**
 * @ingroup glump_buffers
 * @brief Copies a buffer into a contiguous host range inside a scope.
 *
 * Convenience overload for contiguous mutable ranges exposing `data()` and
 * `size()`, such as `std::vector<T>` and `std::array<T, N>`. The range must
 * contain exactly @ref glump::size elements (checked with
 * `GLUMP_DEBUG_ASSERT` in Debug builds). For asynchronous backends the range
 * storage must remain valid and must not be read until the enclosing
 * dependency completes.
 *
 * @tparam Execution Execution handle type, excluding @ref
 * glump::execution_host.
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @tparam Range Contiguous mutable range type whose element type is `T`.
 * @param execution Active execution handle.
 * @param buffer Source buffer.
 * @param range Destination range with `size(buffer)` writable elements.
 * @see glump::copy_into, glump::wait
 */
template <typename Execution,
          typename T,
          size_t Dim,
          typename Storage,
          typename Range,
          std::enable_if_t<detail::is_scoped_execution_v<Execution> &&
                               detail::is_copy_destination_range_v<Range, T>,
                           int> = 0>
void copy_into(Execution                          &execution,
               const data_buffer<T, Dim, Storage> &buffer,
               Range                              &range) {
  GLUMP_DEBUG_ASSERT(range.size() == size(buffer));
  copy_into(execution, buffer, range.data());
}

/**
 * @ingroup glump_buffers
 * @brief Copies one buffer into another synchronously on the host.
 *
 * Copies all elements of `source` into `destination`. Both buffers must have
 * the same element type, rank, storage policy, and extents (extent equality is
 * checked with `GLUMP_DEBUG_ASSERT` in Debug builds). Copying a buffer onto
 * itself is a no-op. With @ref glump::sycl_storage both buffers are locked
 * through host accessors for the duration of the copy, so this operation
 * synchronizes with queued work; that blocking behavior is explicit in the
 * @ref glump::host token.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param destination Buffer receiving the elements.
 * @param source Source buffer.
 * @see glump::clone, glump::copy_from, glump::copy_into
 */
template <typename T, size_t Dim, typename Storage>
void copy(execution_host /*unused*/,
          data_buffer<T, Dim, Storage>       &destination,
          const data_buffer<T, Dim, Storage> &source) {
  GLUMP_DEBUG_ASSERT(extents(destination) == extents(source));
  storage_traits<Storage>::copy_host(destination, source);
}

/**
 * @ingroup glump_buffers
 * @brief Copies one buffer into another inside an execution scope.
 *
 * For @ref glump::execution_cpu the copy runs immediately on the calling
 * thread. For @ref glump::execution_sycl it records an asynchronous device
 * copy; the enclosing dependency completes when the destination has been
 * written. Both buffers must have the same element type, rank, storage policy,
 * and extents (extent equality is checked with `GLUMP_DEBUG_ASSERT` in Debug
 * builds). Copying a buffer onto itself is a no-op.
 *
 * @tparam Execution Execution handle type, excluding @ref
 * glump::execution_host.
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param execution Active execution handle.
 * @param destination Buffer receiving the elements.
 * @param source Source buffer.
 * @see glump::copy, glump::clone, glump::wait
 */
template <typename Execution,
          typename T,
          size_t Dim,
          typename Storage,
          std::enable_if_t<detail::is_scoped_execution_v<Execution>, int> = 0>
void copy(Execution                          &execution,
          data_buffer<T, Dim, Storage>       &destination,
          const data_buffer<T, Dim, Storage> &source) {
  GLUMP_DEBUG_ASSERT(extents(destination) == extents(source));
  storage_traits<Storage>::copy(execution, destination, source);
}

/**
 * @ingroup glump_buffers
 * @brief Creates an independent copy of a buffer synchronously on the host.
 *
 * The returned buffer has the same element type, rank, storage policy, and
 * extents as `source`, and contains a copy of its elements. This is the
 * explicit copy equivalent for the move-only @ref glump::data_buffer. For
 * @ref glump::sycl_storage allocation and copying synchronize through host
 * accessors; that blocking behavior is explicit in the @ref glump::host token.
 * To clone asynchronously, allocate a destination with @ref glump::make_buffer
 * and use scoped @ref glump::copy inside an execution scope.
 *
 * @tparam T Element type.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param source Buffer to copy.
 * @return New buffer with the same shape, storage policy, and contents.
 * @see glump::copy, glump::make_buffer
 */
template <typename T, size_t Dim, typename Storage>
auto clone(execution_host /*unused*/,
           const data_buffer<T, Dim, Storage> &source)
    -> data_buffer<T, Dim, Storage> {
  auto result = detail::make_buffer_impl<T, Dim, Storage>(extents(source));
  storage_traits<Storage>::copy_host(result, source);
  return result;
}

/**
 * @ingroup glump_buffers
 * @brief Computes the minimum element synchronously on the host.
 *
 * Scans every element of `buffer` and returns the smallest value according to
 * `operator<`. The buffer must not be empty (checked with
 * `GLUMP_DEBUG_ASSERT` in Debug builds). For @ref glump::sycl_storage the scan
 * runs through a blocking host accessor, so it synchronizes with queued work;
 * that blocking behavior is explicit in the @ref glump::host token. To reduce
 * on the device without blocking, use the scoped @ref glump::min_value overload
 * and wait on the returned dependency explicitly.
 *
 * @tparam T Element type supporting `operator<`.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Non-empty buffer to reduce.
 * @return Minimum element value.
 * @see glump::min_value, glump::host_view
 */
template <typename T, size_t Dim, typename Storage>
[[nodiscard]] T min_value(execution_host /*unused*/,
                          const data_buffer<T, Dim, Storage> &buffer) {
  return storage_traits<Storage>::min_value_host(buffer);
}

/**
 * @ingroup glump_buffers
 * @brief Computes the maximum element synchronously on the host.
 *
 * Scans every element of `buffer` and returns the largest value according to
 * `operator<`. The buffer must not be empty (checked with
 * `GLUMP_DEBUG_ASSERT` in Debug builds). For @ref glump::sycl_storage the scan
 * runs through a blocking host accessor, so it synchronizes with queued work;
 * that blocking behavior is explicit in the @ref glump::host token. To reduce
 * on the device without blocking, use the scoped @ref glump::max_value overload
 * and wait on the returned dependency explicitly.
 *
 * @tparam T Element type supporting `operator<`.
 * @tparam Dim Number of dimensions.
 * @tparam Storage Storage policy tag.
 * @param buffer Non-empty buffer to reduce.
 * @return Maximum element value.
 * @see glump::max_value, glump::min_value, glump::host_view
 */
template <typename T, size_t Dim, typename Storage>
[[nodiscard]] T max_value(execution_host /*unused*/,
                          const data_buffer<T, Dim, Storage> &buffer) {
  return storage_traits<Storage>::max_value_host(buffer);
}

/**
 * @ingroup glump_buffers
 * @brief Records a minimum reduction into a result buffer inside a scope.
 *
 * Writes the minimum element of `input` into the single element of `result`.
 * Both buffers must use the same storage policy and element type; `input`
 * must not be empty and `size(result)` must be 1 (checked with
 * `GLUMP_DEBUG_ASSERT` in Debug builds). For @ref glump::execution_cpu the
 * reduction runs immediately on the calling thread. For
 * @ref glump::execution_sycl it records a parallel device reduction on the
 * command group's handler and writes the result asynchronously; this operation
 * never waits for the device or reads the result back to the host. Call
 * @ref glump::wait on the enclosing dependency and then explicitly transfer
 * the result with @ref glump::copy_into (or a host view) before reading it.
 *
 * @tparam Execution Execution handle type, excluding @ref
 * glump::execution_host.
 * @tparam T Element type supporting `operator<`.
 * @tparam Dim Number of dimensions of the input.
 * @tparam Storage Storage policy tag.
 * @param execution Active execution handle.
 * @param input Non-empty input buffer to reduce.
 * @param result One-element result buffer receiving the minimum.
 * @see glump::min_value, glump::wait, glump::copy_into
 */
template <typename Execution,
          typename T,
          size_t Dim,
          typename Storage,
          std::enable_if_t<detail::is_scoped_execution_v<Execution>, int> = 0>
void min_value(Execution                          &execution,
               const data_buffer<T, Dim, Storage> &input,
               data_buffer<T, 1, Storage>         &result) {
  GLUMP_DEBUG_ASSERT(size(input) != 0);
  GLUMP_DEBUG_ASSERT(size(result) == 1);
  storage_traits<Storage>::min_value(execution, input, result);
}

/**
 * @ingroup glump_buffers
 * @brief Records a maximum reduction into a result buffer inside a scope.
 *
 * Writes the maximum element of `input` into the single element of `result`.
 * Both buffers must use the same storage policy and element type; `input`
 * must not be empty and `size(result)` must be 1 (checked with
 * `GLUMP_DEBUG_ASSERT` in Debug builds). For @ref glump::execution_cpu the
 * reduction runs immediately on the calling thread. For
 * @ref glump::execution_sycl it records a parallel device reduction on the
 * command group's handler and writes the result asynchronously; this operation
 * never waits for the device or reads the result back to the host. Call
 * @ref glump::wait on the enclosing dependency and then explicitly transfer
 * the result with @ref glump::copy_into (or a host view) before reading it.
 *
 * @tparam Execution Execution handle type, excluding @ref
 * glump::execution_host.
 * @tparam T Element type supporting `operator<`.
 * @tparam Dim Number of dimensions of the input.
 * @tparam Storage Storage policy tag.
 * @param execution Active execution handle.
 * @param input Non-empty input buffer to reduce.
 * @param result One-element result buffer receiving the maximum.
 * @see glump::max_value, glump::min_value, glump::wait, glump::copy_into
 */
template <typename Execution,
          typename T,
          size_t Dim,
          typename Storage,
          std::enable_if_t<detail::is_scoped_execution_v<Execution>, int> = 0>
void max_value(Execution                          &execution,
               const data_buffer<T, Dim, Storage> &input,
               data_buffer<T, 1, Storage>         &result) {
  GLUMP_DEBUG_ASSERT(size(input) != 0);
  GLUMP_DEBUG_ASSERT(size(result) == 1);
  storage_traits<Storage>::max_value(execution, input, result);
}

/** @} */

} // namespace glump
