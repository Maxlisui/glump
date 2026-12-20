// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef _MSVC_LANG
#if _MSVC_LANG < 201703L
#error "glump requires C++17 or newer"
#endif
#elif __cplusplus < 201703L
#error "glump requires C++17 or newer"
#endif

#include <array>
#include <cstddef>
#include <type_traits>

#ifndef GLUMP_HD
#define GLUMP_HD
#endif

#ifndef GLUMP_DEBUG_ASSERT
#ifdef _MSC_VER
#include <cassert>
#define GLUMP_DEBUG_ASSERT(condition) assert(condition)
#elif defined(NDEBUG)
#define GLUMP_DEBUG_ASSERT(condition) ((void)0)
#else
#define GLUMP_DEBUG_ASSERT(condition) ((condition) ? (void)0 : __builtin_trap())
#endif
#endif

namespace glump {

/** @addtogroup glump_core
 *  @{
 */

/**
 * @brief Fixed-size array of dimension extents or indices.
 *
 * Stores one non-negative `size_t` value per dimension. The type is used for
 * buffer extents (`extent<Dim>`) and positions (`pos<Dim>`), and interoperates
 * with `std::array` of integral, non-boolean values.
 *
 * Component access through `operator[]` is bounds checked with
 * `GLUMP_DEBUG_ASSERT`; checks are compiled out unless Debug assertions are
 * enabled. All operations are `constexpr` and `noexcept`.
 *
 * @tparam Dim Number of dimensions. Must be greater than zero.
 */
template <size_t Dim> class extent_array {
  static_assert(Dim > 0, "glump extent arrays require at least one dimension");

public:
  /// Element type for one extent or index component.
  using value_type = size_t;
  /// Type used for sizes and indices.
  using size_type = size_t;
  /// Contiguous iterator over dimension values.
  using iterator = size_t *;
  /// Contiguous const iterator over dimension values.
  using const_iterator = const size_t *;

  /**
   * @brief Constructs an extent with all dimensions set to zero.
   */
  constexpr extent_array() noexcept = default;

  /**
   * @brief Constructs an extent from an array of integral dimensions.
   *
   * Values are converted to `size_t`; negative signed values trigger a
   * `GLUMP_DEBUG_ASSERT` in Debug builds.
   *
   * @tparam Int Integral, non-boolean element type.
   * @param values Source array with exactly `Dim` entries.
   */
  template <
      typename Int,
      std::enable_if_t<std::is_integral_v<Int> && !std::is_same_v<Int, bool>,
                       int> = 0>
  explicit constexpr extent_array(const std::array<Int, Dim> &values) noexcept {
    auto       *destination = values_.data();
    const auto *source      = values.data();
    for (size_t dir = 0; dir < Dim; ++dir) {
      if constexpr (std::is_signed_v<Int>) {
        GLUMP_DEBUG_ASSERT(source[dir] >= 0);
      }
      destination[dir] = static_cast<size_t>(source[dir]);
    }
  }

  /**
   * @brief Constructs an extent from `Dim` individual integral dimensions.
   *
   * Values are converted to `size_t`; negative signed values trigger a
   * `GLUMP_DEBUG_ASSERT` in Debug builds.
   *
   * @tparam Args Integral, non-boolean dimension types.
   * @param args Exactly `Dim` values in dimension order.
   */
  template <typename... Args,
            std::enable_if_t<sizeof...(Args) == Dim &&
                                 (std::is_integral_v<Args> && ...) &&
                                 (!std::is_same_v<Args, bool> && ...),
                             int> = 0>
  explicit constexpr extent_array(Args... args) noexcept
      : values_{static_cast<size_t>(args)...} {
    (
        [&] {
          if constexpr (std::is_signed_v<Args>) {
            GLUMP_DEBUG_ASSERT(args >= 0);
          }
        }(),
        ...);
  }

  /**
   * @brief Returns the number of dimensions.
   *
   * This is `Dim`, not the number of elements in a multidimensional shape;
   * use @ref glump::size for the total element count of a buffer.
   *
   * @return The compile-time rank `Dim`.
   */
  [[nodiscard]] constexpr size_type size() const noexcept {
    return Dim;
  }

  /**
   * @brief Reports whether the extent has zero dimensions.
   *
   * Always returns `false` because `Dim > 0`; an extent with all-zero
   * dimensions is not itself empty.
   *
   * @return `false`.
   */
  [[nodiscard]] constexpr bool empty() const noexcept {
    return false;
  }

  /**
   * @brief Returns a pointer to the first dimension.
   * @return Contiguous pointer to `Dim` values.
   */
  [[nodiscard]] constexpr value_type *data() noexcept {
    return values_.data();
  }

  /**
   * @brief Returns a const pointer to the first dimension.
   * @return Contiguous const pointer to `Dim` values.
   */
  [[nodiscard]] constexpr const value_type *data() const noexcept {
    return values_.data();
  }

  /// @brief Returns an iterator to the first dimension.
  [[nodiscard]] constexpr iterator begin() noexcept {
    return values_.data();
  }
  /// @brief Returns a const iterator to the first dimension.
  [[nodiscard]] constexpr const_iterator begin() const noexcept {
    return values_.data();
  }
  /// @brief Returns a const iterator to the first dimension.
  [[nodiscard]] constexpr const_iterator cbegin() const noexcept {
    return values_.data();
  }

  /// @brief Returns a one-past-the-end iterator.
  [[nodiscard]] constexpr iterator end() noexcept {
    return values_.data() + Dim;
  }
  /// @brief Returns a one-past-the-end const iterator.
  [[nodiscard]] constexpr const_iterator end() const noexcept {
    return values_.data() + Dim;
  }
  /// @brief Returns a one-past-the-end const iterator.
  [[nodiscard]] constexpr const_iterator cend() const noexcept {
    return values_.data() + Dim;
  }

  /**
   * @brief Accesses one dimension by index.
   *
   * @param index Dimension index in `[0, Dim)`.
   * @return Reference to the selected dimension value.
   * @warning The index is checked only in Debug builds via
   *          `GLUMP_DEBUG_ASSERT`; out-of-range access is undefined in
   *          Release builds.
   */
  constexpr value_type &operator[](const size_type index) noexcept {
    GLUMP_DEBUG_ASSERT(index < Dim);
    return values_.data()[index];
  }

  /**
   * @brief Accesses one dimension by index through a const extent.
   *
   * @param index Dimension index in `[0, Dim)`.
   * @return Const reference to the selected dimension value.
   * @warning The index is checked only in Debug builds via
   *          `GLUMP_DEBUG_ASSERT`; out-of-range access is undefined in
   *          Release builds.
   */
  constexpr const value_type &operator[](const size_type index) const noexcept {
    GLUMP_DEBUG_ASSERT(index < Dim);
    return values_.data()[index];
  }

  /**
   * @brief Compares two extents dimension by dimension.
   * @return `true` when all `Dim` components are equal.
   */
  friend constexpr bool operator==(const extent_array &lhs,
                                   const extent_array &rhs) noexcept {
    const auto *left  = lhs.data();
    const auto *right = rhs.data();
    for (size_t dir = 0; dir < Dim; ++dir) {
      if (left[dir] != right[dir]) {
        return false;
      }
    }
    return true;
  }

  /**
   * @brief Compares two extents dimension by dimension.
   * @return `true` when at least one component differs.
   */
  friend constexpr bool operator!=(const extent_array &lhs,
                                   const extent_array &rhs) noexcept {
    return !(lhs == rhs);
  }

private:
  std::array<size_t, Dim> values_{};
};

/// @brief Multi-dimensional position or index with `Dim` components.
template <size_t Dim> using pos = extent_array<Dim>;
/// @brief Multi-dimensional extent or shape with `Dim` components.
template <size_t Dim> using extent = extent_array<Dim>;

/** @} */

/// @brief Tag type selecting the synchronous host storage policy.
struct host_storage;
/// @brief Tag type selecting the SYCL buffer storage policy.
struct sycl_storage;

/**
 * @ingroup glump_execution
 * @brief Customization point describing an executor type.
 *
 * A user-defined executor `Executor` specializes `executor_traits<Executor>`
 * in namespace `glump` and provides:
 * - `using execution_type`: the execution handle passed to a scope callback;
 * - `using dependency_type`: the completion object returned by `execute`;
 * - `template <typename T, size_t Dim> using storage_type`: storage selected
 *   by @ref glump::make_buffer with this executor;
 * - `static dependency_type execute(Executor &, Func &&)`: opens an execution
 *   scope and invokes `Func` with an `execution_type`;
 * - `static void wait(Executor &)`: waits for all work submitted through the
 *   executor.
 *
 * The built-in specializations are `executor_traits<executor_cpu>` and
 * `executor_traits<executor_sycl>`.
 *
 * @tparam Executor Executor type to describe.
 */
template <typename Executor> struct executor_traits;

/**
 * @ingroup glump_execution
 * @brief Customization point describing an execution-scope handle.
 *
 * A specialization for an `Execution` handle provides:
 * - `template <size_t Dim, typename Func> static void parallel_for(
 *   Execution &, const extent<Dim> &, Func &&)`: submits one invocation of
 *   `Func` per position in the extent;
 * - `template <typename Func> static void single_task(Execution &, Func &&)`:
 *   submits one invocation of `Func`.
 *
 * The public @ref glump::parallel_for and @ref glump::single_task wrappers
 * forward to these functions.
 *
 * @tparam Execution Execution handle type to describe.
 */
template <typename Execution> struct execution_traits;

/**
 * @ingroup glump_execution
 * @brief Customization point for waiting on completion objects.
 *
 * A dependency type must provide a specialization with
 * `using wait_marker = void;` so @ref glump::wait can recognize it, and
 * `static void wait(Dependency &)` to block until completion or rethrow a
 * stored asynchronous error.
 *
 * @tparam Dependency Completion object type to describe.
 */
template <typename Dependency> struct dependency_traits;

/**
 * @ingroup glump_buffers
 * @brief Customization point describing a storage policy.
 *
 * A storage policy tag `Storage` specializes `storage_traits<Storage>` in
 * namespace `glump`. The specialization supplies:
 * - `template <typename T, size_t Dim> using storage_type`: the owning storage
 *   object held by @ref glump::data_buffer;
 * - `static storage_type<T, Dim> make(const extent<Dim> &extents, Args &&...)`
 *   and `make_for(Executor &, const extent<Dim> &extents, Args &&...)` for
 *   buffer creation;
 * - `make_host_view(buffer)` for non-const and const buffers;
 * - `make_view(execution, buffer)` for non-const and const buffers;
 * - synchronous host operations `fill_host`, `copy_from_host`,
 *   `copy_into_host`, `copy_host`, `min_value_host`, and `max_value_host`;
 * - scoped operations `fill`, `copy_from`, `copy_into`, `copy`, `min_value`,
 *   and `max_value`.
 *
 * The storage object must be movable; @ref glump::data_buffer owns it by
 * value. The built-in specializations are `storage_traits<host_storage>` and
 * `storage_traits<sycl_storage>`.
 *
 * @tparam Storage Storage policy tag.
 */
template <typename Storage> struct storage_traits;

} // namespace glump
