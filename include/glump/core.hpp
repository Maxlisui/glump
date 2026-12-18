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

template <size_t Dim> class extent_array {
  static_assert(Dim > 0, "glump extent arrays require at least one dimension");

public:
  using value_type     = size_t;
  using size_type      = size_t;
  using iterator       = size_t *;
  using const_iterator = const size_t *;

  constexpr extent_array() noexcept = default;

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

  [[nodiscard]] constexpr size_type size() const noexcept {
    return Dim;
  }
  [[nodiscard]] constexpr bool empty() const noexcept {
    return false;
  }

  [[nodiscard]] constexpr value_type *data() noexcept {
    return values_.data();
  }
  [[nodiscard]] constexpr const value_type *data() const noexcept {
    return values_.data();
  }

  [[nodiscard]] constexpr iterator begin() noexcept {
    return values_.data();
  }
  [[nodiscard]] constexpr const_iterator begin() const noexcept {
    return values_.data();
  }
  [[nodiscard]] constexpr const_iterator cbegin() const noexcept {
    return values_.data();
  }

  [[nodiscard]] constexpr iterator end() noexcept {
    return values_.data() + Dim;
  }
  [[nodiscard]] constexpr const_iterator end() const noexcept {
    return values_.data() + Dim;
  }
  [[nodiscard]] constexpr const_iterator cend() const noexcept {
    return values_.data() + Dim;
  }

  constexpr value_type &operator[](const size_type index) noexcept {
    GLUMP_DEBUG_ASSERT(index < Dim);
    return values_.data()[index];
  }

  constexpr const value_type &operator[](const size_type index) const noexcept {
    GLUMP_DEBUG_ASSERT(index < Dim);
    return values_.data()[index];
  }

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

  friend constexpr bool operator!=(const extent_array &lhs,
                                   const extent_array &rhs) noexcept {
    return !(lhs == rhs);
  }

private:
  std::array<size_t, Dim> values_{};
};

template <size_t Dim> using pos    = extent_array<Dim>;
template <size_t Dim> using extent = extent_array<Dim>;

/** @} */

struct host_storage;
struct sycl_storage;

template <typename Executor> struct executor_traits;
template <typename Execution> struct execution_traits;
template <typename Dependency> struct dependency_traits;
template <typename Storage> struct storage_traits;

} // namespace glump
