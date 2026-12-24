// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "glump/core.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <type_traits>

namespace glump::detail {

template <typename T> struct is_extent_like : std::false_type {};

template <typename Int, size_t Dim>
struct is_extent_like<std::array<Int, Dim>>
    : std::bool_constant<std::is_integral_v<Int> &&
                         !std::is_same_v<Int, bool>> {};

template <size_t Dim> struct is_extent_like<extent<Dim>> : std::true_type {};

template <typename T>
inline constexpr bool is_extent_like_v = is_extent_like<T>::value;

template <typename T>
inline constexpr bool decay_is_extent_like_v =
    is_extent_like_v<std::decay_t<T>>;

template <typename T> struct extent_dim;

template <typename Int, size_t Dim>
struct extent_dim<std::array<Int, Dim>> : std::integral_constant<size_t, Dim> {
};

template <size_t Dim>
struct extent_dim<extent<Dim>> : std::integral_constant<size_t, Dim> {};

template <typename T>
inline constexpr size_t extent_dim_v = extent_dim<T>::value;

template <typename T>
inline constexpr size_t decay_extent_dim_v = extent_dim_v<std::decay_t<T>>;

template <size_t Dim>
constexpr size_t flat_size(const extent<Dim> &extents) noexcept {
  size_t size = 1;
  for (const auto length : extents) {
    size *= length;
  }
  return size;
}

template <size_t Dim>
constexpr extent<Dim> compute_strides(const extent<Dim> &extents) noexcept {
  extent<Dim> strides{};
  strides[Dim - 1] = 1;
  for (size_t dir = Dim - 1; dir > 0; --dir) {
    strides[dir - 1] = strides[dir] * extents[dir];
  }
  return strides;
}

template <size_t Dim>
constexpr size_t flat_offset(const pos<Dim>    &index,
                             const extent<Dim> &strides) noexcept {
  size_t offset = 0;
  for (size_t dir = 0; dir < Dim; ++dir) {
    offset += index[dir] * strides[dir];
  }
  return offset;
}

template <size_t Dim>
constexpr bool in_bounds(const pos<Dim>    &index,
                         const extent<Dim> &extents) noexcept {
  for (size_t dir = 0; dir < Dim; ++dir) {
    if (index[dir] >= extents[dir]) {
      return false;
    }
  }
  return true;
}

template <size_t Dim>
constexpr extent<Dim> to_extent(const extent<Dim> &extents) noexcept {
  return extents;
}

template <typename Int, size_t Dim>
constexpr extent<Dim> to_extent(const std::array<Int, Dim> &extents) noexcept {
  static_assert(std::is_integral_v<Int>,
                "glump extents must use an integral type");
  static_assert(!std::is_same_v<Int, bool>, "glump extents must not use bool");
  return extent<Dim>(extents);
}

template <size_t Dim, typename Func>
void for_each_index(const extent<Dim> &extents, Func func) {
  pos<Dim>     index{};
  const size_t total = flat_size(extents);
  for (size_t flat = 0; flat < total; ++flat) {
    func(static_cast<const pos<Dim> &>(index));
    for (size_t dir = Dim; dir-- > 0;) {
      if (++index[dir] < extents[dir]) {
        break;
      }
      index[dir] = 0;
    }
  }
}

} // namespace glump::detail
