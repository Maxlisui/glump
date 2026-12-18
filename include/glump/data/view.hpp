// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "glump/core.hpp"
#include "glump/detail/indexing.hpp"

#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace glump {

/** @addtogroup glump_views
 *  @{
 */

template <typename T, size_t Dim, typename AccessPolicy> class data_view {
public:
  using value_type         = T;
  using reference          = typename AccessPolicy::reference;
  using access_policy_type = AccessPolicy;

  data_view(const extent<Dim> &extents, AccessPolicy access)
      : extents_(extents), strides_(detail::compute_strides(extents)),
        access_(std::move(access)) {
  }

  [[nodiscard]] reference at(const pos<Dim> &index) const {
    GLUMP_DEBUG_ASSERT(detail::in_bounds(index, extents_));
    return access_.get(detail::flat_offset(index, strides_), index);
  }

  template <size_t d = Dim, typename = std::enable_if_t<d == 1>>
  [[nodiscard]] reference at(const size_t x) const {
    const pos<Dim> index{x};
    return at(index);
  }

  template <size_t d = Dim, typename = std::enable_if_t<d == 2>>
  [[nodiscard]] reference at(const size_t x, const size_t y) const {
    const pos<Dim> index{x, y};
    return at(index);
  }

  template <size_t d = Dim, typename = std::enable_if_t<d == 3>>
  [[nodiscard]] reference
  at(const size_t x, const size_t y, const size_t z) const {
    const pos<Dim> index{x, y, z};
    return at(index);
  }

  [[nodiscard]] const extent<Dim> &get_extents() const noexcept {
    return extents_;
  }

  template <typename Func> void for_each(Func func) const {
    static_assert(Dim > 0, "data_view requires at least one dimension");

    pos<Dim>     index{};
    const size_t total = detail::flat_size(extents_);
    for (size_t flat = 0; flat < total; ++flat) {
      func(static_cast<const pos<Dim> &>(index), access_.get(flat, index));

      for (size_t dir = Dim; dir-- > 0;) {
        if (++index[dir] < extents_[dir]) {
          break;
        }
        index[dir] = 0;
      }
    }
  }

private:
  extent<Dim>  extents_;
  extent<Dim>  strides_;
  AccessPolicy access_;
};

/** @} */

} // namespace glump
