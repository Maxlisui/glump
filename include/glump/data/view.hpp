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

/**
 * @ingroup glump_views
 * @brief Non-owning, strided N-dimensional view over data.
 *
 * A `data_view` stores its extents, precomputed row-major strides (the last
 * dimension has stride one), and an access policy object by value. It does not
 * own the underlying storage: a host view holds a raw pointer, while a SYCL
 * view holds an accessor whose lifetime determines when the data is valid.
 *
 * Views are normally created through @ref glump::host_view or
 * @ref glump::view. An access policy must provide a `reference` alias and
 * `reference get(size_t flat, const pos<Dim> &index) const`, where `flat` is
 * the row-major offset computed from the view's strides and `index` is the
 * multidimensional position (used by accessor-based policies). Host access
 * checks are performed in Debug builds with `GLUMP_DEBUG_ASSERT`.
 *
 * @tparam T Element type. May be const-qualified for read-only views.
 * @tparam Dim Number of dimensions.
 * @tparam AccessPolicy Policy object providing element access.
 * @see glump::host_view, glump::view, glump::host_pointer_access,
 *      glump::sycl_accessor_access
 */
template <typename T, size_t Dim, typename AccessPolicy> class data_view {
public:
  /// Element type exposed by the view.
  using value_type = T;
  /// Reference type returned by @ref at, as defined by the access policy.
  using reference = typename AccessPolicy::reference;
  /// Access policy type stored by the view.
  using access_policy_type = AccessPolicy;

  /**
   * @brief Constructs a view from extents and an access policy.
   *
   * Computes the row-major strides for `extents` and stores `access` by value.
   * Prefer @ref glump::host_view and @ref glump::view, which also enforce the
   * correct access policy for the buffer and scope.
   *
   * @param extents Shape of the viewed region.
   * @param access Policy object used for element access.
   */
  data_view(const extent<Dim> &extents, AccessPolicy access)
      : extents_(extents), strides_(detail::compute_strides(extents)),
        access_(std::move(access)) {
  }

  /**
   * @brief Accesses an element by multidimensional position.
   *
   * The flat offset is computed as the dot product of `index` and the view's
   * row-major strides. In Debug builds the position is checked against
   * @ref get_extents with `GLUMP_DEBUG_ASSERT`; no check is emitted when
   * assertions are disabled.
   *
   * Because `at` is a `const` member returning the access policy's `reference`,
   * a non-const view permits mutation even when the view object itself is
   * const. Read-only access is controlled by `T` being const-qualified.
   *
   * @param index Position with one component per dimension.
   * @return Reference to the selected element, whose constness follows `T`.
   * @warning Out-of-range positions are undefined in Release builds.
   */
  [[nodiscard]] reference at(const pos<Dim> &index) const {
    GLUMP_DEBUG_ASSERT(detail::in_bounds(index, extents_));
    return access_.get(detail::flat_offset(index, strides_), index);
  }

  /**
   * @brief Accesses a 1D element by coordinate.
   *
   * @param x Position in dimension 0.
   * @return Reference to the selected element.
   * @note This overload participates only when `Dim == 1`.
   */
  template <size_t d = Dim, typename = std::enable_if_t<d == 1>>
  [[nodiscard]] reference at(const size_t x) const {
    const pos<Dim> index{x};
    return at(index);
  }

  /**
   * @brief Accesses a 2D element by coordinates.
   *
   * @param x Position in dimension 0.
   * @param y Position in dimension 1.
   * @return Reference to the selected element.
   * @note This overload participates only when `Dim == 2`.
   */
  template <size_t d = Dim, typename = std::enable_if_t<d == 2>>
  [[nodiscard]] reference at(const size_t x, const size_t y) const {
    const pos<Dim> index{x, y};
    return at(index);
  }

  /**
   * @brief Accesses a 3D element by coordinates.
   *
   * @param x Position in dimension 0.
   * @param y Position in dimension 1.
   * @param z Position in dimension 2.
   * @return Reference to the selected element.
   * @note This overload participates only when `Dim == 3`.
   */
  template <size_t d = Dim, typename = std::enable_if_t<d == 3>>
  [[nodiscard]] reference
  at(const size_t x, const size_t y, const size_t z) const {
    const pos<Dim> index{x, y, z};
    return at(index);
  }

  /**
   * @brief Returns the shape of the view.
   *
   * @return Const reference to the stored extents, valid for the lifetime of
   *         the view.
   */
  [[nodiscard]] const extent<Dim> &get_extents() const noexcept {
    return extents_;
  }

  /**
   * @brief Applies a function to every element in row-major order.
   *
   * Traverses all positions of @ref get_extents serially on the calling
   * thread, with the last dimension varying fastest, and invokes
   * `func(const pos<Dim> &, reference)` for each position. The traversal
   * performs no allocation and submits no work; it is not a parallel
   * algorithm. If any extent is zero, `func` is not called.
   *
   * The callable is received by value and invoked as an lvalue. The position
   * reference is only valid for the duration of the call.
   *
   * @tparam Func Callable type accepting `(const pos<Dim> &, reference)`.
   * @param func Function invoked for each element.
   */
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
