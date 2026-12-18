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

template <typename Executor, typename T, size_t Dim>
using storage_for_t = typename executor_traits<std::remove_cv_t<
    std::remove_reference_t<Executor>>>::template storage_type<T, Dim>;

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

template <typename T, size_t Dim, typename Storage = host_storage>
class data_buffer {
  static_assert(!std::is_const_v<T>, "data_buffer stores non-const T");
  static_assert(Dim > 0, "data_buffer requires at least one dimension");

public:
  using value_type     = T;
  using storage_policy = Storage;
  using storage_type =
      typename storage_traits<Storage>::template storage_type<T, Dim>;
  using extent_type                 = extent<Dim>;
  static constexpr size_t dimension = Dim;

  explicit data_buffer(const extent<Dim> &extents)
      : extents_(extents),
        storage_(storage_traits<Storage>::template make<T, Dim>(extents)) {
  }

  data_buffer(const extent<Dim> &extents, storage_type storage)
      : extents_(extents), storage_(std::move(storage)) {
  }

  data_buffer(data_buffer &&other) noexcept(
      std::is_nothrow_move_constructible_v<storage_type>)
      : extents_(other.extents_), storage_(std::move(other.storage_)) {
    other.extents_ = {};
  }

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

template <typename T, size_t Dim>
using host_buffer = data_buffer<T, Dim, host_storage>;

template <typename T, size_t Dim, typename Storage>
[[nodiscard]] size_t size(const data_buffer<T, Dim, Storage> &buffer) noexcept {
  return detail::flat_size(detail::buffer_access::extents(buffer));
}

template <typename T, size_t Dim, typename Storage>
[[nodiscard]] bool empty(const data_buffer<T, Dim, Storage> &buffer) noexcept {
  return size(buffer) == 0;
}

template <typename T, size_t Dim, typename Storage>
[[nodiscard]] const extent<Dim> &
extents(const data_buffer<T, Dim, Storage> &buffer) noexcept {
  return detail::buffer_access::extents(buffer);
}

// Factories

template <
    typename T,
    typename Extents,
    std::enable_if_t<detail::is_extent_like_v<std::decay_t<Extents>>, int> = 0>
auto make_buffer(const Extents &extents)
    -> data_buffer<T,
                   detail::extent_dim_v<std::decay_t<Extents>>,
                   host_storage> {
  using converted_extents = std::decay_t<Extents>;
  constexpr size_t Dim    = detail::extent_dim_v<converted_extents>;
  return detail::make_buffer_impl<T, Dim, host_storage>(
      detail::to_extent(extents));
}

template <
    typename T,
    typename Executor,
    typename Extents,
    std::enable_if_t<detail::is_extent_like_v<std::decay_t<Extents>>, int> = 0>
auto make_buffer(Executor &executor, const Extents &extents) -> data_buffer<
    T,
    detail::extent_dim_v<std::decay_t<Extents>>,
    detail::storage_for_t<Executor,
                          T,
                          detail::extent_dim_v<std::decay_t<Extents>>>> {
  using converted_extents = std::decay_t<Extents>;
  constexpr size_t Dim    = detail::extent_dim_v<converted_extents>;
  using storage_type      = detail::storage_for_t<Executor, T, Dim>;
  return detail::make_buffer_with_executor_impl<T, Dim, storage_type>(
      executor, detail::to_extent(extents));
}

template <
    typename T,
    typename Storage,
    typename Extents,
    std::enable_if_t<detail::is_extent_like_v<std::decay_t<Extents>>, int> = 0,
    typename... Args>
auto make_buffer(const Extents &extents, Args &&...args)
    -> data_buffer<T, detail::extent_dim_v<std::decay_t<Extents>>, Storage> {
  using converted_extents = std::decay_t<Extents>;
  constexpr size_t Dim    = detail::extent_dim_v<converted_extents>;
  return detail::make_buffer_impl<T, Dim, Storage>(detail::to_extent(extents),
                                                   std::forward<Args>(args)...);
}

template <
    typename T,
    typename Storage,
    typename Executor,
    typename Extents,
    std::enable_if_t<detail::is_extent_like_v<std::decay_t<Extents>>, int> = 0,
    typename... Args>
auto make_buffer(Executor &executor, const Extents &extents, Args &&...args)
    -> data_buffer<T, detail::extent_dim_v<std::decay_t<Extents>>, Storage> {
  using converted_extents = std::decay_t<Extents>;
  constexpr size_t Dim    = detail::extent_dim_v<converted_extents>;
  return detail::make_buffer_with_executor_impl<T, Dim, Storage>(
      executor, detail::to_extent(extents), std::forward<Args>(args)...);
}

/** @} */

// Data access

/** @addtogroup glump_views
 *  @{
 */

template <typename Execution, typename T, size_t Dim, typename Storage>
auto view(Execution &execution, data_buffer<T, Dim, Storage> &buffer)
    -> decltype(storage_traits<Storage>::make_view(execution, buffer)) {
  return storage_traits<Storage>::make_view(execution, buffer);
}

template <typename Execution, typename T, size_t Dim, typename Storage>
auto view(Execution &execution, const data_buffer<T, Dim, Storage> &buffer)
    -> decltype(storage_traits<Storage>::make_view(execution, buffer)) {
  return storage_traits<Storage>::make_view(execution, buffer);
}

template <typename T, size_t Dim, typename Storage>
auto host_view(execution_host /*unused*/, data_buffer<T, Dim, Storage> &buffer)
    -> decltype(storage_traits<Storage>::make_host_view(buffer)) {
  return storage_traits<Storage>::make_host_view(buffer);
}

template <typename T, size_t Dim, typename Storage>
auto host_view(execution_host /*unused*/,
               const data_buffer<T, Dim, Storage> &buffer)
    -> decltype(storage_traits<Storage>::make_host_view(buffer)) {
  return storage_traits<Storage>::make_host_view(buffer);
}

/** @} */

// Operations

/** @addtogroup glump_buffers
 *  @{
 */

template <typename T, size_t Dim, typename Storage>
void fill(execution_host /*unused*/,
          data_buffer<T, Dim, Storage> &buffer,
          const T                      &value) {
  storage_traits<Storage>::fill_host(buffer, value);
}

template <
    typename Execution,
    typename T,
    size_t Dim,
    typename Storage,
    std::enable_if_t<!std::is_same_v<std::decay_t<Execution>, execution_host>,
                     int> = 0>
void fill(Execution                    &execution,
          data_buffer<T, Dim, Storage> &buffer,
          const T                      &value) {
  storage_traits<Storage>::fill(execution, buffer, value);
}

template <typename T, size_t Dim, typename Storage>
void clear(execution_host token, data_buffer<T, Dim, Storage> &buffer) {
  fill(token, buffer, T{});
}

template <
    typename Execution,
    typename T,
    size_t Dim,
    typename Storage,
    std::enable_if_t<!std::is_same_v<std::decay_t<Execution>, execution_host>,
                     int> = 0>
void clear(Execution &execution, data_buffer<T, Dim, Storage> &buffer) {
  fill(execution, buffer, T{});
}

template <typename T, size_t Dim, typename Storage>
void copy_from(execution_host /*unused*/,
               data_buffer<T, Dim, Storage> &buffer,
               const T                      *src) {
  storage_traits<Storage>::copy_from_host(buffer, src);
}

template <
    typename Execution,
    typename T,
    size_t Dim,
    typename Storage,
    std::enable_if_t<!std::is_same_v<std::decay_t<Execution>, execution_host>,
                     int> = 0>
void copy_from(Execution                    &execution,
               data_buffer<T, Dim, Storage> &buffer,
               const T                      *src) {
  storage_traits<Storage>::copy_from(execution, buffer, src);
}

template <typename T, size_t Dim, typename Storage>
void copy_into(execution_host /*unused*/,
               const data_buffer<T, Dim, Storage> &buffer,
               T                                  *dst) {
  storage_traits<Storage>::copy_into_host(buffer, dst);
}

template <
    typename Execution,
    typename T,
    size_t Dim,
    typename Storage,
    std::enable_if_t<!std::is_same_v<std::decay_t<Execution>, execution_host>,
                     int> = 0>
void copy_into(Execution                          &execution,
               const data_buffer<T, Dim, Storage> &buffer,
               T                                  *dst) {
  storage_traits<Storage>::copy_into(execution, buffer, dst);
}

/** @} */

} // namespace glump
