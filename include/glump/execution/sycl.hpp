// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(GLUMP_USE_SYCL) && GLUMP_USE_SYCL

#include "glump/core.hpp"
#include "glump/detail/indexing.hpp"
#include "glump/execution/execution.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <utility>

namespace glump {

namespace detail {

template <size_t Dim>
sycl::range<Dim> sycl_range_from_extents(const extent<Dim> &extents) {
  sycl::range<Dim> range;
  for (size_t dir = 0; dir < Dim; ++dir) {
    range[dir] = extents[dir];
  }
  return range;
}

template <size_t Dim> sycl::id<Dim> sycl_id_from_pos(const pos<Dim> &index) {
  sycl::id<Dim> id;
  for (size_t dir = 0; dir < Dim; ++dir) {
    id[dir] = index[dir];
  }
  return id;
}

} // namespace detail

/** @ingroup glump_execution */
class executor_sycl {
  friend struct executor_traits<executor_sycl>;

public:
  executor_sycl() = default;
  explicit executor_sycl(const sycl::queue &queue) : queue_(queue) {
  }

private:
  sycl::queue queue_{}; // NOLINT(readability-redundant-member-init)
};

/** @ingroup glump_execution */
class execution_sycl {
  template <typename> friend struct storage_traits;
  friend struct executor_traits<executor_sycl>;
  friend struct execution_traits<execution_sycl>;

  explicit execution_sycl(sycl::handler &handler) : handler_(&handler) {
  }

public:
  using executor_type = executor_sycl;

  execution_sycl(execution_sycl &&) noexcept            = default;
  execution_sycl &operator=(execution_sycl &&) noexcept = default;

  execution_sycl(const execution_sycl &)            = delete;
  execution_sycl &operator=(const execution_sycl &) = delete;

  ~execution_sycl() = default;

private:
  sycl::handler *handler_;
};

template <> struct executor_traits<executor_sycl> {
  using execution_type  = execution_sycl;
  using dependency_type = sycl::event;

  template <typename T, size_t Dim> using storage_type = sycl_storage;

  template <typename Func>
  static dependency_type execute(executor_sycl &executor, Func &&func) {
    return executor.queue_.submit(
        [func = std::forward<Func>(func)](sycl::handler &handler) mutable {
          execution_type execution{handler};
          func(execution);
        });
  }

  static void wait(executor_sycl &executor) {
    executor.queue_.wait_and_throw();
  }
};

template <> struct dependency_traits<sycl::event> {
  using wait_marker = void;

  static void wait(sycl::event &event) {
    event.wait_and_throw();
  }
};

template <> struct execution_traits<execution_sycl> {
  template <size_t Dim, typename Func>
  static void parallel_for(execution_sycl    &execution,
                           const extent<Dim> &extents,
                           Func             &&func) {
    static_assert(Dim >= 1 && Dim <= 3,
                  "SYCL parallel_for supports 1-3 dimensions");

    if (detail::flat_size(extents) == 0) {
      return;
    }

    const auto range = detail::sycl_range_from_extents(extents);
    execution.handler_->parallel_for(
        range, [func = std::forward<Func>(func)](sycl::item<Dim> item) {
          pos<Dim> index{};
          for (size_t dir = 0; dir < Dim; ++dir) {
            index[dir] = static_cast<size_t>(item.get_id(dir));
          }
          func(static_cast<const pos<Dim> &>(index));
        });
  }

  template <typename Func>
  static void single_task(execution_sycl &execution, Func &&func) {
    execution.handler_->single_task(
        [func = std::forward<Func>(func)] { func(); });
  }
};

} // namespace glump

#endif
