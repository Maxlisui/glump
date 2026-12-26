// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(GLUMP_USE_SYCL) && GLUMP_USE_SYCL

#include "glump/core.hpp"
#include "glump/detail/indexing.hpp"
#include "glump/execution/execution.hpp"
#include "glump/sycl/sycl.hpp"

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

/**
 * @ingroup glump_execution
 * @brief SYCL executor backed by a `sycl::queue`.
 *
 * Submission opens a SYCL command group through `execute`; the callback is
 * invoked with an @ref glump::execution_sycl handle bound to the command
 * group's `sycl::handler`. Buffers created with this executor use
 * @ref glump::sycl_storage. Waiting on the executor calls
 * `sycl::queue::wait_and_throw()`.
 *
 * @note Available only when `GLUMP_USE_SYCL` is enabled.
 * @see glump::execution_sycl, glump::sycl_storage, glump::execute
 */
class executor_sycl {
  friend struct executor_traits<executor_sycl>;
  template <typename> friend struct storage_traits;

public:
  /**
   * @brief Constructs an executor around a default-constructed queue.
   *
   * The queue selects the SYCL runtime's default device/context.
   */
  executor_sycl() = default;

  /**
   * @brief Constructs an executor using a copy of an existing queue.
   *
   * `sycl::queue` is a handle-like object; the executor stores its own copy
   * referring to the same underlying queue.
   *
   * @param queue Queue used to submit command groups.
   */
  explicit executor_sycl(const sycl::queue &queue) : queue_(queue) {
  }

private:
  sycl::queue queue_{}; // NOLINT(readability-redundant-member-init)
};

/**
 * @ingroup glump_execution
 * @brief Move-only SYCL execution-scope handle.
 *
 * Constructed by @ref glump::executor_sycl inside a command group and passed
 * to the callback of @ref glump::execute. It wraps the active
 * `sycl::handler` for the duration of that callback. Views created through it
 * own device accessors tied to the command group, and kernels submitted
 * through @ref glump::parallel_for or @ref glump::single_task are recorded on
 * the handler.
 *
 * @warning The handle is valid only inside its execution callback; do not
 *          store or use it after the callback returns.
 * @note Available only when `GLUMP_USE_SYCL` is enabled.
 */
class execution_sycl {
  template <typename> friend struct storage_traits;
  friend struct executor_traits<executor_sycl>;
  friend struct execution_traits<execution_sycl>;

  explicit execution_sycl(sycl::handler &handler) : handler_(&handler) {
  }

public:
  /// Executor associated with this execution handle.
  using executor_type = executor_sycl;

  /// Moves an execution handle.
  execution_sycl(execution_sycl &&) noexcept = default;
  /// Move-assigns an execution handle.
  execution_sycl &operator=(execution_sycl &&) noexcept = default;

  execution_sycl(const execution_sycl &)            = delete;
  execution_sycl &operator=(const execution_sycl &) = delete;

  ~execution_sycl() = default;

private:
  sycl::handler *handler_;
};

/**
 * @ingroup glump_execution
 * @brief Executor traits specialization for @ref glump::executor_sycl.
 *
 * Submits callback scopes to the executor's `sycl::queue`, yields
 * @ref glump::execution_sycl handles, returns a `sycl::event` as the
 * dependency, selects @ref glump::sycl_storage for buffer creation, and waits
 * with `queue::wait_and_throw()`.
 */
template <> struct executor_traits<executor_sycl> {
  /// Execution handle produced for SYCL command groups.
  using execution_type = execution_sycl;
  /// Completion object returned by @ref glump::execute.
  using dependency_type = sycl::event;

  /// Buffers created through an @ref glump::executor_sycl use SYCL storage.
  template <typename T, size_t Dim> using storage_type = sycl_storage;

  /**
   * @brief Submits a command group to the executor's queue.
   *
   * Invokes `func(execution_sycl)` inside the queue submission callback so
   * that scoped views and kernels bind to the command group's handler.
   *
   * @tparam Func Callable accepting an @ref glump::execution_sycl &.
   * @param executor Executor whose queue receives the command group.
   * @param func Callback that records commands in the scope.
   * @return Event identifying completion of the submitted command group.
   */
  template <typename Func>
  static dependency_type execute(executor_sycl &executor, Func &&func) {
    return executor.queue_.submit(
        [func = std::forward<Func>(func)](sycl::handler &handler) mutable {
          execution_type execution{handler};
          func(execution);
        });
  }

  /**
   * @brief Waits for all work in the executor's queue.
   *
   * Calls `sycl::queue::wait_and_throw()`, blocking until all previously
   * submitted queue work completes and rethrowing asynchronous errors.
   */
  static void wait(executor_sycl &executor) {
    executor.queue_.wait_and_throw();
  }
};

/**
 * @ingroup glump_execution
 * @brief Dependency traits specialization for `sycl::event`.
 *
 * Allows events returned by @ref glump::executor_sycl and
 * @ref glump::execute to be passed to @ref glump::wait.
 */
template <> struct dependency_traits<sycl::event> {
  /// Marker type used by @ref glump::wait to detect dependency types.
  using wait_marker = void;

  /**
   * @brief Waits for the event and propagates asynchronous errors.
   * @param event Event to wait on.
   */
  static void wait(sycl::event &event) {
    event.wait_and_throw();
  }
};

/**
 * @ingroup glump_execution
 * @brief Execution traits specialization for @ref glump::execution_sycl.
 *
 * @ref glump::parallel_for maps an extent to a 1-3 dimensional `sycl::range`
 * and records `sycl::handler::parallel_for`; the kernel receives a
 * `const pos<Dim> &` rebuilt from the `sycl::item` id. Empty extents record no
 * command. @ref glump::single_task records `sycl::handler::single_task`.
 */
template <> struct execution_traits<execution_sycl> {
  /**
   * @brief Records a multidimensional parallel kernel on the SYCL handler.
   *
   * @tparam Dim Number of dimensions; constrained to 1, 2, or 3 at compile
   *             time.
   * @tparam Func Callable invocable with `const pos<Dim> &` on the device.
   * @param execution Active SYCL execution handle.
   * @param extents Shape of the launched range.
   * @param func Kernel body.
   */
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

  /**
   * @brief Records a single nullary task on the SYCL handler.
   *
   * @tparam Func Nullary callable compatible with device execution.
   * @param execution Active SYCL execution handle.
   * @param func Task body.
   */
  template <typename Func>
  static void single_task(execution_sycl &execution, Func &&func) {
    execution.handler_->single_task(
        [func = std::forward<Func>(func)] { func(); });
  }
};

} // namespace glump

#endif
