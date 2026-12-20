// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "glump/core.hpp"
#include "glump/detail/indexing.hpp"

#include <type_traits>
#include <utility>

namespace glump {

/** @addtogroup glump_execution
 *  @{
 */

/**
 * @ingroup glump_execution
 * @brief Tag type selecting synchronous host operations.
 *
 * Values of this empty type are passed by value as the first argument to
 * synchronous host operations such as @ref glump::host_view,
 * @ref glump::fill, @ref glump::clear, @ref glump::copy_from, and
 * @ref glump::copy_into. Use the predefined @ref glump::host constant.
 *
 * @see glump::host
 */
struct execution_host {};

/// Global host-access token passed to synchronous host operations.
inline constexpr execution_host host{};

/** @} */

namespace detail {

template <typename T, typename = void> struct is_executor : std::false_type {};

template <typename T>
struct is_executor<T, std::void_t<typename executor_traits<T>::execution_type>>
    : std::true_type {};

template <typename T, typename = void>
struct is_dependency : std::false_type {};

template <typename T>
struct is_dependency<T, std::void_t<typename dependency_traits<T>::wait_marker>>
    : std::true_type {};

} // namespace detail

/** @addtogroup glump_execution
 *  @{
 */

/**
 * @ingroup glump_execution
 * @brief Opens an execution scope through an executor.
 *
 * Forwards to `executor_traits<Executor>::execute(executor, func)`, which
 * invokes `func` with an execution handle of the executor's `execution_type`
 * and returns its `dependency_type`. For @ref glump::executor_cpu the callback
 * runs immediately and the returned @ref glump::dependency_cpu is already
 * complete. For @ref glump::executor_sycl the callback builds a command group
 * submitted to the queue and the returned `sycl::event` completes when it
 * finishes.
 *
 * Because work may be asynchronous, the callback should capture data it needs
 * by value (especially views) and any referenced objects must outlive the
 * returned dependency. Use @ref glump::wait on the dependency or executor to
 * synchronize and surface asynchronous errors.
 *
 * @tparam Executor Executor type with an `executor_traits` specialization.
 * @tparam Func Callable invocable with the executor's `execution_type &`.
 * @param executor Executor used to submit the scope.
 * @param func Callback receiving the execution handle.
 * @return Backend-specific completion object for this submission.
 * @see glump::wait, glump::executor_traits, glump::parallel_for,
 *      glump::single_task
 */
template <typename Executor, typename Func>
auto execute(Executor &executor, Func &&func) ->
    typename executor_traits<Executor>::dependency_type {
  return executor_traits<Executor>::execute(executor, std::forward<Func>(func));
}

/**
 * @ingroup glump_execution
 * @brief Waits for an executor or a completion dependency.
 *
 * Accepts either an executor (recognized by its `executor_traits`
 * specialization) or a dependency (recognized by
 * `dependency_traits<Dependency>::wait_marker`). For @ref glump::executor_cpu
 * and @ref glump::dependency_cpu this is a no-op. For
 * @ref glump::executor_sycl it calls `queue::wait_and_throw()`, and for a
 * `sycl::event` dependency it calls `event::wait_and_throw()`, so
 * asynchronous errors propagate here.
 *
 * @tparam T Executor or dependency type.
 * @param object Executor or dependency to wait on.
 * @see glump::execute, glump::executor_traits, glump::dependency_traits
 */
template <typename T> void wait(T &object) {
  using object_type = std::remove_cv_t<T>;
  if constexpr (detail::is_executor<object_type>::value) {
    executor_traits<object_type>::wait(object);
  } else {
    static_assert(detail::is_dependency<object_type>::value,
                  "glump::wait requires an executor or a dependency");
    dependency_traits<object_type>::wait(object);
  }
}

/**
 * @ingroup glump_execution
 * @brief Submits a kernel over every position in a multidimensional extent.
 *
 * Converts `extents` (a @ref glump::extent or `std::array` of integral,
 * non-boolean values) to `extent<Dim>` and forwards to
 * `execution_traits<Execution>::parallel_for`. The callable receives a
 * `const pos<Dim> &` for each position.
 *
 * With @ref glump::execution_cpu the kernel runs serially on the calling
 * thread in row-major order (last dimension fastest). With
 * @ref glump::execution_sycl it records a `sycl::handler::parallel_for` over a
 * 1-3 dimensional range; the order of invocations is unspecified and the
 * kernel runs once the command group executes. An extent with zero total
 * elements submits no work in the SYCL backend.
 *
 * Must be called with an execution handle inside the callback passed to
 * @ref glump::execute. Execution handles and views captured by kernels must
 * not outlive their scope. The callable and its captures must be compatible
 * with the backend, including device code restrictions for SYCL kernels.
 *
 * @tparam Execution Execution handle type.
 * @tparam Extents Extent-like type or @ref glump::extent.
 * @tparam Func Callable invocable with `const pos<Dim> &`.
 * @param execution Active execution handle.
 * @param extents Size of each dimension; determines the invocation count.
 * @param func Kernel body called once per position.
 * @see glump::execute, glump::single_task, glump::view,
 *      glump::execution_traits
 */
template <
    typename Execution,
    typename Extents,
    typename Func,
    std::enable_if_t<detail::is_extent_like_v<std::decay_t<Extents>>, int> = 0>
void parallel_for(Execution &execution, const Extents &extents, Func &&func) {
  execution_traits<Execution>::parallel_for(
      execution, detail::to_extent(extents), std::forward<Func>(func));
}

/**
 * @ingroup glump_execution
 * @brief Submits a single task inside an execution scope.
 *
 * Forwards to `execution_traits<Execution>::single_task`. With
 * @ref glump::execution_cpu the callable runs immediately on the calling
 * thread. With @ref glump::execution_sycl it is recorded with
 * `sycl::handler::single_task` and executes once the command group runs.
 *
 * Must be called with an execution handle inside the callback passed to
 * @ref glump::execute.
 *
 * @tparam Execution Execution handle type.
 * @tparam Func Nullary callable.
 * @param execution Active execution handle.
 * @param func Task body.
 * @see glump::execute, glump::parallel_for, glump::execution_traits
 */
template <typename Execution, typename Func>
void single_task(Execution &execution, Func &&func) {
  execution_traits<Execution>::single_task(execution, std::forward<Func>(func));
}

/** @} */

} // namespace glump
