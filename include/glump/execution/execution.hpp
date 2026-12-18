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

struct execution_host {};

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

template <typename Executor, typename Func>
auto execute(Executor &executor, Func &&func) ->
    typename executor_traits<Executor>::dependency_type {
  return executor_traits<Executor>::execute(executor, std::forward<Func>(func));
}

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

template <
    typename Execution,
    typename Extents,
    typename Func,
    std::enable_if_t<detail::is_extent_like_v<std::decay_t<Extents>>, int> = 0>
void parallel_for(Execution &execution, const Extents &extents, Func &&func) {
  execution_traits<Execution>::parallel_for(
      execution, detail::to_extent(extents), std::forward<Func>(func));
}

template <typename Execution, typename Func>
void single_task(Execution &execution, Func &&func) {
  execution_traits<Execution>::single_task(execution, std::forward<Func>(func));
}

/** @} */

} // namespace glump
