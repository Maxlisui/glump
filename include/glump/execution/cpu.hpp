// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "glump/detail/indexing.hpp"
#include "glump/execution/execution.hpp"

#include <utility>

namespace glump {

/** @ingroup glump_execution */
struct dependency_cpu {};

/** @ingroup glump_execution */
class executor_cpu;

/** @ingroup glump_execution */
class execution_cpu {
  friend struct executor_traits<executor_cpu>;
  friend struct execution_traits<execution_cpu>;

  execution_cpu() = default;

public:
  using executor_type = executor_cpu;

  execution_cpu(execution_cpu &&) noexcept            = default;
  execution_cpu &operator=(execution_cpu &&) noexcept = default;

  execution_cpu(const execution_cpu &)            = delete;
  execution_cpu &operator=(const execution_cpu &) = delete;

  ~execution_cpu() = default;
};

/** @ingroup glump_execution */
class executor_cpu {
public:
  executor_cpu() = default;
};

template <> struct dependency_traits<dependency_cpu> {
  using wait_marker = void;

  static void wait(dependency_cpu & /*unused*/) noexcept {
  }
};

template <> struct executor_traits<executor_cpu> {
  using execution_type  = execution_cpu;
  using dependency_type = dependency_cpu;

  template <typename T, size_t Dim> using storage_type = host_storage;

  template <typename Func>
  static dependency_type execute(executor_cpu & /*unused*/, Func &&func) {
    execution_type execution{};
    std::forward<Func>(func)(execution);
    return {};
  }

  static void wait(executor_cpu & /*unused*/) noexcept {
  }
};

template <> struct execution_traits<execution_cpu> {
  template <size_t Dim, typename Func>
  static void parallel_for(execution_cpu & /*unused*/,
                           const extent<Dim> &extents,
                           Func             &&func) {
    detail::for_each_index<Dim>(extents, std::forward<Func>(func));
  }

  template <typename Func>
  static void single_task(execution_cpu & /*unused*/, Func &&func) {
    std::forward<Func>(func)();
  }
};

} // namespace glump
