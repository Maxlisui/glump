// SPDX-License-Identifier: Apache-2.0

#include <glump/glump.hpp>

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <vector>

static void set_processed_items(benchmark::State &state, const int64_t count) {
  state.SetItemsProcessed(count * state.iterations());
}

static void perform_task(std::uint64_t &sink) {
  sink += 1;
  benchmark::DoNotOptimize(sink);
}

static void cpu_direct_call(benchmark::State &state) {
  std::uint64_t sink = 0;
  for (auto _ : state) {
    perform_task(sink);
  }
  benchmark::DoNotOptimize(sink);
  set_processed_items(state, 1);
}

static void cpu_execute(benchmark::State &state) {
  glump::executor_cpu executor;
  std::uint64_t       sink = 0;
  for (auto _ : state) {
    auto dependency = glump::execute(
        executor, [&sink](auto & /*execution*/) { perform_task(sink); });
    glump::wait(dependency);
    glump::wait(executor);
  }
  benchmark::DoNotOptimize(sink);
  set_processed_items(state, 1);
}

static void cpu_single_task(benchmark::State &state) {
  glump::executor_cpu executor;
  std::uint64_t       sink = 0;
  for (auto _ : state) {
    auto dependency = glump::execute(executor, [&sink](auto &execution) {
      glump::single_task(execution, [&sink] { perform_task(sink); });
    });
    glump::wait(dependency);
    glump::wait(executor);
  }
  benchmark::DoNotOptimize(sink);
  set_processed_items(state, 1);
}

static void cpu_parallel_for_1d_glump(benchmark::State &state) {
  const auto          count   = static_cast<std::size_t>(state.range(0));
  const auto          extents = glump::extent<1>{count};
  glump::executor_cpu executor;
  std::vector<int>    output(count);
  for (auto _ : state) {
    auto dependency = glump::execute(executor, [&](auto &execution) {
      glump::parallel_for(
          execution, extents, [&output](const glump::pos<1> &index) {
            output[index[0]] = static_cast<int>(index[0]);
          });
    });
    glump::wait(dependency);
    glump::wait(executor);
    benchmark::ClobberMemory();
  }
  set_processed_items(state, state.range(0));
}

static void cpu_parallel_for_1d_direct(benchmark::State &state) {
  const auto       count = static_cast<std::size_t>(state.range(0));
  std::vector<int> output(count);
  for (auto _ : state) {
    for (std::size_t index = 0; index < count; ++index) {
      output[index] = static_cast<int>(index);
    }
    benchmark::ClobberMemory();
  }
  set_processed_items(state, state.range(0));
}

static void cpu_parallel_for_2d_glump(benchmark::State &state) {
  const auto          rows    = static_cast<std::size_t>(state.range(0));
  const auto          cols    = rows;
  const auto          count   = rows * cols;
  const auto          extents = glump::extent<2>{rows, cols};
  glump::executor_cpu executor;
  std::vector<int>    output(count);
  for (auto _ : state) {
    auto dependency = glump::execute(executor, [&](auto &execution) {
      glump::parallel_for(
          execution, extents, [&output, cols](const glump::pos<2> &index) {
            const auto flat = (index[0] * cols) + index[1];
            output[flat]    = static_cast<int>(flat);
          });
    });
    glump::wait(dependency);
    glump::wait(executor);
    benchmark::ClobberMemory();
  }
  set_processed_items(state, state.range(0) * state.range(0));
}

static void cpu_parallel_for_2d_nested(benchmark::State &state) {
  const auto       rows  = static_cast<std::size_t>(state.range(0));
  const auto       cols  = rows;
  const auto       count = rows * cols;
  std::vector<int> output(count);
  for (auto _ : state) {
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t col = 0; col < cols; ++col) {
        const auto flat = (row * cols) + col;
        output[flat]    = static_cast<int>(flat);
      }
    }
    benchmark::ClobberMemory();
  }
  set_processed_items(state, state.range(0) * state.range(0));
}

static void cpu_parallel_for_2d_flat(benchmark::State &state) {
  const auto       rows  = static_cast<std::size_t>(state.range(0));
  const auto       count = rows * rows;
  std::vector<int> output(count);
  for (auto _ : state) {
    for (std::size_t flat = 0; flat < count; ++flat) {
      output[flat] = static_cast<int>(flat);
    }
    benchmark::ClobberMemory();
  }
  set_processed_items(state, state.range(0) * state.range(0));
}

static void cpu_parallel_for_3d_glump(benchmark::State &state) {
  const auto          side    = static_cast<std::size_t>(state.range(0));
  const auto          count   = side * side * side;
  const auto          extents = glump::extent<3>{side, side, side};
  glump::executor_cpu executor;
  std::vector<int>    output(count);
  for (auto _ : state) {
    auto dependency = glump::execute(executor, [&](auto &execution) {
      glump::parallel_for(
          execution, extents, [&output, side](const glump::pos<3> &index) {
            const auto flat =
                (((index[0] * side) + index[1]) * side) + index[2];
            output[flat] = static_cast<int>(flat);
          });
    });
    glump::wait(dependency);
    glump::wait(executor);
    benchmark::ClobberMemory();
  }
  set_processed_items(state, state.range(0) * state.range(0) * state.range(0));
}

static void cpu_parallel_for_3d_nested(benchmark::State &state) {
  const auto       side  = static_cast<std::size_t>(state.range(0));
  const auto       count = side * side * side;
  std::vector<int> output(count);
  for (auto _ : state) {
    for (std::size_t z = 0; z < side; ++z) {
      for (std::size_t y = 0; y < side; ++y) {
        for (std::size_t x = 0; x < side; ++x) {
          const auto flat = (((z * side) + y) * side) + x;
          output[flat]    = static_cast<int>(flat);
        }
      }
    }
    benchmark::ClobberMemory();
  }
  set_processed_items(state, state.range(0) * state.range(0) * state.range(0));
}

static void cpu_parallel_for_3d_flat(benchmark::State &state) {
  const auto       side  = static_cast<std::size_t>(state.range(0));
  const auto       count = side * side * side;
  std::vector<int> output(count);
  for (auto _ : state) {
    for (std::size_t flat = 0; flat < count; ++flat) {
      output[flat] = static_cast<int>(flat);
    }
    benchmark::ClobberMemory();
  }
  set_processed_items(state, state.range(0) * state.range(0) * state.range(0));
}

BENCHMARK(cpu_direct_call);
BENCHMARK(cpu_execute);
BENCHMARK(cpu_single_task);

BENCHMARK(cpu_parallel_for_1d_glump)->RangeMultiplier(8)->Range(64, 1 << 18);
BENCHMARK(cpu_parallel_for_1d_direct)->RangeMultiplier(8)->Range(64, 1 << 18);

BENCHMARK(cpu_parallel_for_2d_glump)->RangeMultiplier(8)->Range(8, 512);
BENCHMARK(cpu_parallel_for_2d_nested)->RangeMultiplier(8)->Range(8, 512);
BENCHMARK(cpu_parallel_for_2d_flat)->RangeMultiplier(8)->Range(8, 512);

BENCHMARK(cpu_parallel_for_3d_glump)->RangeMultiplier(4)->Range(4, 64);
BENCHMARK(cpu_parallel_for_3d_nested)->RangeMultiplier(4)->Range(4, 64);
BENCHMARK(cpu_parallel_for_3d_flat)->RangeMultiplier(4)->Range(4, 64);
