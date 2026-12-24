// SPDX-License-Identifier: Apache-2.0

#include <glump/glump.hpp>
#include <glump/sycl/sycl.hpp>

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

constexpr int fill_value = 42;

static std::vector<int> make_input(const std::size_t count) {
  std::vector<int> values(count);
  for (std::size_t index = 0; index < count; ++index) {
    values[index] = static_cast<int>(index % 17) - 8;
  }
  return values;
}

template <std::size_t Dim>
static sycl::range<Dim> make_range(const glump::extent<Dim> &extents) {
  sycl::range<Dim> range;
  for (std::size_t dir = 0; dir < Dim; ++dir) {
    range[dir] = extents[dir];
  }
  return range;
}

struct sycl_runtime {
  sycl::queue queue;
  bool        profiling;
};

static sycl_runtime make_runtime() {
  try {
    const sycl::queue queue{sycl::property::queue::enable_profiling{}};
    const bool        profiling =
        queue.has_property<sycl::property::queue::enable_profiling>();
    return {queue, profiling};
  } catch (const std::exception &) {
    return {sycl::queue{}, false};
  }
}

enum class implementation : std::uint8_t {
  raw,
  glump
};
enum class timing_mode : std::uint8_t {
  end_to_end,
  kernel_only
};

template <timing_mode Mode, typename Submit>
static void
measure(benchmark::State &state, const sycl_runtime &runtime, Submit &submit) {
  if constexpr (Mode == timing_mode::kernel_only) {
    if (!runtime.profiling) {
      state.SkipWithError(
          "kernel profiling is not supported by this SYCL backend");
      return;
    }
  }

  for (auto _ : state) {
    sycl::event event = submit();
    event.wait_and_throw();

    if constexpr (Mode == timing_mode::kernel_only) {
      const auto start =
          event
              .get_profiling_info<sycl::info::event_profiling::command_start>();
      const auto end =
          event.get_profiling_info<sycl::info::event_profiling::command_end>();
      state.SetIterationTime(static_cast<double>(end - start) * 1e-9);
    }
  }
}

template <implementation Impl, timing_mode Mode>
static void run_fill_1d(benchmark::State &state) {
  const auto count   = static_cast<std::size_t>(state.range(0));
  const auto range   = sycl::range<1>{count};
  auto       runtime = make_runtime();

  if constexpr (Impl == implementation::raw) {
    sycl::buffer<int, 1> output{range};
    auto                 submit = [&]() -> sycl::event {
      return runtime.queue.submit([&](sycl::handler &handler) {
        const sycl::accessor<int, 1, sycl::access::mode::read_write> accessor(
            output, handler);
        handler.parallel_for(
            range, [=](sycl::id<1> index) { accessor[index] = fill_value; });
      });
    };

    submit().wait_and_throw();
    {
      const sycl::host_accessor<int, 1, sycl::access::mode::read> accessor(
          output);
      const int *data = accessor.get_pointer();
      if (!std::all_of(data, data + count, [](const int value) {
            return value == fill_value;
          })) {
        state.SkipWithError("raw SYCL fill produced an incorrect result");
        return;
      }
    }

    measure<Mode>(state, runtime, submit);
  } else {
    glump::executor_sycl executor{runtime.queue};
    auto output = glump::make_buffer<int>(executor, glump::extent<1>{count});
    auto submit = [&]() -> sycl::event {
      return glump::execute(executor, [&](auto &execution) {
        glump::fill(execution, output, fill_value);
      });
    };

    submit().wait_and_throw();
    std::vector<int> actual(count);
    glump::copy_into(glump::host, std::as_const(output), actual.data());
    if (!std::all_of(actual.begin(), actual.end(), [](const int value) {
          return value == fill_value;
        })) {
      state.SkipWithError("Glump SYCL fill produced an incorrect result");
      return;
    }

    measure<Mode>(state, runtime, submit);
  }

  state.SetBytesProcessed(static_cast<int64_t>(count) *
                          static_cast<int64_t>(sizeof(int)) *
                          state.iterations());
}

template <std::size_t Dim, implementation Impl, timing_mode Mode>
static void run_transform(benchmark::State         &state,
                          const glump::extent<Dim> &extents,
                          const std::size_t         count) {
  const auto       input = make_input(count);
  std::vector<int> expected(count);
  for (std::size_t index = 0; index < count; ++index) {
    expected[index] = input[index] + 1;
  }

  auto runtime = make_runtime();

  if constexpr (Impl == implementation::raw) {
    const auto             range = make_range(extents);
    sycl::buffer<int, Dim> input_buffer{range};
    sycl::buffer<int, Dim> output_buffer{range};
    {
      const sycl::host_accessor<int, Dim, sycl::access::mode::read_write>
          accessor(input_buffer);
      std::copy(input.begin(), input.end(), accessor.get_pointer());
    }

    auto submit = [&]() -> sycl::event {
      return runtime.queue.submit([&](sycl::handler &handler) {
        const sycl::accessor<int, Dim, sycl::access::mode::read> input_accessor(
            input_buffer, handler);
        const sycl::accessor<int, Dim, sycl::access::mode::read_write>
            output_accessor(output_buffer, handler);
        handler.parallel_for(range, [=](sycl::id<Dim> index) {
          output_accessor[index] = input_accessor[index] + 1;
        });
      });
    };

    submit().wait_and_throw();
    {
      const sycl::host_accessor<int, Dim, sycl::access::mode::read> accessor(
          output_buffer);
      const int *data = accessor.get_pointer();
      if (!std::equal(data, data + count, expected.begin())) {
        state.SkipWithError("raw SYCL transform produced an incorrect result");
        return;
      }
    }

    measure<Mode>(state, runtime, submit);
  } else {
    glump::executor_sycl executor{runtime.queue};
    auto input_buffer  = glump::make_buffer<int>(executor, extents);
    auto output_buffer = glump::make_buffer<int>(executor, extents);
    glump::copy_from(glump::host, input_buffer, input.data());

    auto submit = [&]() -> sycl::event {
      return glump::execute(executor, [&](auto &execution) {
        const auto input_view =
            glump::view(execution, std::as_const(input_buffer));
        auto output_view = glump::view(execution, output_buffer);
        glump::parallel_for(
            execution, extents, [=](const glump::pos<Dim> &index) {
              output_view.at(index) = input_view.at(index) + 1;
            });
      });
    };

    submit().wait_and_throw();
    std::vector<int> actual(count);
    glump::copy_into(glump::host, std::as_const(output_buffer), actual.data());
    if (actual != expected) {
      state.SkipWithError("Glump SYCL transform produced an incorrect result");
      return;
    }

    measure<Mode>(state, runtime, submit);
  }

  state.SetBytesProcessed(static_cast<int64_t>(count) *
                          static_cast<int64_t>(2 * sizeof(int)) *
                          state.iterations());
}

template <bool Minimum, implementation Impl, timing_mode Mode>
static void run_reduce_1d(benchmark::State &state) {
  const auto count    = static_cast<std::size_t>(state.range(0));
  const auto input    = make_input(count);
  int        expected = input[0];
  for (std::size_t index = 1; index < count; ++index) {
    if constexpr (Minimum) {
      if (input[index] < expected) {
        expected = input[index];
      }
    } else {
      if (expected < input[index]) {
        expected = input[index];
      }
    }
  }

  auto runtime = make_runtime();

  if constexpr (Impl == implementation::raw) {
    const auto           range = sycl::range<1>{count};
    sycl::buffer<int, 1> input_buffer{range};
    sycl::buffer<int, 1> result_buffer{sycl::range<1>{1}};
    {
      const sycl::host_accessor<int, 1, sycl::access::mode::read_write>
          accessor(input_buffer);
      std::copy(input.begin(), input.end(), accessor.get_pointer());
    }

    auto submit = [&]() -> sycl::event {
      return runtime.queue.submit([&](sycl::handler &handler) {
        const sycl::accessor<int, 1, sycl::access::mode::read> input_accessor(
            input_buffer, handler);
        const sycl::accessor<int, 1, sycl::access::mode::read_write>
                   result_accessor(result_buffer, handler);
        const auto properties = sycl::property_list{
            sycl::property::reduction::initialize_to_identity{}};
        if constexpr (Minimum) {
          auto reduction = sycl::reduction(result_accessor,
                                           std::numeric_limits<int>::max(),
                                           sycl::minimum<>{},
                                           properties);
          handler.parallel_for(
              range,
              reduction,
              [input_accessor](sycl::id<1> index, auto &reducer) {
                reducer.combine(input_accessor[index]);
              });
        } else {
          auto reduction = sycl::reduction(result_accessor,
                                           std::numeric_limits<int>::lowest(),
                                           sycl::maximum<>{},
                                           properties);
          handler.parallel_for(
              range,
              reduction,
              [input_accessor](sycl::id<1> index, auto &reducer) {
                reducer.combine(input_accessor[index]);
              });
        }
      });
    };

    submit().wait_and_throw();
    int actual{};
    {
      const sycl::host_accessor<int, 1, sycl::access::mode::read> accessor(
          result_buffer);
      actual = accessor[0];
    }
    if (actual != expected) {
      state.SkipWithError("raw SYCL reduction produced an incorrect result");
      return;
    }

    measure<Mode>(state, runtime, submit);
  } else {
    glump::executor_sycl executor{runtime.queue};
    auto                 input_buffer =
        glump::make_buffer<int>(executor, glump::extent<1>{count});
    glump::copy_from(glump::host, input_buffer, input);
    auto result_buffer = glump::make_buffer<int>(executor, glump::extent<1>{1});

    auto submit = [&]() -> sycl::event {
      return glump::execute(executor, [&](auto &execution) {
        if constexpr (Minimum) {
          glump::min_value(
              execution, std::as_const(input_buffer), result_buffer);
        } else {
          glump::max_value(
              execution, std::as_const(input_buffer), result_buffer);
        }
      });
    };

    submit().wait_and_throw();
    int actual{};
    glump::copy_into(glump::host, std::as_const(result_buffer), &actual);
    if (actual != expected) {
      state.SkipWithError("Glump SYCL reduction produced an incorrect result");
      return;
    }

    measure<Mode>(state, runtime, submit);
  }

  state.SetBytesProcessed(static_cast<int64_t>(count) *
                          static_cast<int64_t>(sizeof(int)) *
                          state.iterations());
}

// 1D fill wrappers

static void sycl_fill_1d_glump_e2e(benchmark::State &state) {
  run_fill_1d<implementation::glump, timing_mode::end_to_end>(state);
}

static void sycl_fill_1d_raw_e2e(benchmark::State &state) {
  run_fill_1d<implementation::raw, timing_mode::end_to_end>(state);
}

static void sycl_fill_1d_glump_kernel(benchmark::State &state) {
  run_fill_1d<implementation::glump, timing_mode::kernel_only>(state);
}

static void sycl_fill_1d_raw_kernel(benchmark::State &state) {
  run_fill_1d<implementation::raw, timing_mode::kernel_only>(state);
}

// 1D transform wrappers

static void sycl_transform_1d_glump_e2e(benchmark::State &state) {
  const auto count = static_cast<std::size_t>(state.range(0));
  run_transform<1, implementation::glump, timing_mode::end_to_end>(
      state, glump::extent<1>{count}, count);
}

static void sycl_transform_1d_raw_e2e(benchmark::State &state) {
  const auto count = static_cast<std::size_t>(state.range(0));
  run_transform<1, implementation::raw, timing_mode::end_to_end>(
      state, glump::extent<1>{count}, count);
}

static void sycl_transform_1d_glump_kernel(benchmark::State &state) {
  const auto count = static_cast<std::size_t>(state.range(0));
  run_transform<1, implementation::glump, timing_mode::kernel_only>(
      state, glump::extent<1>{count}, count);
}

static void sycl_transform_1d_raw_kernel(benchmark::State &state) {
  const auto count = static_cast<std::size_t>(state.range(0));
  run_transform<1, implementation::raw, timing_mode::kernel_only>(
      state, glump::extent<1>{count}, count);
}

// 1D reduction wrappers

static void sycl_reduce_min_1d_glump_e2e(benchmark::State &state) {
  run_reduce_1d<true, implementation::glump, timing_mode::end_to_end>(state);
}

static void sycl_reduce_min_1d_raw_e2e(benchmark::State &state) {
  run_reduce_1d<true, implementation::raw, timing_mode::end_to_end>(state);
}

static void sycl_reduce_min_1d_glump_kernel(benchmark::State &state) {
  run_reduce_1d<true, implementation::glump, timing_mode::kernel_only>(state);
}

static void sycl_reduce_min_1d_raw_kernel(benchmark::State &state) {
  run_reduce_1d<true, implementation::raw, timing_mode::kernel_only>(state);
}

static void sycl_reduce_max_1d_glump_e2e(benchmark::State &state) {
  run_reduce_1d<false, implementation::glump, timing_mode::end_to_end>(state);
}

static void sycl_reduce_max_1d_raw_e2e(benchmark::State &state) {
  run_reduce_1d<false, implementation::raw, timing_mode::end_to_end>(state);
}

static void sycl_reduce_max_1d_glump_kernel(benchmark::State &state) {
  run_reduce_1d<false, implementation::glump, timing_mode::kernel_only>(state);
}

static void sycl_reduce_max_1d_raw_kernel(benchmark::State &state) {
  run_reduce_1d<false, implementation::raw, timing_mode::kernel_only>(state);
}

// 2D transform wrappers

static void sycl_transform_2d_glump_e2e(benchmark::State &state) {
  const auto side  = static_cast<std::size_t>(state.range(0));
  const auto count = side * side;
  run_transform<2, implementation::glump, timing_mode::end_to_end>(
      state, glump::extent<2>{side, side}, count);
}

static void sycl_transform_2d_raw_e2e(benchmark::State &state) {
  const auto side  = static_cast<std::size_t>(state.range(0));
  const auto count = side * side;
  run_transform<2, implementation::raw, timing_mode::end_to_end>(
      state, glump::extent<2>{side, side}, count);
}

static void sycl_transform_2d_glump_kernel(benchmark::State &state) {
  const auto side  = static_cast<std::size_t>(state.range(0));
  const auto count = side * side;
  run_transform<2, implementation::glump, timing_mode::kernel_only>(
      state, glump::extent<2>{side, side}, count);
}

static void sycl_transform_2d_raw_kernel(benchmark::State &state) {
  const auto side  = static_cast<std::size_t>(state.range(0));
  const auto count = side * side;
  run_transform<2, implementation::raw, timing_mode::kernel_only>(
      state, glump::extent<2>{side, side}, count);
}

BENCHMARK(sycl_fill_1d_glump_e2e)
    ->UseRealTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_fill_1d_raw_e2e)
    ->UseRealTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_fill_1d_glump_kernel)
    ->UseManualTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_fill_1d_raw_kernel)
    ->UseManualTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);

BENCHMARK(sycl_transform_1d_glump_e2e)
    ->UseRealTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_transform_1d_raw_e2e)
    ->UseRealTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_transform_1d_glump_kernel)
    ->UseManualTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_transform_1d_raw_kernel)
    ->UseManualTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);

BENCHMARK(sycl_reduce_min_1d_glump_e2e)
    ->UseRealTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_reduce_min_1d_raw_e2e)
    ->UseRealTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_reduce_min_1d_glump_kernel)
    ->UseManualTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_reduce_min_1d_raw_kernel)
    ->UseManualTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);

BENCHMARK(sycl_reduce_max_1d_glump_e2e)
    ->UseRealTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_reduce_max_1d_raw_e2e)
    ->UseRealTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_reduce_max_1d_glump_kernel)
    ->UseManualTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(sycl_reduce_max_1d_raw_kernel)
    ->UseManualTime()
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);

BENCHMARK(sycl_transform_2d_glump_e2e)
    ->UseRealTime()
    ->RangeMultiplier(4)
    ->Range(16, 1024);
BENCHMARK(sycl_transform_2d_raw_e2e)
    ->UseRealTime()
    ->RangeMultiplier(4)
    ->Range(16, 1024);
BENCHMARK(sycl_transform_2d_glump_kernel)
    ->UseManualTime()
    ->RangeMultiplier(4)
    ->Range(16, 1024);
BENCHMARK(sycl_transform_2d_raw_kernel)
    ->UseManualTime()
    ->RangeMultiplier(4)
    ->Range(16, 1024);
