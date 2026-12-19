// SPDX-License-Identifier: Apache-2.0

#include <glump/glump.hpp>

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using glump::host;
using glump::host_storage;

constexpr int fill_value = 42;

static std::vector<int> make_input(const std::size_t count) {
  std::vector<int> values(count);
  for (std::size_t index = 0; index < count; ++index) {
    values[index] = static_cast<int>(index % 17) - 8;
  }
  return values;
}

static void set_transfer_bytes(benchmark::State &state,
                               const int64_t     elements) {
  state.SetBytesProcessed(elements * static_cast<int64_t>(sizeof(int)) *
                          state.iterations());
}

// Construction

static void host_construct_glump(benchmark::State &state) {
  const auto count = static_cast<std::size_t>(state.range(0));
  for (auto _ : state) {
    auto buffer = glump::make_buffer<int>(glump::extent<1>{count});
    benchmark::DoNotOptimize(buffer);
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_construct_vector(benchmark::State &state) {
  const auto count = static_cast<std::size_t>(state.range(0));
  for (auto _ : state) {
    std::vector<int> buffer(count);
    benchmark::DoNotOptimize(buffer);
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_construct_raw(benchmark::State &state) {
  const auto          count = static_cast<std::size_t>(state.range(0));
  std::allocator<int> allocator;
  for (auto _ : state) {
    int *const buffer = allocator.allocate(count);
    std::fill_n(buffer, count, 0);
    benchmark::DoNotOptimize(buffer[0]);
    benchmark::ClobberMemory();
    allocator.deallocate(buffer, count);
  }
  set_transfer_bytes(state, state.range(0));
}

// Fill

static void host_fill_glump(benchmark::State &state) {
  const auto count  = static_cast<std::size_t>(state.range(0));
  auto       buffer = glump::make_buffer<int>(glump::extent<1>{count});
  for (auto _ : state) {
    glump::fill(host, buffer, fill_value);
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_fill_vector(benchmark::State &state) {
  const auto       count = static_cast<std::size_t>(state.range(0));
  std::vector<int> values(count);
  for (auto _ : state) {
    std::fill(values.begin(), values.end(), fill_value);
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_fill_raw(benchmark::State &state) {
  const auto          count = static_cast<std::size_t>(state.range(0));
  std::allocator<int> allocator;
  int *const          values = allocator.allocate(count);
  for (auto _ : state) {
    std::fill_n(values, count, fill_value);
    benchmark::ClobberMemory();
  }
  allocator.deallocate(values, count);
  set_transfer_bytes(state, state.range(0));
}

// Copy

static void host_copy_from_glump(benchmark::State &state) {
  const auto count  = static_cast<std::size_t>(state.range(0));
  const auto source = make_input(count);
  auto       buffer = glump::make_buffer<int>(glump::extent<1>{count});
  for (auto _ : state) {
    glump::copy_from(host, buffer, source.data());
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_copy_from_vector(benchmark::State &state) {
  const auto       count  = static_cast<std::size_t>(state.range(0));
  const auto       source = make_input(count);
  std::vector<int> destination(count);
  for (auto _ : state) {
    std::copy(source.begin(), source.end(), destination.begin());
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_copy_from_memcpy(benchmark::State &state) {
  const auto        count  = static_cast<std::size_t>(state.range(0));
  const auto        source = make_input(count);
  std::vector<int>  destination(count);
  const std::size_t bytes = count * sizeof(int);
  for (auto _ : state) {
    std::memcpy(destination.data(), source.data(), bytes);
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_copy_into_glump(benchmark::State &state) {
  const auto count  = static_cast<std::size_t>(state.range(0));
  const auto source = make_input(count);
  const auto buffer =
      glump::make_buffer<int, host_storage>(glump::extent<1>{count}, source);
  std::vector<int> destination(count);
  for (auto _ : state) {
    glump::copy_into(host, buffer, destination.data());
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_copy_into_vector(benchmark::State &state) {
  const auto       count  = static_cast<std::size_t>(state.range(0));
  const auto       source = make_input(count);
  std::vector<int> destination(count);
  for (auto _ : state) {
    std::copy(source.begin(), source.end(), destination.begin());
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_copy_into_memcpy(benchmark::State &state) {
  const auto        count  = static_cast<std::size_t>(state.range(0));
  const auto        source = make_input(count);
  std::vector<int>  destination(count);
  const std::size_t bytes = count * sizeof(int);
  for (auto _ : state) {
    std::memcpy(destination.data(), source.data(), bytes);
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

// 1D indexing

static void host_index_1d_glump_at(benchmark::State &state) {
  const auto count  = static_cast<std::size_t>(state.range(0));
  const auto source = make_input(count);
  auto       input =
      glump::make_buffer<int, host_storage>(glump::extent<1>{count}, source);
  auto       output      = glump::make_buffer<int>(glump::extent<1>{count});
  const auto input_view  = glump::host_view(host, input);
  auto       output_view = glump::host_view(host, output);
  for (auto _ : state) {
    for (std::size_t index = 0; index < count; ++index) {
      output_view.at(index) = input_view.at(index) + 1;
    }
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_index_1d_glump_for_each(benchmark::State &state) {
  const auto count  = static_cast<std::size_t>(state.range(0));
  const auto source = make_input(count);
  auto       input =
      glump::make_buffer<int, host_storage>(glump::extent<1>{count}, source);
  auto       output      = glump::make_buffer<int>(glump::extent<1>{count});
  const auto input_view  = glump::host_view(host, input);
  auto       output_view = glump::host_view(host, output);
  for (auto _ : state) {
    input_view.for_each(
        [&output_view](const glump::pos<1> &index, const int &value) {
          output_view.at(index) = value + 1;
        });
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_index_1d_vector(benchmark::State &state) {
  const auto       count = static_cast<std::size_t>(state.range(0));
  const auto       input = make_input(count);
  std::vector<int> output(count);
  for (auto _ : state) {
    for (std::size_t index = 0; index < count; ++index) {
      output[index] = input[index] + 1;
    }
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, state.range(0));
}

static void host_index_1d_raw(benchmark::State &state) {
  const auto          count = static_cast<std::size_t>(state.range(0));
  const auto          input = make_input(count);
  std::allocator<int> allocator;
  int *const          output_data = allocator.allocate(count);
  const int *const    input_data  = input.data();
  for (auto _ : state) {
    for (std::size_t index = 0; index < count; ++index) {
      output_data[index] = input_data[index] + 1;
    }
    benchmark::ClobberMemory();
  }
  allocator.deallocate(output_data, count);
  set_transfer_bytes(state, state.range(0));
}

// 2D indexing

static void host_index_2d_glump_rc(benchmark::State &state) {
  const auto rows   = static_cast<std::size_t>(state.range(0));
  const auto cols   = rows;
  const auto count  = rows * cols;
  const auto source = make_input(count);
  auto       input  = glump::make_buffer<int, host_storage>(
      glump::extent<2>{rows, cols}, source);
  auto       output     = glump::make_buffer<int>(glump::extent<2>{rows, cols});
  const auto input_view = glump::host_view(host, input);
  auto       output_view = glump::host_view(host, output);
  for (auto _ : state) {
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t col = 0; col < cols; ++col) {
        output_view.at(row, col) = input_view.at(row, col) + 1;
      }
    }
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, static_cast<int64_t>(count));
}

static void host_index_2d_glump_pos(benchmark::State &state) {
  const auto rows   = static_cast<std::size_t>(state.range(0));
  const auto cols   = rows;
  const auto count  = rows * cols;
  const auto source = make_input(count);
  auto       input  = glump::make_buffer<int, host_storage>(
      glump::extent<2>{rows, cols}, source);
  auto       output     = glump::make_buffer<int>(glump::extent<2>{rows, cols});
  const auto input_view = glump::host_view(host, input);
  auto       output_view = glump::host_view(host, output);
  for (auto _ : state) {
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t col = 0; col < cols; ++col) {
        const glump::pos<2> index{row, col};
        output_view.at(index) = input_view.at(index) + 1;
      }
    }
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, static_cast<int64_t>(count));
}

static void host_index_2d_glump_for_each(benchmark::State &state) {
  const auto rows   = static_cast<std::size_t>(state.range(0));
  const auto cols   = rows;
  const auto count  = rows * cols;
  const auto source = make_input(count);
  auto       input  = glump::make_buffer<int, host_storage>(
      glump::extent<2>{rows, cols}, source);
  auto       output     = glump::make_buffer<int>(glump::extent<2>{rows, cols});
  const auto input_view = glump::host_view(host, input);
  auto       output_view = glump::host_view(host, output);
  for (auto _ : state) {
    input_view.for_each(
        [&output_view](const glump::pos<2> &index, const int &value) {
          output_view.at(index) = value + 1;
        });
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, static_cast<int64_t>(count));
}

static void host_index_2d_vector(benchmark::State &state) {
  const auto       rows  = static_cast<std::size_t>(state.range(0));
  const auto       cols  = rows;
  const auto       count = rows * cols;
  const auto       input = make_input(count);
  std::vector<int> output(count);
  for (auto _ : state) {
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t col = 0; col < cols; ++col) {
        const std::size_t index = (row * cols) + col;
        output[index]           = input[index] + 1;
      }
    }
    benchmark::ClobberMemory();
  }
  set_transfer_bytes(state, static_cast<int64_t>(count));
}

static void host_index_2d_raw(benchmark::State &state) {
  const auto          rows  = static_cast<std::size_t>(state.range(0));
  const auto          cols  = rows;
  const auto          count = rows * cols;
  const auto          input = make_input(count);
  std::allocator<int> allocator;
  int *const          output_data = allocator.allocate(count);
  const int *const    input_data  = input.data();
  for (auto _ : state) {
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t col = 0; col < cols; ++col) {
        const std::size_t index = (row * cols) + col;
        output_data[index]      = input_data[index] + 1;
      }
    }
    benchmark::ClobberMemory();
  }
  allocator.deallocate(output_data, count);
  set_transfer_bytes(state, static_cast<int64_t>(count));
}

BENCHMARK(host_construct_glump)->RangeMultiplier(8)->Range(1 << 8, 1 << 20);
BENCHMARK(host_construct_vector)->RangeMultiplier(8)->Range(1 << 8, 1 << 20);
BENCHMARK(host_construct_raw)->RangeMultiplier(8)->Range(1 << 8, 1 << 20);

BENCHMARK(host_fill_glump)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);
BENCHMARK(host_fill_vector)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);
BENCHMARK(host_fill_raw)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);

BENCHMARK(host_copy_from_glump)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);
BENCHMARK(host_copy_from_vector)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);
BENCHMARK(host_copy_from_memcpy)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);

BENCHMARK(host_copy_into_glump)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);
BENCHMARK(host_copy_into_vector)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);
BENCHMARK(host_copy_into_memcpy)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);

BENCHMARK(host_index_1d_glump_at)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);
BENCHMARK(host_index_1d_glump_for_each)
    ->RangeMultiplier(8)
    ->Range(1 << 10, 1 << 22);
BENCHMARK(host_index_1d_vector)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);
BENCHMARK(host_index_1d_raw)->RangeMultiplier(8)->Range(1 << 10, 1 << 22);

BENCHMARK(host_index_2d_glump_rc)->RangeMultiplier(4)->Range(16, 1024);
BENCHMARK(host_index_2d_glump_pos)->RangeMultiplier(4)->Range(16, 1024);
BENCHMARK(host_index_2d_glump_for_each)->RangeMultiplier(4)->Range(16, 1024);
BENCHMARK(host_index_2d_vector)->RangeMultiplier(4)->Range(16, 1024);
BENCHMARK(host_index_2d_raw)->RangeMultiplier(4)->Range(16, 1024);
