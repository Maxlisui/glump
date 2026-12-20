// SPDX-License-Identifier: Apache-2.0

#include <glump/glump.hpp>

#include <gtest/gtest.h>

#include <array>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using glump::host;
using glump::host_storage;

TEST(CpuMakeBuffer, ExecutorSelectsStorage) {
  glump::executor_cpu executor;
  const auto buffer = glump::make_buffer<int>(executor, std::array{2, 2});

  static_assert(std::is_same_v<std::remove_const_t<decltype(buffer)>,
                               glump::data_buffer<int, 2, host_storage>>);
  EXPECT_EQ(glump::size(buffer), 4);

  const auto explicit_buffer =
      glump::make_buffer<int, host_storage>(executor, std::array{2});
  EXPECT_EQ(glump::size(explicit_buffer), 2);
}

TEST(CpuExecution, ExecuteScopeUsesExecutionTokenFirst) {
  glump::executor_cpu executor;
  auto                buffer = glump::make_buffer<double>(std::array{2, 2});

  auto dependency = glump::execute(executor, [&](auto &execution) {
    auto view = glump::view(execution, buffer);
    glump::fill(execution, buffer, 3.0);
    glump::parallel_for(
        execution, std::array{2, 2}, [&](const glump::pos<2> &index) {
          view.at(index) += 1.0;
        });
    glump::single_task(execution, [] {});
  });

  glump::wait(dependency);
  glump::wait(executor);
  EXPECT_EQ(glump::host_view(host, buffer).at(0, 0), 4.0);
  EXPECT_EQ(glump::host_view(host, buffer).at(1, 1), 4.0);
}

TEST(CpuExecution, CopyInsideExecutionScope) {
  glump::executor_cpu executor;
  auto                buffer = glump::make_buffer<int>(std::array{2, 2});
  std::array<int, 4>  data{10, 20, 30, 40};
  std::array<int, 4>  out{};

  glump::execute(executor, [&](auto &execution) {
    glump::copy_from(execution, buffer, data.data());
    glump::copy_into(execution, buffer, out.data());
  });

  EXPECT_EQ(out, data);
}

TEST(CpuExecution, ConstViewThroughScope) {
  glump::executor_cpu executor;
  auto                buffer = glump::make_buffer<int>(std::array{2});
  glump::fill(host, buffer, 9);
  const auto &const_buffer = buffer;

  glump::execute(executor, [&](auto &execution) {
    const auto const_view = glump::view(execution, const_buffer);
    static_assert(std::is_same_v<decltype(const_view.at(0)), const int &>);
    EXPECT_EQ(const_view.at(1), 9);
  });
}

TEST(CpuExecution, RangeAndBufferCopy) {
  glump::executor_cpu    executor;
  auto                   source = glump::make_buffer<int>(std::array{2, 2});
  auto                   target = glump::make_buffer<int>(std::array{2, 2});
  const std::vector<int> input{1, 2, 3, 4};
  std::vector<int>       output(input.size());

  glump::execute(executor, [&](auto &execution) {
    glump::copy_from(execution, source, input);
    glump::copy(execution, target, std::as_const(source));
    glump::copy_into(execution, std::as_const(target), output);
  });

  EXPECT_EQ(output, input);
}

TEST(CpuExecution, MinValue) {
  glump::executor_cpu executor;
  auto                input  = glump::make_buffer<double>(std::array{2, 2});
  auto                result = glump::make_buffer<double>(std::array{1});
  const std::vector<double> values{3.5, -1.25, 8.0, 2.0};
  glump::copy_from(host, input, values);

  auto dependency = glump::execute(executor, [&](auto &execution) {
    glump::min_value(execution, std::as_const(input), result);
  });
  glump::wait(dependency);

  EXPECT_EQ(glump::min_value(host, std::as_const(result)), -1.25);
}

TEST(CpuExecution, MaxValue) {
  glump::executor_cpu executor;
  auto                input  = glump::make_buffer<double>(std::array{2, 2});
  auto                result = glump::make_buffer<double>(std::array{1});
  const std::vector<double> values{3.5, -1.25, 8.0, 2.0};
  glump::copy_from(host, input, values);

  auto dependency = glump::execute(executor, [&](auto &execution) {
    glump::max_value(execution, std::as_const(input), result);
  });
  glump::wait(dependency);

  EXPECT_EQ(glump::max_value(host, std::as_const(result)), 8.0);
}

} // namespace
