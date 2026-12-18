// SPDX-License-Identifier: Apache-2.0

#include <glump/glump.hpp>

#include <gtest/gtest.h>

#include <sycl/sycl.hpp>

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace {

using glump::host;
using glump::sycl_storage;

struct SyclExecutorTest : ::testing::Test {
  glump::executor_sycl executor;
};

TEST_F(SyclExecutorTest, MakeBufferSelectsSyclStorage) {
  const auto buffer = glump::make_buffer<double>(executor, std::array{2, 2});

  static_assert(std::is_same_v<std::remove_const_t<decltype(buffer)>,
                               glump::data_buffer<double, 2, sycl_storage>>);
  EXPECT_EQ(glump::size(buffer), 4);
  EXPECT_FALSE(glump::empty(buffer));
}

TEST_F(SyclExecutorTest, HostOperationsAndConstViews) {
  auto buffer = glump::make_buffer<int>(executor, std::array{2, 2});

  glump::fill(host, buffer, 5);
  EXPECT_EQ(glump::host_view(host, buffer).at(1, 1), 5);

  const auto view = glump::host_view(host, buffer);
  static_assert(std::is_same_v<decltype(view.at(0, 0)), int &>);
  view.at(0, 0) = 7;
  EXPECT_EQ(view.at(0, 0), 7);

  const auto &const_buffer = buffer;
  const auto  const_view   = glump::host_view(host, const_buffer);
  static_assert(std::is_same_v<decltype(const_view.at(0, 0)), const int &>);
  EXPECT_EQ(const_view.at(0, 0), 7);

  std::array<int, 4> out{};
  glump::copy_into(host, const_buffer, out.data());
  EXPECT_EQ(out, (std::array<int, 4>{7, 5, 5, 5}));

  const std::array<int, 4> in{1, 2, 3, 4};
  glump::copy_from(host, buffer, in.data());
  for (std::size_t flat = 0; flat < 4; ++flat) {
    const auto index = glump::pos<2>{flat / 2, flat % 2};
    EXPECT_EQ(glump::host_view(host, buffer).at(index), in[flat]);
  }

  glump::clear(host, buffer);
  EXPECT_EQ(glump::host_view(host, buffer).at(0, 0), 0);
}

TEST_F(SyclExecutorTest, FillInExecutionScope) {
  auto buffer = glump::make_buffer<double>(executor, std::array{2, 2});

  auto dependency = glump::execute(
      executor, [&](auto &execution) { glump::fill(execution, buffer, 3.0); });
  glump::wait(dependency);

  EXPECT_EQ(glump::host_view(host, buffer).at(0, 0), 3.0);
  EXPECT_EQ(glump::host_view(host, buffer).at(1, 1), 3.0);
}

TEST_F(SyclExecutorTest, ParallelForViewAndWait) {
  auto buffer = glump::make_buffer<double>(executor, std::array{2, 2});
  glump::fill(host, buffer, 1.0);

  glump::execute(executor, [&](auto &execution) {
    const auto view = glump::view(execution, buffer);
    glump::parallel_for(
        execution, std::array{2, 2}, [view](const glump::pos<2> &index) {
          view.at(index) += 2.0;
        });
  });
  glump::wait(executor);

  EXPECT_EQ(glump::host_view(host, buffer).at(0, 0), 3.0);
  EXPECT_EQ(glump::host_view(host, buffer).at(1, 1), 3.0);
}

TEST_F(SyclExecutorTest, SingleTaskWritesThroughView) {
  auto buffer = glump::make_buffer<double>(executor, std::array{2, 2});

  auto dependency = glump::execute(executor, [&](auto &execution) {
    const auto view = glump::view(execution, buffer);
    glump::single_task(execution, [view] { view.at(1, 0) = 8.0; });
  });
  glump::wait(dependency);

  EXPECT_EQ(glump::host_view(host, buffer).at(1, 0), 8.0);
}

TEST_F(SyclExecutorTest, PosIndexingInKernel) {
  auto buffer = glump::make_buffer<int>(executor, std::array{2, 2});
  glump::fill(host, buffer, 0);

  glump::execute(executor, [&](auto &execution) {
    const auto view = glump::view(execution, buffer);
    glump::parallel_for(
        execution, glump::extents(buffer), [view](const glump::pos<2> &index) {
          view.at(index) = static_cast<int>((index[0] * 2) + index[1]);
        });
  });
  glump::wait(executor);

  const auto host_view = glump::host_view(host, std::as_const(buffer));
  EXPECT_EQ(host_view.at(0, 0), 0);
  EXPECT_EQ(host_view.at(0, 1), 1);
  EXPECT_EQ(host_view.at(1, 0), 2);
  EXPECT_EQ(host_view.at(1, 1), 3);
}

TEST_F(SyclExecutorTest, ConstViewThroughScope) {
  auto buffer = glump::make_buffer<int>(executor, std::array{2});
  glump::fill(host, buffer, 9);
  const auto &const_buffer = buffer;

  glump::execute(executor, [&](auto &execution) {
    const auto const_view = glump::view(execution, const_buffer);
    static_assert(std::is_same_v<decltype(const_view.at(0)), const int &>);
    glump::single_task(execution, [const_view] { (void)const_view.at(0); });
  });
  glump::wait(executor);

  EXPECT_EQ(glump::host_view(host, const_buffer).at(1), 9);
}

TEST_F(SyclExecutorTest, CopyFromAndIntoInExecutionScope) {
  auto buffer = glump::make_buffer<double>(executor, std::array{2, 2});
  const std::array<double, 4> input{1.0, 2.0, 3.0, 4.0};
  std::array<double, 4>       output{};

  glump::execute(executor, [&](auto &execution) {
    glump::copy_from(execution, buffer, input.data());
  });
  glump::wait(executor);

  glump::execute(executor, [&](auto &execution) {
    glump::copy_into(execution, std::as_const(buffer), output.data());
  });
  glump::wait(executor);

  EXPECT_EQ(output, input);
}

TEST_F(SyclExecutorTest, MoveOnlyBuffer) {
  static_assert(!std::is_copy_constructible_v<
                glump::data_buffer<double, 1, sycl_storage>>);
  static_assert(
      !std::is_copy_assignable_v<glump::data_buffer<double, 1, sycl_storage>>);
  static_assert(std::is_move_constructible_v<
                glump::data_buffer<double, 1, sycl_storage>>);
  static_assert(
      std::is_move_assignable_v<glump::data_buffer<double, 1, sycl_storage>>);

  auto buffer = glump::make_buffer<int>(executor, std::array{2});
  glump::fill(host, buffer, 4);

  auto moved = std::move(buffer);
  EXPECT_TRUE(glump::empty(buffer)); // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(glump::size(moved), 2);
  EXPECT_EQ(glump::host_view(host, moved).at(1), 4);
}

} // namespace
