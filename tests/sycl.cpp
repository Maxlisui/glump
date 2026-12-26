// SPDX-License-Identifier: Apache-2.0

#include <glump/glump.hpp>
#include <glump/sycl/sycl.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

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

TEST_F(SyclExecutorTest, HostRangeCopyBufferCopyCloneAndMinValue) {
  auto buffer = glump::make_buffer<int>(executor, std::array{2, 2});
  const std::vector<int> input{5, -2, 9, 7};
  glump::copy_from(host, buffer, input);

  std::vector<int> output(input.size());
  glump::copy_into(host, std::as_const(buffer), output);
  EXPECT_EQ(output, input);

  auto target = glump::make_buffer<int>(executor, std::array{2, 2});
  glump::copy(host, target, std::as_const(buffer));
  std::fill(output.begin(), output.end(), 0);
  glump::copy_into(host, std::as_const(target), output);
  EXPECT_EQ(output, input);

  auto copy = glump::clone(host, std::as_const(buffer));
  glump::clear(host, buffer);
  glump::copy_into(host, std::as_const(copy), output);
  EXPECT_EQ(output, input);

  EXPECT_EQ(glump::min_value(host, std::as_const(copy)), -2);
}

TEST_F(SyclExecutorTest, ScopedRangeCopyBufferCopyAndMinValue) {
  auto input  = glump::make_buffer<int>(executor, std::array{2, 2});
  auto copied = glump::make_buffer<int>(executor, std::array{2, 2});
  auto result = glump::make_buffer<int>(executor, std::array{1});
  const std::vector<int> values{5, -2, 9, 7};
  std::vector<int>       output(values.size());

  glump::execute(executor, [&](auto &execution) {
    glump::copy_from(execution, input, values);
  });
  glump::wait(executor);

  auto dependency = glump::execute(executor, [&](auto &execution) {
    glump::copy(execution, copied, std::as_const(input));
  });
  glump::wait(dependency);

  dependency = glump::execute(executor, [&](auto &execution) {
    glump::copy_into(execution, std::as_const(copied), output);
  });
  glump::wait(dependency);
  EXPECT_EQ(output, values);

  dependency = glump::execute(executor, [&](auto &execution) {
    glump::min_value(execution, std::as_const(copied), result);
  });
  glump::wait(dependency);

  std::array<int, 1> minimum{};
  glump::copy_into(host, std::as_const(result), minimum);
  EXPECT_EQ(minimum[0], -2);
}

TEST_F(SyclExecutorTest, MinValueFloatingPointInfinity) {
  auto         input    = glump::make_buffer<double>(executor, std::array{2});
  auto         result   = glump::make_buffer<double>(executor, std::array{1});
  const double infinity = std::numeric_limits<double>::infinity();
  const std::vector<double> values{infinity, infinity};
  glump::copy_from(host, input, values);

  EXPECT_EQ(glump::min_value(host, std::as_const(input)), infinity);

  auto dependency = glump::execute(executor, [&](auto &execution) {
    glump::min_value(execution, std::as_const(input), result);
  });
  glump::wait(dependency);

  EXPECT_EQ(glump::min_value(host, std::as_const(result)), infinity);
}

TEST_F(SyclExecutorTest, MaxValue) {
  auto input  = glump::make_buffer<int>(executor, std::array{2, 2});
  auto result = glump::make_buffer<int>(executor, std::array{1});
  const std::vector<int> values{5, -2, 9, 7};
  glump::copy_from(host, input, values);

  EXPECT_EQ(glump::max_value(host, std::as_const(input)), 9);

  auto dependency = glump::execute(executor, [&](auto &execution) {
    glump::max_value(execution, std::as_const(input), result);
  });
  glump::wait(dependency);
  EXPECT_EQ(glump::max_value(host, std::as_const(result)), 9);
}

TEST_F(SyclExecutorTest, MaxValueFloatingPointNegativeInfinity) {
  auto         input  = glump::make_buffer<double>(executor, std::array{2});
  auto         result = glump::make_buffer<double>(executor, std::array{1});
  const double negative_infinity = -std::numeric_limits<double>::infinity();
  const std::vector<double> values{negative_infinity, negative_infinity};
  glump::copy_from(host, input, values);

  EXPECT_EQ(glump::max_value(host, std::as_const(input)), negative_infinity);

  auto dependency = glump::execute(executor, [&](auto &execution) {
    glump::max_value(execution, std::as_const(input), result);
  });
  glump::wait(dependency);

  EXPECT_EQ(glump::max_value(host, std::as_const(result)), negative_infinity);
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

struct SyclUsmTest : ::testing::Test {
  glump::executor_sycl executor{
      sycl::queue{sycl::property_list{sycl::property::queue::in_order{}}}};
};

TEST_F(SyclUsmTest, StorageCapabilitiesAndFactories) {
  static_assert(glump::sycl_usm_host_storage::host_accessible);
  static_assert(!glump::sycl_usm_host_storage::device_accessible);
  static_assert(glump::sycl_usm_shared_storage::host_accessible);
  static_assert(glump::sycl_usm_shared_storage::device_accessible);
  static_assert(!glump::sycl_usm_device_storage::host_accessible);
  static_assert(glump::sycl_usm_device_storage::device_accessible);

  auto host_buffer = glump::make_host_usm_buffer<int>(executor, std::array{2});
  auto shared_buffer =
      glump::make_shared_usm_buffer<int>(executor, std::array{2, 2});
  auto device_buffer =
      glump::make_device_usm_buffer<double>(executor, std::array{3});

  static_assert(
      std::is_same_v<std::remove_const_t<decltype(host_buffer)>,
                     glump::data_buffer<int, 1, glump::sycl_usm_host_storage>>);
  static_assert(std::is_same_v<
                std::remove_const_t<decltype(shared_buffer)>,
                glump::data_buffer<int, 2, glump::sycl_usm_shared_storage>>);
  static_assert(std::is_same_v<
                std::remove_const_t<decltype(device_buffer)>,
                glump::data_buffer<double, 1, glump::sycl_usm_device_storage>>);

  EXPECT_EQ(glump::size(host_buffer), 2);
  EXPECT_EQ(glump::size(shared_buffer), 4);
  EXPECT_EQ(glump::size(device_buffer), 3);
}

TEST_F(SyclUsmTest, HostUsmBufferOperations) {
  auto buffer = glump::make_host_usm_buffer<int>(executor, std::array{2, 2});

  EXPECT_EQ(glump::host_view(host, buffer).at(0, 0), 0);
  glump::fill(host, buffer, 5);
  EXPECT_EQ(glump::host_view(host, buffer).at(1, 1), 5);

  const std::vector<int> input{1, 2, 3, 4};
  glump::copy_from(host, buffer, input);
  std::vector<int> output(input.size());
  glump::copy_into(host, std::as_const(buffer), output);
  EXPECT_EQ(output, input);

  auto target = glump::make_host_usm_buffer<int>(executor, std::array{2, 2});
  glump::copy(host, target, std::as_const(buffer));
  glump::copy_into(host, std::as_const(target), output);
  EXPECT_EQ(output, input);

  auto clone = glump::clone(host, std::as_const(buffer));
  glump::clear(host, buffer);
  glump::copy_into(host, std::as_const(clone), output);
  EXPECT_EQ(output, input);
  EXPECT_EQ(glump::min_value(host, std::as_const(clone)), 1);
  EXPECT_EQ(glump::max_value(host, std::as_const(clone)), 4);
}

TEST_F(SyclUsmTest, SharedUsmHostAndScopedAccess) {
  auto buffer =
      glump::make_shared_usm_buffer<double>(executor, std::array{2, 2});
  glump::fill(host, buffer, 1.0);

  glump::execute(executor, [&](auto &execution) {
    const auto view = glump::view(execution, buffer);
    glump::parallel_for(
        execution, glump::extents(buffer), [view](const glump::pos<2> &index) {
          view.at(index) += 2.0;
        });
  });
  // Creating a host view synchronizes with previously submitted work.
  EXPECT_EQ(glump::host_view(host, buffer).at(0, 0), 3.0);

  const std::vector<double> values{5.0, -2.0, 9.0, 7.0};
  glump::execute(executor, [&](auto &execution) {
    glump::copy_from(execution, buffer, values.data());
  });
  glump::wait(executor);

  std::array<double, 4> output{};
  glump::copy_into(host, std::as_const(buffer), output.data());
  EXPECT_EQ(output, (std::array<double, 4>{5.0, -2.0, 9.0, 7.0}));

  auto target =
      glump::make_shared_usm_buffer<double>(executor, std::array{2, 2});
  glump::execute(executor, [&](auto &execution) {
    glump::copy(execution, target, std::as_const(buffer));
  });
  glump::wait(executor);
  glump::copy_into(host, std::as_const(target), output.data());
  EXPECT_EQ(output, (std::array<double, 4>{5.0, -2.0, 9.0, 7.0}));

  auto result = glump::make_shared_usm_buffer<double>(executor, std::array{1});
  glump::execute(executor, [&](auto &execution) {
    glump::min_value(execution, std::as_const(target), result);
  });
  glump::wait(executor);
  EXPECT_EQ(glump::min_value(host, std::as_const(result)), -2.0);
  EXPECT_EQ(glump::max_value(host, std::as_const(target)), 9.0);

  auto clone = glump::clone(host, std::as_const(target));
  glump::fill(host, target, 0.0);
  glump::copy_into(host, std::as_const(clone), output.data());
  EXPECT_EQ(output, (std::array<double, 4>{5.0, -2.0, 9.0, 7.0}));

  // Host operations synchronize with outstanding shared-memory work.
  glump::execute(executor,
                 [&](auto &execution) { glump::fill(execution, target, 8.0); });
  glump::copy_into(host, std::as_const(target), output.data());
  EXPECT_EQ(output, (std::array<double, 4>{8.0, 8.0, 8.0, 8.0}));
}

TEST_F(SyclUsmTest, DeviceUsmOperationsAndBlockingHostAccess) {
  auto buffer = glump::make_device_usm_buffer<int>(executor, std::array{2, 2});

  std::array<int, 4> output{};
  glump::copy_into(host, std::as_const(buffer), output.data());
  EXPECT_EQ(output, (std::array<int, 4>{0, 0, 0, 0}));

  const std::vector<int> input{5, -2, 9, 7};
  glump::copy_from(host, buffer, input);
  glump::copy_into(host, std::as_const(buffer), output.data());
  EXPECT_EQ(output, (std::array<int, 4>{5, -2, 9, 7}));
  EXPECT_EQ(glump::min_value(host, std::as_const(buffer)), -2);
  EXPECT_EQ(glump::max_value(host, std::as_const(buffer)), 9);

  glump::fill(host, buffer, 3);
  glump::execute(executor, [&](auto &execution) {
    const auto view = glump::view(execution, buffer);
    glump::parallel_for(
        execution, glump::extents(buffer), [view](const glump::pos<2> &index) {
          view.at(index) += 1;
        });
  });
  glump::wait(executor);
  glump::copy_into(host, std::as_const(buffer), output.data());
  EXPECT_EQ(output, (std::array<int, 4>{4, 4, 4, 4}));

  auto target = glump::make_device_usm_buffer<int>(executor, std::array{2, 2});
  glump::execute(executor, [&](auto &execution) {
    glump::copy(execution, target, std::as_const(buffer));
  });
  glump::wait(executor);
  glump::copy_into(host, std::as_const(target), output.data());
  EXPECT_EQ(output, (std::array<int, 4>{4, 4, 4, 4}));

  auto result = glump::make_device_usm_buffer<int>(executor, std::array{1});
  glump::execute(executor, [&](auto &execution) {
    glump::max_value(execution, std::as_const(target), result);
  });
  glump::wait(executor);
  EXPECT_EQ(glump::max_value(host, std::as_const(result)), 4);

  auto clone = glump::clone(host, std::as_const(target));
  glump::fill(host, target, 0);
  glump::copy_into(host, std::as_const(clone), output.data());
  EXPECT_EQ(output, (std::array<int, 4>{4, 4, 4, 4}));

  auto destination =
      glump::make_device_usm_buffer<int>(executor, std::array{2, 2});
  glump::copy(host, destination, std::as_const(clone));
  glump::copy_into(host, std::as_const(destination), output.data());
  EXPECT_EQ(output, (std::array<int, 4>{4, 4, 4, 4}));
}

} // namespace
