// SPDX-License-Identifier: Apache-2.0

#include <glump/glump.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using glump::host;
using glump::host_storage;

TEST(HostMakeBuffer, HostDefault) {
  const auto buffer = glump::make_buffer<double>(std::array{2, 3});

  using buffer_type = std::remove_const_t<decltype(buffer)>;
  static_assert(
      std::is_same_v<buffer_type, glump::data_buffer<double, 2, host_storage>>);
  static_assert(buffer_type::dimension == 2);
  static_assert(std::is_same_v<buffer_type::value_type, double>);

  EXPECT_EQ(glump::size(buffer), 6);
  EXPECT_FALSE(glump::empty(buffer));
  EXPECT_EQ(glump::extents(buffer), (glump::extent<2>{2, 3}));

  const auto &const_buffer = buffer;
  EXPECT_EQ(glump::extents(const_buffer), (glump::extent<2>{2, 3}));
}

TEST(HostMakeBuffer, EmptyAndDimensions) {
  const auto buffer = glump::make_buffer<float>(std::array{4});
  EXPECT_EQ(glump::size(buffer), 4);
  EXPECT_FALSE(glump::empty(buffer));

  const auto empty = glump::make_buffer<float>(std::array{0, 5});
  EXPECT_EQ(glump::size(empty), 0);
  EXPECT_TRUE(glump::empty(empty));
}

TEST(HostMakeBuffer, AcceptsGlumpExtents) {
  const glump::extent<2> bounds{2, 3};
  auto                   buffer = glump::make_buffer<int>(bounds);
  EXPECT_EQ(glump::extents(buffer), bounds);
  EXPECT_EQ(glump::host_view(host, buffer).get_extents(), bounds);

  const auto index = std::array{1, 2};
  EXPECT_EQ(glump::host_view(host, buffer).at(glump::pos<2>{index}), 0);
}

TEST(HostMakeBuffer, ExplicitHostStorageWithInitialValues) {
  auto buffer = glump::make_buffer<double, host_storage>(
      std::array{2}, std::vector<double>{3.0, 4.0});

  EXPECT_EQ(glump::size(buffer), 2);
  EXPECT_EQ(glump::host_view(host, buffer).at(0), 3.0);
  EXPECT_EQ(glump::host_view(host, buffer).at(1), 4.0);
}

TEST(HostBuffer, MoveOnlyAndMovedFromIsEmpty) {
  static_assert(!std::is_copy_constructible_v<glump::data_buffer<double, 1>>);
  static_assert(!std::is_copy_assignable_v<glump::data_buffer<double, 1>>);
  static_assert(std::is_move_constructible_v<glump::data_buffer<double, 1>>);
  static_assert(std::is_move_assignable_v<glump::data_buffer<double, 1>>);

  auto source = glump::make_buffer<double>(std::array{3});
  glump::fill(host, source, 7.0);

  auto moved = std::move(source);
  EXPECT_TRUE(glump::empty(source)); // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(glump::size(source), 0);
  EXPECT_EQ(glump::size(moved), 3);
  EXPECT_EQ(glump::host_view(host, moved).at(2), 7.0);

  auto assigned = glump::make_buffer<double>(std::array{2});
  assigned      = std::move(moved);
  EXPECT_TRUE(glump::empty(moved)); // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(glump::size(assigned), 3);
  EXPECT_EQ(glump::host_view(host, assigned).at(1), 7.0);
}

TEST(HostAccess, ViewConstness) {
  auto buffer = glump::make_buffer<double>(std::array{2});
  glump::fill(host, buffer, 1.5);

  const auto view = glump::host_view(host, buffer);
  static_assert(std::is_same_v<decltype(view.at(0)), double &>);
  view.at(0) = 2.5;
  EXPECT_EQ(view.at(0), 2.5);

  const auto &const_buffer = buffer;
  const auto  const_view   = glump::host_view(host, const_buffer);
  static_assert(std::is_same_v<decltype(const_view.at(0)), const double &>);
  EXPECT_EQ(const_view.at(0), 2.5);
}

TEST(HostAccess, FillClearCopyAndForEach) {
  auto buffer = glump::make_buffer<int>(std::array{2, 2});

  glump::fill(host, buffer, 5);
  EXPECT_EQ(glump::host_view(host, buffer).at(1, 1), 5);

  std::array<int, 4> out{};
  glump::copy_into(host, buffer, out.data());
  EXPECT_EQ(out, (std::array<int, 4>{5, 5, 5, 5}));

  const std::array<int, 4> in{1, 2, 3, 4};
  glump::copy_from(host, buffer, in.data());
  for (std::size_t flat = 0; flat < 4; ++flat) {
    const auto index = glump::pos<2>{flat / 2, flat % 2};
    EXPECT_EQ(glump::host_view(host, buffer).at(index), in[flat]);
  }

  int sum = 0;
  glump::host_view(host, buffer)
      .for_each(
          [&](const glump::pos<2> &, const int &element) { sum += element; });
  EXPECT_EQ(sum, 10);

  glump::clear(host, buffer);
  EXPECT_EQ(glump::host_view(host, buffer).at(0, 0), 0);
  EXPECT_EQ(glump::host_view(host, buffer).at(1, 1), 0);
}

TEST(HostCopy, ContiguousRangeOverloads) {
  auto                   buffer = glump::make_buffer<int>(std::array{2, 2});
  const std::vector<int> input{1, 2, 3, 4};

  glump::copy_from(host, buffer, input);

  std::vector<int> output(input.size());
  glump::copy_into(host, buffer, output);
  EXPECT_EQ(output, input);

  std::array<int, 4> array_output{};
  glump::copy_into(host, buffer, array_output);
  EXPECT_EQ(array_output, (std::array<int, 4>{1, 2, 3, 4}));

  const std::array<int, 4> array_input{-1, -2, -3, -4};
  glump::copy_from(host, buffer, array_input);
  glump::copy_into(host, buffer, output);
  EXPECT_EQ(output, (std::vector<int>{-1, -2, -3, -4}));
}

TEST(HostCopy, BufferToBufferAndClone) {
  auto source = glump::make_buffer<int>(std::array{2, 2});
  auto target = glump::make_buffer<int>(std::array{2, 2});
  glump::fill(host, target, 0);

  const std::vector<int> input{4, 8, 15, 16};
  glump::copy_from(host, source, input);
  glump::copy(host, target, source);
  glump::copy(host, target, target); // Self-copy is a no-op.

  std::vector<int> output(input.size());
  glump::copy_into(host, target, output);
  EXPECT_EQ(output, input);

  auto copy = glump::clone(host, source);
  glump::clear(host, source);
  glump::copy_into(host, copy, output);
  EXPECT_EQ(output, input);
}

TEST(HostReduce, MinValue) {
  auto                   buffer = glump::make_buffer<int>(std::array{2, 2});
  const std::vector<int> input{5, -2, 9, 7};
  glump::copy_from(host, buffer, input);

  const auto &const_buffer = buffer;
  EXPECT_EQ(glump::min_value(host, const_buffer), -2);

  glump::executor_cpu executor{};
  auto                result = glump::make_buffer<int>(std::array{1});
  glump::execute(executor, [&](auto &execution) {
    glump::min_value(execution, const_buffer, result);
  });
  glump::wait(executor);
  EXPECT_EQ(glump::host_view(host, result).at(0), -2);
}

TEST(HostReduce, MaxValue) {
  auto                   buffer = glump::make_buffer<int>(std::array{2, 2});
  const std::vector<int> input{5, -2, 9, 7};
  glump::copy_from(host, buffer, input);

  const auto &const_buffer = buffer;
  EXPECT_EQ(glump::max_value(host, const_buffer), 9);

  glump::executor_cpu executor{};
  auto                result = glump::make_buffer<int>(std::array{1});
  glump::execute(executor, [&](auto &execution) {
    glump::max_value(execution, const_buffer, result);
  });
  glump::wait(executor);
  EXPECT_EQ(glump::host_view(host, result).at(0), 9);
}

} // namespace
