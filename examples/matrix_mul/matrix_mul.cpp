// SPDX-License-Identifier: Apache-2.0

#include <glump/glump.hpp>

#include <cstddef>
#include <iostream>
#include <utility>

namespace {

constexpr std::size_t matrix_size = 32;

int initial_a(const std::size_t row, const std::size_t col) {
  return static_cast<int>((row + col) % 7) - 3;
}

int initial_b(const std::size_t row, const std::size_t col) {
  return static_cast<int>((row * 3 + col) % 5) - 2;
}

int expected_result(const std::size_t row, const std::size_t col) {
  int sum = 0;
  for (std::size_t k = 0; k < matrix_size; ++k) {
    sum += initial_a(row, k) * initial_b(k, col);
  }
  return sum;
}

} // namespace

int main() {
  const glump::extent<2> extents{matrix_size, matrix_size};

  auto a = glump::make_buffer<int>(extents);
  auto b = glump::make_buffer<int>(extents);
  auto c = glump::make_buffer<int>(extents);

  auto a_host = glump::host_view(glump::host, a);
  auto b_host = glump::host_view(glump::host, b);
  for (std::size_t row = 0; row < matrix_size; ++row) {
    for (std::size_t col = 0; col < matrix_size; ++col) {
      a_host.at(row, col) = initial_a(row, col);
      b_host.at(row, col) = initial_b(row, col);
    }
  }

  glump::executor_cpu executor{};
  auto dependency = glump::execute(executor, [&](auto &execution) {
    auto a_view = glump::view(execution, a);
    auto b_view = glump::view(execution, b);
    auto c_view = glump::view(execution, c);

    glump::parallel_for(execution,
                        extents,
                        [a_view, b_view, c_view](const glump::pos<2> &index) {
                          const std::size_t row = index[0];
                          const std::size_t col = index[1];

                          int sum = 0;
                          for (std::size_t k = 0; k < matrix_size; ++k) {
                            sum += a_view.at(row, k) * b_view.at(k, col);
                          }
                          c_view.at(row, col) = sum;
                        });
  });
  glump::wait(dependency);
  glump::wait(executor);

  const auto c_host = glump::host_view(glump::host, std::as_const(c));
  for (std::size_t row = 0; row < matrix_size; ++row) {
    for (std::size_t col = 0; col < matrix_size; ++col) {
      if (c_host.at(row, col) != expected_result(row, col)) {
        std::cerr << "Host/CPU matrix multiplication mismatch at (" << row
                  << ", " << col << ")\n";
        return 1;
      }
    }
  }

  std::cout << "Host/CPU matrix multiplication succeeded\n";
  return 0;
}
