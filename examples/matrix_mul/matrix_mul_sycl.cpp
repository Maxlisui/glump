// SPDX-License-Identifier: Apache-2.0

#include <glump/glump.hpp>
#include <glump/sycl/sycl.hpp>

#include <cstddef>
#include <iostream>
#include <utility>
#include <vector>

constexpr std::size_t matrix_size = 32;

static int initial_a(const std::size_t row, const std::size_t col) {
  return static_cast<int>((row + col) % 7) - 3;
}

static int initial_b(const std::size_t row, const std::size_t col) {
  return static_cast<int>(((row * 3) + col) % 5) - 2;
}

static int expected_result(const std::size_t row, const std::size_t col) {
  int sum = 0;
  for (std::size_t k = 0; k < matrix_size; ++k) {
    sum += initial_a(row, k) * initial_b(k, col);
  }
  return sum;
}

int main() {
  const glump::extent<2> extents{matrix_size, matrix_size};

  const sycl::queue    queue;
  glump::executor_sycl executor{queue};
  auto                 a = glump::make_buffer<int>(executor, extents);
  auto                 b = glump::make_buffer<int>(executor, extents);
  auto                 c = glump::make_buffer<int>(executor, extents);

  std::vector<int> a_data(matrix_size * matrix_size);
  std::vector<int> b_data(matrix_size * matrix_size);
  for (std::size_t row = 0; row < matrix_size; ++row) {
    for (std::size_t col = 0; col < matrix_size; ++col) {
      const std::size_t flat = (row * matrix_size) + col;
      a_data[flat]           = initial_a(row, col);
      b_data[flat]           = initial_b(row, col);
    }
  }
  glump::copy_from(glump::host, a, a_data.data());
  glump::copy_from(glump::host, b, b_data.data());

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

  std::vector<int> result_data(matrix_size * matrix_size);
  glump::copy_into(glump::host, std::as_const(c), result_data.data());

  for (std::size_t row = 0; row < matrix_size; ++row) {
    for (std::size_t col = 0; col < matrix_size; ++col) {
      const std::size_t flat = (row * matrix_size) + col;
      if (result_data[flat] != expected_result(row, col)) {
        std::cerr << "SYCL matrix multiplication mismatch at (" << row << ", "
                  << col << ")\n";
        return 1;
      }
    }
  }

  std::cout << "SYCL matrix multiplication succeeded\n";
  return 0;
}
