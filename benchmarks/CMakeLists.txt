# SPDX-License-Identifier: Apache-2.0

include(FetchContent)

fetchcontent_declare(googlebenchmark
  URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.zip
  URL_HASH SHA256=8a63c9c6adf9e7ce8d0d81f251c47de83efb5e077e147d109fa2045daac8368b
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BENCHMARK_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
fetchcontent_makeavailable(googlebenchmark)

function(glump_add_benchmark target)
  add_executable(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE benchmark::benchmark_main glump::glump)
endfunction()

glump_add_benchmark(glump_host_benchmarks host.cpp)
glump_add_benchmark(glump_cpu_benchmarks cpu.cpp)

include(GlumpSYCL)
if(GLUMP_SYCL_AVAILABLE)
  add_executable(glump_sycl_benchmarks sycl.cpp)
  target_link_libraries(glump_sycl_benchmarks PRIVATE
    benchmark::benchmark_main glump::sycl)
  glump_enable_sycl(glump_sycl_benchmarks SOURCES sycl.cpp)
else()
  message(STATUS "Skipping glump SYCL benchmarks: "
    "${GLUMP_SYCL_IMPLEMENTATION} not found")
endif()
