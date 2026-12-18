# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.25)
project(glump_matrix_mul LANGUAGES CXX)

if(NOT DEFINED GLUMP_MATRIX_MUL_BUILD_SYCL_DEFAULT)
  set(GLUMP_MATRIX_MUL_BUILD_SYCL_DEFAULT OFF)
endif()

if(NOT TARGET glump::glump)
  find_package(Glump CONFIG REQUIRED)
endif()

if(NOT TARGET glump::sycl)
  message(FATAL_ERROR "Glump package did not define glump::sycl")
endif()

option(GLUMP_MATRIX_MUL_BUILD_SYCL
  "Build the SYCL matrix multiplication example"
  ${GLUMP_MATRIX_MUL_BUILD_SYCL_DEFAULT})

add_executable(matrix_mul matrix_mul.cpp)
target_link_libraries(matrix_mul PRIVATE glump::glump)

if(GLUMP_MATRIX_MUL_BUILD_SYCL)
  add_executable(matrix_mul_sycl matrix_mul_sycl.cpp)
  target_link_libraries(matrix_mul_sycl PRIVATE glump::sycl)
  if(COMMAND glump_enable_sycl)
    glump_enable_sycl(matrix_mul_sycl SOURCES matrix_mul_sycl.cpp)
  endif()
endif()
