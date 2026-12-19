# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.25)

project(glump
  VERSION 0.1.0
  LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(GlumpOptions)
include(GlumpWarnings)
include(GlumpTargets)

glump_enable_warnings()

if(GLUMP_INSTALL)
  include(GlumpInstall)
endif()

if(GLUMP_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(GLUMP_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(GLUMP_BUILD_EXAMPLES)
  set(GLUMP_MATRIX_MUL_BUILD_SYCL_DEFAULT OFF)
  if(GLUMP_BUILD_SYCL_EXAMPLES)
    include(GlumpSYCL)
    if(GLUMP_SYCL_AVAILABLE)
      set(GLUMP_MATRIX_MUL_BUILD_SYCL_DEFAULT ON)
    else()
      message(STATUS "Skipping glump SYCL examples: "
        "${GLUMP_SYCL_IMPLEMENTATION} not found")
    endif()
  endif()
  add_subdirectory(examples/matrix_mul)
endif()
