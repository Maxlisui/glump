# SPDX-License-Identifier: Apache-2.0

option(GLUMP_BUILD_TESTS "Build the glump test suite" OFF)
option(GLUMP_BUILD_BENCHMARKS "Build the glump benchmark suite" OFF)
option(GLUMP_BUILD_SYCL_TESTS "Build glump SYCL tests when an implementation \
  is available" ON)
option(GLUMP_BUILD_EXAMPLES "Build glump examples" OFF)
option(GLUMP_BUILD_SYCL_EXAMPLES "Build glump SYCL examples when an \
  implementation is available" ON)
option(GLUMP_INSTALL "Generate install and package export rules"
  ${PROJECT_IS_TOP_LEVEL})

set(GLUMP_SYCL_IMPLEMENTATION "AdaptiveCpp" CACHE STRING
  "SYCL implementation used for glump test builds (AdaptiveCpp or DPC++)")
set_property(CACHE GLUMP_SYCL_IMPLEMENTATION PROPERTY STRINGS AdaptiveCpp DPC++)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(GLUMP_SYCL_IMPLEMENTATION STREQUAL "AdaptiveCpp")
  set(GLUMP_SYCL_USES_ACPP ON)
else()
  set(GLUMP_SYCL_USES_ACPP OFF)
endif()
