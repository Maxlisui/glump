# SPDX-License-Identifier: Apache-2.0

include(GlumpTesting)

glump_add_test(glump_host_tests SOURCES host.cpp LIBRARIES glump::glump)
glump_add_test(glump_cpu_tests SOURCES cpu.cpp LIBRARIES glump::glump)

if(GLUMP_BUILD_SYCL_TESTS)
  include(GlumpSYCL)
  if(GLUMP_SYCL_AVAILABLE)
    glump_add_test(glump_sycl_tests SOURCES sycl.cpp LIBRARIES glump::sycl)
    glump_enable_sycl(glump_sycl_tests SOURCES sycl.cpp)
  else()
    message(STATUS "Skipping glump SYCL tests: "
      "${GLUMP_SYCL_IMPLEMENTATION} not found")
  endif()
endif()

if(GLUMP_INSTALL)
  add_test(NAME glump_packaging_test
    COMMAND ${CMAKE_COMMAND}
      "-DGLUMP_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
      "-DGLUMP_BINARY_DIR=${PROJECT_BINARY_DIR}"
      "-DGLUMP_GENERATOR=${CMAKE_GENERATOR}"
      "-DGLUMP_BUILD_TYPE=$<CONFIG>"
      -P "${CMAKE_CURRENT_LIST_DIR}/packaging_test.cmake")
endif()
