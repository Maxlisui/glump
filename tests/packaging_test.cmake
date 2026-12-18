# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.25)

if(NOT DEFINED GLUMP_SOURCE_DIR
    OR NOT DEFINED GLUMP_BINARY_DIR
    OR NOT DEFINED GLUMP_GENERATOR)
  message(FATAL_ERROR
    "packaging_test.cmake requires GLUMP_SOURCE_DIR, GLUMP_BINARY_DIR, "
    "and GLUMP_GENERATOR")
endif()

set(prefix "${GLUMP_BINARY_DIR}/packaging_test-prefix")
set(example_build_dir "${GLUMP_BINARY_DIR}/packaging_test-build")
file(REMOVE_RECURSE "${prefix}" "${example_build_dir}")

string(STRIP ${GLUMP_BINARY_DIR} bin_dir)

set(install_command
  "${CMAKE_COMMAND}"
  --install "${GLUMP_BINARY_DIR}"
  --prefix "${prefix}")

execute_process(
  COMMAND ${install_command}
  RESULT_VARIABLE result
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "Installing Glump failed with exit code ${result}")
endif()

set(configure_command
  "${CMAKE_COMMAND}"
  -S "${GLUMP_SOURCE_DIR}/examples/matrix_mul"
  -B "${example_build_dir}"
  -G "${GLUMP_GENERATOR}"
  "-DCMAKE_PREFIX_PATH=${prefix}"
  -DGLUMP_MATRIX_MUL_BUILD_SYCL=OFF)

if(DEFINED GLUMP_BUILD_TYPE AND NOT GLUMP_BUILD_TYPE STREQUAL "")
  list(APPEND configure_command "-DCMAKE_BUILD_TYPE=${GLUMP_BUILD_TYPE}")
endif()

execute_process(
  COMMAND ${configure_command}
  RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "Configuring the installed-package example failed with \
    exit code ${result}")
endif()

set(build_command "${CMAKE_COMMAND}" --build "${example_build_dir}")
if(DEFINED GLUMP_BUILD_TYPE AND NOT GLUMP_BUILD_TYPE STREQUAL "")
  list(APPEND build_command --config "${GLUMP_BUILD_TYPE}")
endif()

execute_process(
  COMMAND ${build_command}
  RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "Building the installed-package example failed with \
    exit code ${result}")
endif()

execute_process(
  COMMAND "${example_build_dir}/matrix_mul${CMAKE_EXECUTABLE_SUFFIX}"
  RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "Running the installed-package example failed with \
    exit code ${result}")
endif()
