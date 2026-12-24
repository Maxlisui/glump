# SPDX-License-Identifier: Apache-2.0

include(GNUInstallDirs)

add_library(glump INTERFACE)
add_library(glump::glump ALIAS glump)

target_include_directories(glump INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

target_compile_features(glump INTERFACE cxx_std_17)

add_library(glump_sycl INTERFACE)
add_library(glump::sycl ALIAS glump_sycl)
target_link_libraries(glump_sycl INTERFACE glump)
target_compile_definitions(glump_sycl
  INTERFACE GLUMP_USE_SYCL=1
  "GLUMP_SYCL_USES_ACPP=$<BOOL:${GLUMP_SYCL_USES_ACPP}>"
)
set_target_properties(glump_sycl PROPERTIES EXPORT_NAME sycl)
