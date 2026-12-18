# SPDX-License-Identifier: Apache-2.0

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(glump_cmake_install_dir "${CMAKE_INSTALL_LIBDIR}/cmake/Glump")

install(TARGETS glump glump_sycl EXPORT GlumpTargets
  INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/glump"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  FILES_MATCHING PATTERN "*.hpp")

install(EXPORT GlumpTargets
  FILE GlumpTargets.cmake
  NAMESPACE glump::
  DESTINATION "${glump_cmake_install_dir}")

configure_package_config_file(
  "${CMAKE_CURRENT_LIST_DIR}/GlumpConfig.cmake.in"
  "${PROJECT_BINARY_DIR}/GlumpConfig.cmake"
  INSTALL_DESTINATION "${glump_cmake_install_dir}")

write_basic_package_version_file(
  "${PROJECT_BINARY_DIR}/GlumpConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMinorVersion
  ARCH_INDEPENDENT)

install(FILES
  "${PROJECT_BINARY_DIR}/GlumpConfig.cmake"
  "${PROJECT_BINARY_DIR}/GlumpConfigVersion.cmake"
  DESTINATION "${glump_cmake_install_dir}")
