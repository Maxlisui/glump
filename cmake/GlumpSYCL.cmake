# SPDX-License-Identifier: Apache-2.0

if(GLUMP_SYCL_IMPLEMENTATION STREQUAL "AdaptiveCpp")
  find_package(AdaptiveCpp CONFIG QUIET)
  if(AdaptiveCpp_FOUND)
    set(GLUMP_SYCL_AVAILABLE TRUE)
  else()
    set(GLUMP_SYCL_AVAILABLE FALSE)
  endif()
elseif(GLUMP_SYCL_IMPLEMENTATION STREQUAL "DPC++")
  find_package(IntelSYCL CONFIG QUIET)
  if(IntelSYCL_FOUND)
    set(GLUMP_SYCL_AVAILABLE TRUE)
  else()
    set(GLUMP_SYCL_AVAILABLE FALSE)
  endif()
else()
  message(FATAL_ERROR
    "Unknown GLUMP_SYCL_IMPLEMENTATION '${GLUMP_SYCL_IMPLEMENTATION}' "
    "(expected AdaptiveCpp or DPC++)")
endif()

function(glump_enable_sycl target)
  if(NOT GLUMP_SYCL_AVAILABLE)
    message(FATAL_ERROR
      "glump_enable_sycl: ${GLUMP_SYCL_IMPLEMENTATION} is not available")
  endif()

  if(GLUMP_SYCL_IMPLEMENTATION STREQUAL "AdaptiveCpp")
    add_sycl_to_target(TARGET ${target} SOURCES ${ARGN})
  elseif(GLUMP_SYCL_IMPLEMENTATION STREQUAL "DPC++")
    target_link_libraries(${target} PRIVATE IntelSYCL::SYCL_CXX)
  endif()
endfunction()
