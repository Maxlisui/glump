# SPDX-License-Identifier: Apache-2.0

function(glump_enable_warnings)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
  endif()
endfunction()
