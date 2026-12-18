// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "glump/execution/cpu.hpp"
#include "glump/execution/execution.hpp"

#if defined(GLUMP_USE_SYCL) && GLUMP_USE_SYCL
#include "glump/execution/sycl.hpp"
#endif
