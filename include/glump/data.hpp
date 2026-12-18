// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "glump/data/buffer.hpp"
#include "glump/data/host.hpp"
#include "glump/data/view.hpp"

#if defined(GLUMP_USE_SYCL) && GLUMP_USE_SYCL
#include "glump/data/sycl.hpp"
#endif
