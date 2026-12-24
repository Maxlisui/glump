#pragma once

#if defined(GLUMP_USE_SYCL) && GLUMP_USE_SYCL

#if defined(GLUMP_SYCL_USES_ACPP) && GLUMP_SYCL_USES_ACPP

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

#endif

#include <sycl/sycl.hpp>

#if defined(GLUMP_SYCL_USES_ACPP) && GLUMP_SYCL_USES_ACPP

#pragma clang diagnostic pop

#endif

#endif
