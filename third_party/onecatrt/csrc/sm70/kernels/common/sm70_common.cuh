// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// LightX2V standalone integration shim; not the upstream 1CatRT common header.
// The dense attention kernel needs only these CUDA types and launch status API.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <type_traits>
#include <cstdint>
#include <cstring>
#include <cmath>

using OnecatStatus = int;
constexpr int ONECAT_ERR_UNSUPPORTED = -1;

namespace onecat::sm70 {
inline OnecatStatus check_kernel_launch(const char*) {
    return static_cast<int>(cudaGetLastError());
}
}
