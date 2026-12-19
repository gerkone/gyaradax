#pragma once

#include "stencil_ffi.cuh"
#include <gyaradax/execution/launch.cuh>
#include <gyaradax/ops/complex.cuh>
#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {
inline Z *complex_data(stencil::Complex buffer) { return reinterpret_cast<Z *>(buffer.untyped_data()); }

} // namespace sbp
