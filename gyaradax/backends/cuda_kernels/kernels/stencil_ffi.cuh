#pragma once

#include "xla/ffi/api/ffi.h"
#include <cuda_runtime.h>

namespace stencil {
namespace ffi = xla::ffi;
using Complex = ffi::Buffer<ffi::DataType::C128>;
using Real = ffi::Buffer<ffi::DataType::F64>;
using Index = ffi::Buffer<ffi::DataType::S32>;

namespace attr {
inline constexpr char reuse[] = "reuse";
inline constexpr char mixed[] = "mixed";
inline constexpr char layout[] = "layout";
inline constexpr char native[] = "native";
inline constexpr char paired[] = "paired";
inline constexpr char nsp[] = "nsp";
inline constexpr char nv[] = "nv";
inline constexpr char nmu[] = "nmu";
inline constexpr char ns[] = "ns";
inline constexpr char nkx[] = "nkx";
inline constexpr char nky[] = "nky";
inline constexpr char n_class[] = "n_class";
inline constexpr char has_coll[] = "has_coll";
inline constexpr char has_vp_halo[] = "has_vp_halo";
inline constexpr char has_mu_halo[] = "has_mu_halo";
inline constexpr char has_bracket[] = "has_bracket";
inline constexpr char has_collision_rhs[] = "has_collision_rhs";
inline constexpr char has_stage[] = "has_stage";
inline constexpr char nxy[] = "nxy";
} // namespace attr

inline ffi::Error launch_status(cudaError_t status) {
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}
} // namespace stencil
