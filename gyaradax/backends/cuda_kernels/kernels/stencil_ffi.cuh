#pragma once

#include "xla/ffi/api/ffi.h"
#include <cuda_runtime.h>

// let XLA infer the stream, buffer and result bindings from the handler signature
template <>
struct xla::ffi::CtxBinding<cudaStream_t> {
    using Ctx = xla::ffi::PlatformStream<cudaStream_t>;
};

namespace stencil {
namespace ffi = xla::ffi;
using Complex = ffi::Buffer<ffi::DataType::C128>;
using Real = ffi::Buffer<ffi::DataType::F64>;
using Index = ffi::Buffer<ffi::DataType::S32>;

template <const char* Name> using I32 = ffi::Attr<int32_t, Name>;
template <const char* Name> using F64 = ffi::Attr<double, Name>;

namespace attr {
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
inline constexpr char has_extra[] = "has_extra";
inline constexpr char plane_scale[] = "plane_scale";
inline constexpr char has_stage[] = "has_stage";
inline constexpr char has_apar[] = "has_apar";
inline constexpr char has_bpar[] = "has_bpar";
inline constexpr char has_dpc[] = "has_dpc";
inline constexpr char has_halo[] = "has_halo";
inline constexpr char c_d1_0[] = "c_d1_0";
inline constexpr char c_d1_1[] = "c_d1_1";
inline constexpr char c_d1_3[] = "c_d1_3";
inline constexpr char c_d1_4[] = "c_d1_4";
inline constexpr char c_d4_0[] = "c_d4_0";
inline constexpr char c_d4_1[] = "c_d4_1";
inline constexpr char c_d4_2[] = "c_d4_2";
inline constexpr char c_d4_3[] = "c_d4_3";
inline constexpr char c_d4_4[] = "c_d4_4";
inline constexpr char dvp[] = "dvp";
inline constexpr char disp_vp[] = "disp_vp";
inline constexpr char drive_scale[] = "drive_scale";
inline constexpr char nxy[] = "nxy";
inline constexpr char n_rows[] = "n_rows";
inline constexpr char n_spatial[] = "n_spatial";
inline constexpr char n_chunks[] = "n_chunks";
inline constexpr char n_w[] = "n_w";
inline constexpr char use_g2f[] = "use_g2f";
} // namespace attr

inline auto bind_stream() {
    return ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>();
}

inline ffi::Error launch_status(cudaError_t status) {
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}
} // namespace stencil
