#include <algorithm>
#include "xla/ffi/api/ffi.h"
#include <cuda_runtime.h>

namespace {
namespace ffi = xla::ffi;
using Real = ffi::Buffer<ffi::DataType::F64, 4>;
using Complex = ffi::Buffer<ffi::DataType::C128, 4>;

// A warp reuses each coefficient for both complex components and any reflected cell.
template <int Columns, int Rows, int Unroll>
__global__ void landau_rows(const double *__restrict__ matrix, const double2 *__restrict__ x,
                            double2 *__restrict__ y, int width) {
    const int row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * Rows;
    if (row >= width) return;
    const int lane = threadIdx.x % 32;
    const size_t base = size_t(blockIdx.y) * width;
    double2 sum[Rows][Columns]{};
#pragma unroll Unroll
    for (int j = lane; j < width; j += 32) {
        double2 input[Columns];
#pragma unroll
        for (int k = 0; k < Columns; ++k) input[k] = x[(base + j) * Columns + k];
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            double a = matrix[(base + row + i) * width + j];
#pragma unroll
            for (int k = 0; k < Columns; ++k) {
                sum[i][k].x += a * input[k].x;
                sum[i][k].y += a * input[k].y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
#pragma unroll
        for (int k = 0; k < Columns; ++k) {
            double2 z = sum[i][k];
#pragma unroll
            for (int d = 16; d; d /= 2) {
                z.x += __shfl_down_sync(0xffffffff, z.x, d);
                z.y += __shfl_down_sync(0xffffffff, z.y, d);
            }
            if (lane == 0) y[(base + row + i) * Columns + k] = z;
        }
    }
}

ffi::Error landau(cudaStream_t stream, Real blocks, Complex x, ffi::Result<Complex> y) {
    auto a = blocks.dimensions(), b = x.dimensions(), c = y->dimensions();
    if (a[0] < 1 || a[0] > 65535 / 2 || a[1] != 2 || a[2] < 1 || a[2] > INT_MAX - 32 ||
        a[2] != a[3] || b[0] != a[0] || b[1] != 2 || b[2] != a[2] ||
        (b[3] != 1 && b[3] != 2) || !std::equal(b.begin(), b.end(), c.begin()))
        return ffi::Error::InvalidArgument("inconsistent SBP Landau blocks and columns");

    const int width = a[2];
    constexpr int warps = 2;
    const int rows = width % 8 == 0 && b[3] == 2 ? 8 : 1;
    dim3 grid((width + rows * warps - 1) / (rows * warps), 2 * a[0]);
    auto input = reinterpret_cast<const double2 *>(x.untyped_data());
    auto output = reinterpret_cast<double2 *>(y->untyped_data());
    if (rows == 8)
        landau_rows<2, 8, 2><<<grid, 32 * warps, 0, stream>>>(blocks.typed_data(), input, output, width);
    else if (b[3] == 2)
        landau_rows<2, 1, 4><<<grid, 32 * warps, 0, stream>>>(blocks.typed_data(), input, output, width);
    else
        landau_rows<1, 1, 4><<<grid, 32 * warps, 0, stream>>>(blocks.typed_data(), input, output, width);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_landau_ffi, landau,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<Real>()
                                  .Arg<Complex>()
                                  .Ret<Complex>(),
                              {ffi::Traits::kCmdBufferCompatible});
