#include <algorithm>
#include <gyaradax/execution/launch.cuh>
#include <gyaradax/execution/sbp/landau.cuh>
#include "stencil_ffi.cuh"

namespace {
namespace ffi = xla::ffi;
using Real = ffi::Buffer<ffi::DataType::F64, 4>;
using Complex = ffi::Buffer<ffi::DataType::C128, 4>;

using stencil::SmResources;
constexpr int warp = SmResources::warp;

using sbp::LandauTile;

// A warp reuses each coefficient for both complex components and any reflected cell.
template <int Columns, int Rows, int Unroll>
__global__ void landau_rows(const double *__restrict__ matrix, const double2 *__restrict__ x,
                            double2 *__restrict__ y, int width) {
    const int row = (blockIdx.x * (blockDim.x / warp) + threadIdx.x / warp) * Rows;
    if (row >= width) return;
    const int lane = threadIdx.x % warp;
    const size_t base = size_t(blockIdx.y) * width;
    double2 sum[Rows][Columns]{};
#pragma unroll Unroll
    for (int j = lane; j < width; j += warp) {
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
            for (int d = warp / 2; d; d /= 2) {
                z.x += __shfl_down_sync(0xffffffff, z.x, d);
                z.y += __shfl_down_sync(0xffffffff, z.y, d);
            }
            if (lane == 0) y[(base + row + i) * Columns + k] = z;
        }
    }
}

ffi::Error landau(cudaStream_t stream, Real blocks, Complex x, ffi::Result<Complex> y) {
    auto a = blocks.dimensions(), b = x.dimensions(), c = y->dimensions();
    if (a[0] < 1 || a[0] > SmResources::max_grid_yz / 2 || a[1] != 2 || a[2] < 1 || a[2] > INT_MAX - warp ||
        a[2] != a[3] || b[0] != a[0] || b[1] != 2 || b[2] != a[2] ||
        (b[3] != 1 && b[3] != 2) || !std::equal(b.begin(), b.end(), c.begin()))
        return ffi::Error::InvalidArgument("inconsistent SBP Landau blocks and columns");

    const int width = a[2];
    auto input = reinterpret_cast<const double2 *>(x.untyped_data());
    auto output = reinterpret_cast<double2 *>(y->untyped_data());
    auto run = [&]<int Columns, int Rows>() {
        constexpr int unroll = LandauTile::unroll(Rows);
        dim3 grid(stencil::divide_up(width, Rows * LandauTile::warps), 2 * a[0]);
        return stencil::launch_status(stencil::Launch{grid, LandauTile::threads}.submit(
            stream, landau_rows<Columns, Rows, unroll>, blocks.typed_data(), input, output, width));
    };
    if (b[3] == 1) return run.template operator()<1, 1>();
    if (width % LandauTile::paired_rows == 0)
        return run.template operator()<2, LandauTile::paired_rows>();
    return run.template operator()<2, 1>();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_landau_ffi, landau,
                              stencil::bind_stream()
                                  .Arg<Real>()
                                  .Arg<Complex>()
                                  .Ret<Complex>(),
                              {ffi::Traits::kCmdBufferCompatible});
