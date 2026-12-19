#include "stencil_ffi.cuh"
#include <gyaradax/execution/launch.cuh>
#include <gyaradax/execution/native/velocity.cuh>
#include <gyaradax/ops/velocity.cuh>

#include "radius_batch.cuh"
#include <gyaradax/execution/native/shard_halo.cuh>

using namespace stencil;

template <bool HALO>
__global__ __launch_bounds__(CollisionTile::threads, CollisionTile::blocks) void collision_rhs_kernel(
    const double2* __restrict__ df,       // (nsp, nv, nmu, ns, nkx, nky)
    const double* __restrict__ stencil,   // (nsp, 9, nv, nmu, ns)
    const double2* __restrict__ vp_halo,  // sharded blocks: shard_halo.cuh layouts, else null
    const double2* __restrict__ mu_halo,
    double2* __restrict__ out,
    int nv, int nmu, int ns, int nxy)
{
    // one thread per (sp, mu, vpar chunk, spatial); the chunk's (vpar, mu) neighbourhood is loaded once
    const int nspat = ns * nxy;
    const int spatial = blockIdx.x * blockDim.x + threadIdx.x;
    if (spatial >= nspat) return;
    const int vch = blockIdx.y;
    const int mu = blockIdx.z % nmu;
    const int sp = blockIdx.z / nmu;
    const int s = spatial / nxy;
    const int v0 = vch * CollisionTile::chunk;
    const size_t plane = (size_t)nmu * nspat;
    const double2* f_sp = df + (size_t)sp * nv * plane + spatial;
    const double* st = stencil + (size_t)sp * collision_width * nv * nmu * ns + (size_t)mu * ns + s;
    const size_t cstride = (size_t)nv * nmu * ns;
    const double2 z = make_double2(0.0, 0.0);
    double2 w[CollisionTile::samples][CollisionMu::size];
    #pragma unroll
    for (int i = 0; i < CollisionTile::samples; ++i) {
        const int v = v0 + CollisionVelocity::lower + i;
        #pragma unroll
        for (int j = 0; j < CollisionMu::size; ++j) {
            const int m = mu + CollisionMu::lower + j;
            const bool inside = v >= 0 && v < nv && m >= 0 && m < nmu;
            w[i][j] = inside ? __ldg(&f_sp[(size_t)v * plane + (size_t)m * nspat]) : z;
            if (HALO && !inside) {
                auto halo = halo_plane(vp_halo, mu_halo, sp, v, m, nv, nmu, nspat);
                if (halo) w[i][j] = __ldg(halo + spatial);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < CollisionTile::chunk; ++i) {
        const int v = v0 + i;
        if (v >= nv) break;
        const double* c = st + (size_t)v * nmu * ns;
        fp64 acc{};
        constexpr int centre = -CollisionMu::lower;
        const register_window<double2, CollisionVelocity> column{{
            w[i][centre], w[i + 1][centre], w[i + 2][centre]
        }};
        const CollisionStencil<fp64, size_t> op{c, cstride};
        op.centre(acc, column);
        #pragma unroll
        for (int k = op.first_neighbour; k < collision_width; ++k) {
            const int2 delta = op.neighbour(k);
            const double2 f = w[i + delta.x - CollisionVelocity::lower][centre + delta.y];
            acc.add(f, op.weight(k));
        }
        out[(size_t)sp * nv * plane + (size_t)v * plane + (size_t)mu * nspat + spatial] = acc.value;
    }
}

ffi::Error CollisionRhsImpl(
    cudaStream_t stream,
    Complex df,
    Real stencil,
    Complex vp_halo,
    Complex mu_halo,
    ffi::Result<Complex> out,
    I32<attr::nsp> nsp, I32<attr::nv> nv, I32<attr::nmu> nmu, I32<attr::ns> ns, I32<attr::nxy> nxy,
    I32<attr::has_vp_halo> has_vp_halo, I32<attr::has_mu_halo> has_mu_halo)
{
    constexpr int threads = CollisionTile::threads;
    const int nspat = (*ns) * (*nxy);
    Launch launch{dim3(divide_up(nspat, threads), divide_up(*nv, CollisionTile::chunk), *nsp * *nmu),
                  threads};
    const int64_t n = batch_count(*out, *nsp, *nv, *nmu, *ns, *nxy);
    for (int64_t i = 0; i < n; ++i) {
        const double2* vh = *has_vp_halo ? batch_at<const double2>(vp_halo, n, i) : nullptr;
        const double2* mh = *has_mu_halo ? batch_at<const double2>(mu_halo, n, i) : nullptr;
        auto kernel = vh || mh ? collision_rhs_kernel<true> : collision_rhs_kernel<false>;
        auto status = launch.submit(stream, kernel, batch_at<const double2>(df, n, i),
                                    batch_at<const double>(stencil, n, i), vh, mh,
                                    batch_at<double2>(*out, n, i), *nv, *nmu, *ns, *nxy);
        if (status != cudaSuccess) return launch_status(status);
    }
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(collision_rhs_ffi, CollisionRhsImpl);
