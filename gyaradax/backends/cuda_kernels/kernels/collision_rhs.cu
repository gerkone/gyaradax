#include "layout.cuh"
#include <gyaradax/execution/launch.cuh>
#include <gyaradax/execution/native/velocity.cuh>
#include <gyaradax/ops/velocity.cuh>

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

namespace {
ffi::Error collision(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    Layout layout{args, rets, attrs};
    const int nsp = layout.integer(attr::nsp), nv = layout.integer(attr::nv), nmu = layout.integer(attr::nmu),
              ns = layout.integer(attr::ns), nxy = layout.integer(attr::nxy);
    const bool vp = layout.integer(attr::has_vp_halo), mu = layout.integer(attr::has_mu_halo);
    if (nsp < 1 || nv < 1 || nmu < 1 || ns < 1 || nxy < 1)
        return ffi::Error::InvalidArgument("invalid collision dimensions");
    layout.set_batch(nsp, nv, nmu, ns, nxy);
    auto df = layout.input<double2>();
    auto weights = layout.input<double>();
    auto vp_halo = layout.input<double2>(), mu_halo = layout.input<double2>();
    auto out = layout.output();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid collision arguments");

    constexpr int threads = CollisionTile::threads;
    Launch launch{dim3(divide_up(ns * nxy, threads), divide_up(nv, CollisionTile::chunk), nsp * nmu),
                  threads};
    auto kernel = vp || mu ? collision_rhs_kernel<true> : collision_rhs_kernel<false>;
    submit = batched(layout.batch, [=](cudaStream_t stream, Buffers b, int64_t i) {
        return launch.submit(stream, kernel, df(b, i), weights(b, i), vp ? vp_halo(b, i) : nullptr,
                             mu ? mu_halo(b, i) : nullptr, out(b, i), nv, nmu, ns, nxy);
    });
    return ffi::Error::Success();
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(collision_rhs_ffi_initialize, initialize<collision>, bind_initialize());
