#include "layout.cuh"
#include <gyaradax/types/physics.cuh>
#include <gyaradax/types/sbp.cuh>
#include <gyaradax/ops/sbp/projection.cuh>
#include <gyaradax/ops/sbp/em.cuh>

namespace {
using namespace sbp;
using namespace stencil;

struct FacesCfg {
    int width;
    int rank;
    bool has_skin;
};

template <FacesCfg Cfg> struct Trace {
    const Z *__restrict__ g;
    const Z *__restrict__ psi;
    [[no_unique_address]] OptionalField<Cfg.has_skin, const Z *__restrict__> apar;
    [[no_unique_address]] OptionalField<Cfg.has_skin, const double *__restrict__> bessel;
    [[no_unique_address]] OptionalField<Cfg.has_skin, const double *__restrict__, 1> vfac;
    const double *__restrict__ amplitude;
    const double *__restrict__ maxwell;
    const double *__restrict__ trace;
    const double *__restrict__ basis;
    const int *__restrict__ slots;
    Z *__restrict__ x;
    int na, nv, nm, ns, nk, rank;
};

struct Characteristics {
    const Z *x;
    const double *core;
    Z *y;
    int na, nv, rank, dim, nf;
};

template <FacesCfg Cfg> __global__ void sbp_trace(Trace<Cfg> p) {
    int k, side, av, a, r0 = 0;
    if constexpr (Cfg.rank > 0) {
        int v = blockIdx.x, kb = blockIdx.y;
        a = blockIdx.z / 2;
        side = blockIdx.z & 1;
        av = a * p.nv + v;
        k = kb * blockDim.x + threadIdx.x;
    } else {
        k = blockIdx.x * blockDim.x + threadIdx.x;
        side = blockIdx.y % 2;
        r0 = blockIdx.y / 2;
        av = blockIdx.z;
        a = av / p.nv;
    }
    if (k >= p.nk) return;
    int slot = __ldg(p.slots + side * p.nk + k);
    if (slot < 0) return;
    int rank = Cfg.rank > 0 ? Cfg.rank : p.rank;
    size_t b = (size_t(slot) * p.na + a) * p.nm * rank;
    size_t dest = (size_t(slot) * p.na * p.nv + av) * rank;
    fixed_factor<double, species_v_index> velocity{};
    if constexpr (Cfg.has_skin) velocity.value = VelocityFactor{p.vfac.value}.read({av});
    constexpr int nr = Cfg.rank > 0 ? Cfg.rank : 1;
    Z projected[nr]{};
    for (int m = 0; m < p.nm; ++m) {
        Z value{};
#pragma unroll
        for (int t = 0; t < Cfg.width; ++t) {
            int s = side ? p.ns - 1 - t : t;
            int c = (av * p.nm + m) * p.ns + s;
            auto point = EmLayout{p.nm, p.ns, p.nk}.at(a, av, m, s, s * p.nk + k);
            size_t i = size_t(c) * p.nk + k;
            double maxwell = CellFactor{p.maxwell}.read(point);
            Physical f = load_physical(p.g, phase_index<size_t>{i});
            if constexpr (Cfg.has_skin)
                f = from_mixed(p, Mixed{f.data}, fixed_factor<double, coeff_index>{maxwell},
                           point, velocity);
            value = accumulate_response(
                value, __ldg(p.trace + t) * CellFactor{p.amplitude}.read(point), f, maxwell,
                gyro_view<const Z>{p.psi}.read(point));
        }
        if constexpr (Cfg.rank > 0) {
#pragma unroll
            for (int r = 0; r < Cfg.rank; ++r)
                projected[r] = axpy(projected[r], __ldg(p.basis + b + m * Cfg.rank + r), value);
        } else {
            projected[0] = axpy(projected[0], __ldg(p.basis + b + m * rank + r0), value);
        }
    }
    if constexpr (Cfg.rank > 0) {
#pragma unroll
        for (int r = 0; r < Cfg.rank; ++r)
            p.x[dest + r] = projected[r];
    } else {
        p.x[dest + r0] = projected[0];
    }
}

// map the reflected velocity pair without reversing the basis columns
__device__ int mirror_index(int i, int half, int full, int rank, bool upper) {
    int a = i / half, j = i % half;
    return a * full + (upper ? full - half + j : half - rank - j / rank * rank + j % rank);
}

template <bool Paired> __global__ void sbp_characteristics(Characteristics p) {
    int slot = blockIdx.x;
    int lane = threadIdx.x, full = p.nv * p.rank, half = (p.nv / 2) * p.rank;
    const Z *x = p.x + size_t(slot) * p.na * full;
    const double *mat = p.core + size_t(slot) * (Paired ? 2 : 1) * p.dim * p.dim;
    if constexpr (Paired) {
        if (p.nv % 2) {
            for (int j = lane; j < p.na * p.rank; j += blockDim.x) {
                int centre = j / p.rank * full + half + j % p.rank;
                p.y[size_t(centre) * p.nf + slot] = {};
            }
        }
    }
    __shared__ Z even[PointBlock::threads];
    __shared__ OptionalField<Paired, Z[PointBlock::threads]> odd;
    for (int base = 0; base < p.dim; base += blockDim.x) {
        int row = base + lane;
        Z u{};
        OptionalField<Paired, Z> v{};
        for (int start = 0; start < p.dim; start += blockDim.x) {
            int i = start + lane;
            if (i < p.dim) {
                if constexpr (Paired) {
                    Z hi = x[mirror_index(i, half, full, p.rank, true)];
                    Z lo = x[mirror_index(i, half, full, p.rank, false)];
                    even[lane] = axpy(hi, 1, lo);
                    odd.value[lane] = axpy(hi, -1, lo);
                } else {
                    even[lane] = x[i];
                }
            }
            __syncthreads();
            if (row < p.dim) {
                int count = min(int(blockDim.x), p.dim - start);
#pragma unroll 4
                for (int j = 0; j < count; ++j) {
                    size_t pos = size_t(start + j) * p.dim + row;
                    u = axpy(u, __ldg(mat + pos), even[j]);
                    if constexpr (Paired)
                        v.value = axpy(v.value, __ldg(mat + size_t(p.dim) * p.dim + pos),
                                       odd.value[j]);
                }
            }
            __syncthreads();
        }
        if (row >= p.dim) continue;
        if constexpr (Paired) {
            int hi = mirror_index(row, half, full, p.rank, true);
            int lo = mirror_index(row, half, full, p.rank, false);
            p.y[size_t(hi) * p.nf + slot] = axpy({}, .5, axpy(u, 1, v.value));
            p.y[size_t(lo) * p.nf + slot] = axpy({}, .5, axpy(u, -1, v.value));
        } else {
            p.y[size_t(row) * p.nf + slot] = u;
        }
    }
}

ffi::Error faces(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    Layout layout{args, rets, attrs};
    auto g = layout.input<Z>();
    auto psi = layout.input<Z>();
    auto apar = layout.input<Z>();
    auto bessel = layout.input<double>();
    auto vfac = layout.input<double>();
    auto amplitude = layout.input<double>();
    auto maxwell = layout.input<double>();
    auto trace = layout.input<double>();
    auto basis = layout.input<double>();
    auto core = layout.input<double>();
    auto slots = layout.input<int>();
    auto x = layout.output();
    auto y = layout.output();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid SBP faces arguments");
    auto shape = layout.shape(g);
    if (shape.size() != 6 || layout.shape(basis).size() != 4)
        return ffi::Error::InvalidArgument("invalid SBP face dimensions");
    int na = shape[0], nv = shape[1], nm = shape[2], ns = shape[3], width = layout.size(trace);
    size_t nk = size_t(shape[4]) * shape[5], av = size_t(na) * nv, cells = av * nm * ns;
    int rank = layout.shape(basis)[3];
    size_t nf = layout.shape(basis)[0];
    bool paired = layout.shape(core).size() == 4;
    size_t dim = size_t(na) * (paired ? nv / 2 : nv) * rank;
    if (av == 0 || av > SmResources::max_grid_yz || nm < 1 || ns < sbp::min_cells ||
        (width != 3 && width != 4) || nk == 0 || nk > INT_MAX / 2 ||
        cells > INT_MAX || cells / nv * nk > INT_MAX || rank < 1 || rank > nm || rank > SmResources::max_grid_yz / 2 ||
        nf == 0 || nf > 2 * nk || layout.size(basis) != nf * na * nm * rank ||
        layout.size(core) != nf * (paired ? 2 : 1) * dim * dim ||
        layout.size(psi) != cells / nv * nk ||
        (layout.size(vfac) &&
         (layout.size(vfac) != av || layout.size(bessel) != cells / nv * nk ||
          layout.size(apar) != ns * nk)) ||
        layout.size(amplitude) != cells || layout.size(maxwell) != cells ||
        layout.size(slots) != 2 * nk || layout.size(x) != nf * av * rank ||
        layout.size(y) != layout.size(x))
        return ffi::Error::InvalidArgument("inconsistent SBP face buffers");
    const size_t clear_bytes = shape[5] == 1 ? layout.size(x) * sizeof(Z) : 0;
    int nk_blocks = PointBlock::count(nk);
    Launch response{dim3(nf), dim3(PointBlock::active(dim))};
    Submit respond;
    auto status = specialize([&]<bool Paired>() {
        return prepare(respond, response, sbp_characteristics<Paired>, [=](Buffers b) {
            return Characteristics{x(b), core(b), y(b), na, nv, rank, int(dim), int(nf)};
        });
    }, paired);
    if (status != cudaSuccess) return launch_status(status);
    auto run = [&]<FacesCfg Cfg>() {
        dim3 grid = Cfg.rank > 0 ? dim3(nv, nk_blocks, 2 * na) : dim3(nk_blocks, 2 * rank, av);
        Launch launch{grid, PointBlock::threads};
        Submit project;
        auto error = prepare(project, launch, sbp_trace<Cfg>, [=](Buffers b) {
            Trace<Cfg> p{g(b), psi(b), {}, {}, {}, amplitude(b), maxwell(b), trace(b), basis(b),
                         slots(b), x(b), na, nv, nm, ns, int(nk), rank};
            if constexpr (Cfg.has_skin) {
                p.apar.value = apar(b);
                p.bessel.value = bessel(b);
                p.vfac.value = vfac(b);
            }
            return p;
        });
        if (error != cudaSuccess) return launch_status(error);
        submit = [=](cudaStream_t stream, Buffers b) {
            if (clear_bytes) {
                auto status = cudaMemsetAsync(x(b), 0, clear_bytes, stream);
                if (status != cudaSuccess) return status;
            }
            auto result = project(stream, b);
            if (result != cudaSuccess) return result;
            return respond(stream, b);
        };
        return ffi::Error::Success();
    };
    auto dispatch_rank = [&]<int Width, int Rank>() {
        return specialize([&]<bool Skin>() {
            return run.template operator()<FacesCfg{Width, Rank, Skin}>();
        }, layout.size(vfac) != 0);
    };
    auto dispatch = [&]<int Width>() {
        if (nk_blocks <= SmResources::max_grid_yz && 2 * na <= SmResources::max_grid_yz) {
            if (rank == 1) return dispatch_rank.template operator()<Width, 1>();
            if (rank == 2) return dispatch_rank.template operator()<Width, 2>();
        }
        return dispatch_rank.template operator()<Width, 0>();
    };
    return specialize([&]<bool Four>() {
        return dispatch.template operator()<Four ? 4 : 3>();
    }, width == 4);
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_faces_ffi_initialize, initialize<faces>, bind_initialize());
