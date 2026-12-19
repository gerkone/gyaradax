#include "layout.cuh"
#include <gyaradax/types/physics.cuh>
#include <gyaradax/execution/sbp/strip.cuh>
#include <gyaradax/types/sbp.cuh>
#include <gyaradax/execution/sbp/projection.cuh>
#include <gyaradax/execution/sbp/upwind.cuh>
#include <gyaradax/ops/sbp/projection.cuh>
#include <gyaradax/ops/sbp/em.cuh>

namespace {
using namespace sbp;
using namespace stencil;

template <bool HasSkin> struct Projection {
    Chain chain;
    const Z *__restrict__ g;
    const Z *__restrict__ psi;
    const double *__restrict__ amplitude;
    const double *__restrict__ maxwell;
    const double *__restrict__ basis;
    [[no_unique_address]] OptionalField<HasSkin, const Z *__restrict__> apar;
    [[no_unique_address]] OptionalField<HasSkin, const double *__restrict__> bessel;
    [[no_unique_address]] OptionalField<HasSkin, const double *__restrict__, 1> vfac;
    Z *__restrict__ hl;
    Z *__restrict__ hr;
    int nm, nv, na;
};

template <int Rank, bool HasSkin>
__global__ __launch_bounds__(ProjectTile::Bounds::threads, ProjectTile::blocks<Rank, HasSkin>())
void sbp_upwind_project(Projection<HasSkin> p) {
    extern __shared__ Z proj_smem[];
    int lane = threadIdx.x, row = threadIdx.y;
    int tile = blockDim.y;
    // group v blocks per (a, strip, k-tile) so psi, basis and apar stay hot in L2
    int v = blockIdx.x, kb = blockIdx.y;
    int nstrips = gridDim.z / p.na;
    int a = blockIdx.z / nstrips, strip = blockIdx.z - a * nstrips;
    int av = a * p.nv + v;
    int k = kb * ProjectTile::modes + lane;
    auto chain = p.chain;
    auto [start, stop] = strip_bounds(tile, strip, nstrips, chain.ns);
    int nrows = stop - start;
    int s = start + row;
    int stride = chain.ns * chain.nk, j = s * chain.nk + k;
    bool live = k < chain.nk && row < nrows;
    bool valid = live && chain.complete(s, k);
    int next = live ? chain.cell(s + 1, k) : -1;
    int plane_stride = ProjectTile::plane_stride(tile);
    auto win = [&](int buf, int r) -> Z & {
        return proj_smem[buf * plane_stride + r * ProjectTile::modes + lane];
    };

    int halo_pos = -1, halo_s = 0, halo_dst = 0;
    if (k < chain.nk && row < ProjectTile::halos) {
        static_assert(ProjectTile::left == 1);
        int hs = start + (row == 0 ? ProjectTile::Support::lower
                                   : nrows + row - ProjectTile::left);
        halo_dst = row == 0 ? 0 : nrows + row;
        halo_pos = chain.cell(hs, k, halo_s);
    }

    auto sample = [&](int m, int pos, int row_s) {
        if (pos < 0) return Z{};
        auto point = EmLayout{p.nm, chain.ns, chain.nk}.at(a, av, m, row_s, pos);
        size_t i = size_t(av * p.nm + m) * stride + pos;
        double maxwell = CellFactor{p.maxwell}.read(point);
        Physical f = load_physical(p.g, phase_index<size_t>{i});
        if constexpr (HasSkin)
            f = from_mixed(p, Mixed{f.data}, fixed_factor<double, coeff_index>{maxwell},
                           point,
                              VelocityFactor{p.vfac.value});
        return accumulate_response({}, CellFactor{p.amplitude}.read(point), f, maxwell,
                                   gyro_view<const Z>{p.psi}.read(point));
    };

    Z left[Rank]{}, right[Rank]{};
    // software-pipeline the m+1 global load across the mu stencil reduction
    if (live) [[likely]]
        win(0, row + ProjectTile::left) = sample(0, j, s);
    if (row < ProjectTile::halos) win(0, halo_dst) = sample(0, halo_pos, halo_s);
    __syncthreads();
    for (int m = 0; m < p.nm; ++m) {
        int buf = m & 1;
        Z next_val{}, next_halo{};
        if (m + 1 < p.nm) [[likely]] {
            if (live) [[likely]]
                next_val = sample(m + 1, j, s);
            if (row < ProjectTile::halos) next_halo = sample(m + 1, halo_pos, halo_s);
        }
        if (valid) [[likely]] {
            Z d = third_difference(ProjectWindow{&win(buf, row)});
#pragma unroll
            for (int r = 0; r < Rank; ++r) {
                size_t b = size_t((a * p.nm + m) * Rank + r) * stride;
                left[r] = axpy(left[r], __ldg(p.basis + b + j), d);
                right[r] = axpy(right[r], __ldg(p.basis + b + next), d);
            }
        }
        if (m + 1 < p.nm) [[likely]] {
            if (live) [[likely]]
                win(buf ^ 1, row + ProjectTile::left) = next_val;
            if (row < ProjectTile::halos) win(buf ^ 1, halo_dst) = next_halo;
            __syncthreads();
        }
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < Rank; ++r) {
        size_t off = size_t(av * Rank + r) * stride;
        p.hl[off + j] = left[r];
        if (next >= 0) p.hr[off + next] = right[r];
        if (s == 0 && chain.links[k] < 0) p.hr[off + j] = {};
    }
}

// compact table order matches _upwind_zolotarev in _sbp.py
enum Gram { GE, GBE, GO, GBO, XEO, XEE, GEO, XOO };

constexpr int gram_count(bool odd, bool paired) {
    if (odd) return paired ? XEO + 1 : XOO + 1;
    return GBE + 1 + !paired;
}

struct UpwindCfg {
    int ke, ko, rank;
    bool paired;
    __device__ constexpr int phi_table(bool odd_mode, bool odd_channel) const {
        return 2 * odd_mode + (odd_channel != (paired && odd_mode));
    }

    consteval int order() const { return ke + ko; }
};

struct Poles {
    Chain chain;
    const Z *hl, *hr;
    const double *coef, *lambda, *one_plus, *omega, *phi, *gram;
    Z *ol, *on;
    int na, nv, count;
};

struct Scalar {
    double x, y;
    __device__ Scalar operator+(Scalar b) const { return {x + b.x, y + b.y}; }
    __device__ Scalar operator-(Scalar b) const { return {x - b.x, y - b.y}; }
    __device__ Scalar operator*(Scalar b) const { return {x * b.x - y * b.y, x * b.y + y * b.x}; }
    __device__ Scalar operator*(double b) const { return {x * b, y * b}; }
};

__device__ double reciprocal(double a) { return 1.0 / a; }
__device__ Scalar reciprocal(Scalar a) {
    double inv = 1.0 / (a.x * a.x + a.y * a.y);
    return {inv * a.x, -inv * a.y};
}
__device__ Z product(double a, Z b) { return {a * b.x, a * b.y}; }
__device__ Scalar product(Scalar a, Scalar b) { return a * b; }

template <int N, class T>
__device__ void invert_adj(const T (&a)[N][N], T (&adj)[N][N], T &inv, double scale) {
    static_assert(N >= 1 && N <= 3);
    if constexpr (N == 1) {
        inv = reciprocal(a[0][0]) * scale;
    } else {
        if constexpr (N == 2) {
            adj[0][0] = a[1][1];
            adj[0][1] = a[0][1] * -1.;
            adj[1][0] = a[1][0] * -1.;
            adj[1][1] = a[0][0];
        } else {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int r = (j + 1) % 3, t = (j + 2) % 3, c = (i + 1) % 3, d = (i + 2) % 3;
                    adj[i][j] = a[r][c] * a[t][d] - a[r][d] * a[t][c];
                }
            }
        }
        T det{};
#pragma unroll
        for (int i = 0; i < N; ++i)
            det = det + a[0][i] * adj[i][0];
        inv = reciprocal(det) * scale;
    }
}

using stencil::axpy;
__device__ Scalar axpy(Scalar a, Scalar c, Scalar b) { return a + c * b; }

template <int N, class T, class V>
__device__ void apply_inverse(const T (&adj)[N][N], T inv, V (&v)[N]) {
    if constexpr (N == 1) {
        v[0] = product(inv, v[0]);
    } else {
        V out[N]{};
#pragma unroll
        for (int i = 0; i < N; ++i) {
#pragma unroll
            for (int l = 0; l < N; ++l)
                out[i] = axpy(out[i], adj[i][l], v[l]);
        }
#pragma unroll
        for (int i = 0; i < N; ++i)
            v[i] = product(inv, out[i]);
    }
}

// paired grids use a real matrix on both Fourier components
template <UpwindCfg Cfg>
__device__ void woodbury_both(const Poles &p, int j, int pole, const double (&lam)[Cfg.order()],
                              const double (&one_plus)[Cfg.order()], Z (&el)[Cfg.order()],
                              Z (&ol)[Cfg.order()], Z (&er)[Cfg.order()], Z (&or_)[Cfg.order()]) {
    constexpr int n = Cfg.order();
    using T = std::conditional_t<Cfg.paired, double, Scalar>;
    int stride = p.chain.ns * p.chain.nk;
    T mat[n][n]{};
    if constexpr (Cfg.paired) {
        // on paired grids each (i, l) entry needs only one Gram table, accumulating directly into mat
        for (int a = 0; a < p.na; ++a) {
            double c[n][Cfg.rank];
#pragma unroll
            for (int i = 0; i < n; ++i) {
#pragma unroll
                for (int r = 0; r < Cfg.rank; ++r)
                    c[i][r] = __ldg(p.coef + ((i * p.na + a) * Cfg.rank + r) * stride + j);
            }
            auto tab = [&](int t) { return __ldg(p.gram + (t * p.na + a) * p.count + pole); };
            double ge = tab(GE), gbe = tab(GBE);
            double go = 0.0, gbo = 0.0, xeo = 0.0;
            if constexpr (Cfg.ko > 0) {
                go = tab(GO);
                gbo = tab(GBO);
                xeo = tab(XEO);
            }
#pragma unroll
            for (int i = 0; i < n; ++i) {
                bool odd = i >= Cfg.ke;
                double li = lam[i];
#pragma unroll
                for (int l = i; l < n; ++l) {
                    bool other = l >= Cfg.ke;
                    double dot = 0.0;
#pragma unroll
                    for (int r = 0; r < Cfg.rank; ++r)
                        dot += c[i][r] * c[l][r];
                    if (i == l) {
                        double gtab = li < 0 ? (odd ? gbo : gbe) : (odd ? go : ge);
                        mat[i][i] += (li < 0 ? -li : li) * dot * gtab;
                    } else if (odd == other) {
                        double g = dot * (odd ? go : ge);
                        mat[i][l] += li * g;
                        mat[l][i] += lam[l] * g;
                    } else {
                        double x = dot * xeo;
                        mat[i][l] += (odd ? -li : li) * x;
                        mat[l][i] += (other ? -lam[l] : lam[l]) * x;
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < n; ++i)
            mat[i][i] += lam[i] < 0 ? one_plus[i] : 1.0;
    } else {
#pragma unroll
        for (int i = 0; i < n; ++i) {
            double li = lam[i];
            bool odd = i >= Cfg.ke;
#pragma unroll
            for (int l = i; l < n; ++l) {
                bool other = l >= Cfg.ke;
                double g = 0.0, x = 0.0, comp = 0.0;
                for (int a = 0; a < p.na; ++a) {
                    double dot = 0.0;
#pragma unroll
                    for (int r = 0; r < Cfg.rank; ++r) {
                        auto coef = [&](int u) {
                            return __ldg(p.coef + ((u * p.na + a) * Cfg.rank + r) * stride + j);
                        };
                        dot += coef(i) * coef(l);
                    }
                    auto tab = [&](int t) { return __ldg(p.gram + (t * p.na + a) * p.count + pole); };
                    if (odd == other) {
                        g += dot * tab(odd ? GO : GE);
                        if (i == l) comp += dot * tab(odd ? GBO : GBE);
                        x += dot * tab(odd ? XOO : (Cfg.ko ? XEE : GBE + 1));
                    } else {
                        x += dot * tab(XEO);
                        g += dot * tab(GEO);
                    }
                }
                if (i == l) {
                    double val = li < 0 ? one_plus[i] - li * comp : 1.0 + li * g;
                    mat[i][i] = {val, -li * x};
                } else {
                    double ll = lam[l];
                    mat[i][l] = {li * g, -li * x};
                    mat[l][i] = {ll * g, -ll * x};
                }
            }
        }
    }
    T adj[n][n];
    T inv;
    invert_adj(mat, adj, inv, -__ldg(p.omega + pole));
    if constexpr (Cfg.paired) {
#pragma unroll
        for (int i = 0; i < n; ++i) {
            double le_s = i >= Cfg.ke ? -lam[i] : lam[i];
            double lo_s = -lam[i];
            el[i] = product(le_s, el[i]);
            er[i] = product(le_s, er[i]);
            ol[i] = product(lo_s, ol[i]);
            or_[i] = product(lo_s, or_[i]);
        }
        apply_inverse(adj, inv, el);
        apply_inverse(adj, inv, er);
        apply_inverse(adj, inv, ol);
        apply_inverse(adj, inv, or_);
        if constexpr (Cfg.ko > 0) {
#pragma unroll
            for (int i = Cfg.ke; i < n; ++i) {
                ol[i] = {-ol[i].x, -ol[i].y};
                or_[i] = {-or_[i].x, -or_[i].y};
            }
        }
    } else {
        auto solve_z = [&](Z (&z1)[n], Z (&z2)[n]) {
            Scalar re[n], im[n];
#pragma unroll
            for (int i = 0; i < n; ++i) {
                re[i] = {lam[i] * z1[i].x, -lam[i] * z2[i].x};
                im[i] = {lam[i] * z1[i].y, -lam[i] * z2[i].y};
            }
            apply_inverse(adj, inv, re);
            apply_inverse(adj, inv, im);
#pragma unroll
            for (int i = 0; i < n; ++i) {
                z1[i] = {re[i].x, im[i].x};
                z2[i] = {re[i].y, im[i].y};
            }
        };
        solve_z(el, ol);
        solve_z(er, or_);
    }
}

// A pole solve at j uses the left projection of the window starting at j
// and the right projection of its predecessor. Return both outputs in window
// order so the volume sweep can read them with the same index.
struct PoleWindow {
    int left, right;  // Negative indices mark incomplete windows.

    __device__ bool active() const { return left >= 0 || right >= 0; }
};

template <UpwindCfg Cfg, int Rows>
__device__ __forceinline__ PoleWindow prepare_window(const Poles &p, int j, int row,
                                                      bool clear = true) {
    constexpr int rank = Cfg.rank;
    const auto &chain = p.chain;
    const int stride = chain.ns * chain.nk;
    if (j >= stride) return {-1, -1};
    const int s = j / chain.nk, k = j - s * chain.nk;
    const int prev = chain.cell(s - 1, k);
    const bool left = chain.complete(s, k);
    const bool right = s ? chain.complete(s - 1, k) : prev >= 0;
    const bool open_right = s == chain.ns - 1 && chain.links[chain.nk + k] < 0;
    if (clear && (!left || (prev >= 0 && !right) || open_right)) {
        for (int av = row; av < p.na * p.nv; av += Rows) {
#pragma unroll
            for (int r = 0; r < rank; ++r) {
                size_t off = size_t(av * rank + r) * stride;
                if (!left) p.ol[off + j] = {};
                if (prev >= 0 && !right) p.on[off + prev] = {};
                if (open_right) p.on[off + j] = {};
            }
        }
    }
    // An unpaired centre node on a symmetric grid has zero streaming speed.
    if constexpr (Cfg.paired) {
        if (clear && p.nv % 2) {
            for (int a = row; a < p.na; a += Rows) {
#pragma unroll
                for (int r = 0; r < rank; ++r) {
                    size_t off = size_t((a * p.nv + p.nv / 2) * rank + r) * stride;
                    if (left) p.ol[off + j] = {};
                    if (right) p.on[off + prev] = {};
                }
            }
        }
    }
    return {left ? j : -1, right ? prev : -1};
}

template <UpwindCfg Cfg>
__device__ __forceinline__ Channels load_channels(const Poles &p, PoleWindow window, int j,
                                                  int a, int v, int r) {
    const int m = Cfg.paired ? p.nv / 2 : p.nv;
    const int stride = p.chain.ns * p.chain.nk;
    auto offset = [&](int velocity) {
        return size_t((a * p.nv + velocity) * Cfg.rank + r) * stride + j;
    };
    const auto hi = offset(p.nv - m + v);
    Z left = window.left >= 0 ? p.hl[hi] : Z{};
    Z right = window.right >= 0 ? p.hr[hi] : Z{};
    if constexpr (Cfg.paired) {
        const auto lo = offset(m - 1 - v);
        Z left_lo = window.left >= 0 ? p.hl[lo] : Z{};
        Z right_lo = window.right >= 0 ? p.hr[lo] : Z{};
        return {{left.x + left_lo.x, left.y + left_lo.y},
                {left.x - left_lo.x, left.y - left_lo.y},
                {right.x + right_lo.x, right.y + right_lo.y},
                {right.x - right_lo.x, right.y - right_lo.y}};
    }
    return {left, left, right, right};
}

template <UpwindCfg Cfg>
__device__ __forceinline__ void store_channels(const Poles &p, PoleWindow window, int a,
                                               int v, int r, Channels x, bool accumulate = false) {
    const int stride = p.chain.ns * p.chain.nk;
    auto put = [&](Z *dst, int pos, int velocity, Z value) {
        size_t idx = size_t((a * p.nv + velocity) * Cfg.rank + r) * stride + pos;
        if (accumulate) {
            Z prev = dst[idx];
            value = {prev.x + value.x, prev.y + value.y};
        }
        dst[idx] = value;
    };
    auto store = [&](Z *dst, int pos, Z even, Z odd) {
        if (pos < 0) return;
        if constexpr (Cfg.paired) {
            int m = p.nv / 2;
            put(dst, pos, p.nv - m + v, {0.5 * (even.x + odd.x), 0.5 * (even.y + odd.y)});
            put(dst, pos, m - 1 - v, {0.5 * (even.x - odd.x), 0.5 * (even.y - odd.y)});
        } else {
            put(dst, pos, v, {even.x + odd.x, even.y + odd.y});
        }
    };
    store(p.ol, window.left, x.left_even, x.left_odd);
    store(p.on, window.right, x.right_even, x.right_odd);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void dm16n8k16(double &d0, double &d1, double &d2, double &d3,
                                          double a0, double a1, double a2, double a3,
                                          double a4, double a5, double a6, double a7,
                                          double b0, double b1, double b2, double b3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, "
                 "{%0, %1, %2, %3};"
                 : "+d"(d0), "+d"(d1), "+d"(d2), "+d"(d3)
                 : "d"(a0), "d"(a1), "d"(a2), "d"(a3), "d"(a4), "d"(a5), "d"(a6), "d"(a7),
                   "d"(b0), "d"(b1), "d"(b2), "d"(b3));
}

#endif

template <UpwindCfg Cfg, bool RegOut>
__global__ void sbp_upwind_zolotarev_dmma(Poles p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr bool Split = RegOut && Cfg.rank == 2;
    static_assert(!Split || Cfg.paired);
    constexpr int n = Cfg.order(), rank = Cfg.rank;
    using Layout = DmmaScratch<n, rank, Split>;
    if constexpr (Split) {
        p.nv = 2 * Layout::rows;
        p.na = 2;
    }
    constexpr int in_stride = Layout::velocity_stride;
    constexpr int s_stride = Layout::pole_stride;
    extern __shared__ double dmma_smem[];

    int lane = threadIdx.x;
    int g = lane >> 2, t = lane & 3;
    int j = int(blockIdx.x) * Layout::cells + t;
    int stride = p.chain.ns * p.chain.nk;
    PoleWindow window = prepare_window<Cfg, 8>(p, j, g, !Split || blockIdx.y == 0);
    if constexpr (Split) {
        if (blockIdx.y) {
            p.hl = p.hr;
            p.ol = p.on;
            window.left = window.right;
        }
        window.right = -1;
    }
    const bool active = window.active();
    int m = Cfg.paired ? p.nv / 2 : p.nv;
    int total_u = p.na * m;
    auto coef = [&](int i, int a, int r) {
        return __ldg(p.coef + ((i * p.na + a) * rank + r) * stride + j);
    };
    if (!__any_sync(0xffffffffu, active)) return;

    double lam[n], one_plus[n];
    if (active) {
#pragma unroll
        for (int i = 0; i < n; ++i) {
            lam[i] = __ldg(p.lambda + i * stride + j);
            one_plus[i] = __ldg(p.one_plus + i * stride + j);
        }
    }

    double *s_buf = dmma_smem;
    double *in_buf = s_buf + Layout::pole_words;
    double *out_buf = RegOut ? nullptr : (in_buf + Layout::velocity_words(total_u));

    for (int u = g; u < total_u; u += 8) {
        int a = u / m, v = u - a * m;
#pragma unroll
        for (int r = 0; r < rank; ++r) {
            int off = u * in_stride + r * Layout::column_words + 2 * t;
            Layout::store(in_buf + off, load_channels<Cfg>(p, window, j, a, v, r));
            if constexpr (!RegOut) Layout::store(out_buf + off, {});
        }
    }
    __syncwarp();

    double incident[2][rank][2][4]{};
    double ro0_le[4]{}, ro0_lo[4]{}, ro0_re[4]{}, ro0_ro[4]{};
    double ro1_le[4]{}, ro1_lo[4]{}, ro1_re[4]{}, ro1_ro[4]{};

    int phi_species = p.count * m;
    auto load_phi_an = [&](int tab, int a, int base, int v0, double &a0, double &a1, double &a2,
                           double &a3, double &a4, double &a5, double &a6, double &a7) {
        const double *pb = p.phi + (tab * p.na + a) * phi_species;
        const double *r0 = pb + (base + g) * m + v0 + t;
        const double *r1 = r0 + 8 * m;
        if (base + 15 < p.count && (Split || v0 + 15 < m)) [[likely]] {
            a0 = __ldg(r0 + 0);
            a1 = __ldg(r1 + 0);
            a2 = __ldg(r0 + 4);
            a3 = __ldg(r1 + 4);
            a4 = __ldg(r0 + 8);
            a5 = __ldg(r1 + 8);
            a6 = __ldg(r0 + 12);
            a7 = __ldg(r1 + 12);
        } else {
            bool p0 = base + g < p.count, p1 = base + g + 8 < p.count;
            bool k0 = v0 + t < m, k1 = v0 + t + 4 < m, k2 = v0 + t + 8 < m, k3 = v0 + t + 12 < m;
            a0 = (p0 && k0) ? __ldg(r0 + 0) : 0.0;
            a1 = (p1 && k0) ? __ldg(r1 + 0) : 0.0;
            a2 = (p0 && k1) ? __ldg(r0 + 4) : 0.0;
            a3 = (p1 && k1) ? __ldg(r1 + 4) : 0.0;
            a4 = (p0 && k2) ? __ldg(r0 + 8) : 0.0;
            a5 = (p1 && k2) ? __ldg(r1 + 8) : 0.0;
            a6 = (p0 && k3) ? __ldg(r0 + 12) : 0.0;
            a7 = (p1 && k3) ? __ldg(r1 + 12) : 0.0;
        }
    };
    auto load_phi_sy = [&](int tab, int a, int base, int v0, double &a0, double &a1, double &a2,
                           double &a3, double &a4, double &a5, double &a6, double &a7) {
        const double *pb = p.phi + (tab * p.na + a) * phi_species;
        const double *r0 = pb + (base + t) * m + v0 + g;
        const double *r1 = r0 + 4 * m;
        const double *r2 = r0 + 8 * m;
        const double *r3 = r0 + 12 * m;
        if (base + 15 < p.count && (Split || v0 + 15 < m)) [[likely]] {
            a0 = __ldg(r0 + 0);
            a1 = __ldg(r0 + 8);
            a2 = __ldg(r1 + 0);
            a3 = __ldg(r1 + 8);
            a4 = __ldg(r2 + 0);
            a5 = __ldg(r2 + 8);
            a6 = __ldg(r3 + 0);
            a7 = __ldg(r3 + 8);
        } else {
            bool k0 = v0 + g < m, k1 = v0 + g + 8 < m;
            bool p0 = base + t < p.count, p1 = base + t + 4 < p.count;
            bool p2 = base + t + 8 < p.count, p3 = base + t + 12 < p.count;
            a0 = (p0 && k0) ? __ldg(r0 + 0) : 0.0;
            a1 = (p0 && k1) ? __ldg(r0 + 8) : 0.0;
            a2 = (p1 && k0) ? __ldg(r1 + 0) : 0.0;
            a3 = (p1 && k1) ? __ldg(r1 + 8) : 0.0;
            a4 = (p2 && k0) ? __ldg(r2 + 0) : 0.0;
            a5 = (p2 && k1) ? __ldg(r2 + 8) : 0.0;
            a6 = (p3 && k0) ? __ldg(r3 + 0) : 0.0;
            a7 = (p3 && k1) ? __ldg(r3 + 8) : 0.0;
        }
    };

    for (int base = 0; base < p.count; base += Layout::rows) {
        Z el_lo[n]{}, ol_lo[n]{}, er_lo[n]{}, or_lo[n]{};
        Z el_hi[n]{}, ol_hi[n]{}, er_hi[n]{}, or_hi[n]{};

        for (int a = 0; a < p.na; ++a) {
            auto analyze_one = [&](int tab, int ch_l, int ch_r, int i_begin, int i_end,
                                   Z (&out_l_lo)[n], Z (&out_l_hi)[n], Z (&out_r_lo)[n],
                                   Z (&out_r_hi)[n]) {
                double al[rank][4]{}, ar[rank][4]{};
                for (int v0 = 0; v0 < m; v0 += Layout::rows) {
                    int u0 = a * m + v0 + t;
                    bool ok0 = v0 + t < m, ok1 = v0 + t + 4 < m;
                    bool ok2 = v0 + t + 8 < m, ok3 = v0 + t + 12 < m;
                    const double *r0 = in_buf + u0 * in_stride + g;
                    const double *r1 = in_buf + (u0 + 4) * in_stride + g;
                    const double *r2 = in_buf + (u0 + 8) * in_stride + g;
                    const double *r3 = in_buf + (u0 + 12) * in_stride + g;
                    double a0, a1, a2, a3, a4, a5, a6, a7;
                    load_phi_an(tab, a, base, v0, a0, a1, a2, a3, a4, a5, a6, a7);
#pragma unroll
                    for (int r = 0; r < rank; ++r) {
                        int off = r * Layout::column_words;
                        dm16n8k16(al[r][0], al[r][1], al[r][2], al[r][3], a0, a1, a2, a3, a4, a5,
                                  a6, a7, ok0 ? r0[off + ch_l] : 0.0, ok1 ? r1[off + ch_l] : 0.0,
                                  ok2 ? r2[off + ch_l] : 0.0, ok3 ? r3[off + ch_l] : 0.0);
                        if constexpr (!Split) {
                            dm16n8k16(ar[r][0], ar[r][1], ar[r][2], ar[r][3], a0, a1, a2, a3, a4, a5,
                                      a6, a7, ok0 ? r0[off + ch_r] : 0.0, ok1 ? r1[off + ch_r] : 0.0,
                                      ok2 ? r2[off + ch_r] : 0.0, ok3 ? r3[off + ch_r] : 0.0);
                        }
                    }
                }
                if (!active) return;
                for (int i = i_begin; i < i_end; ++i) {
#pragma unroll
                    for (int r = 0; r < rank; ++r) {
                        double c = coef(i, a, r);
                        out_l_lo[i] = axpy(out_l_lo[i], c, {al[r][0], al[r][1]});
                        out_l_hi[i] = axpy(out_l_hi[i], c, {al[r][2], al[r][3]});
                        out_r_lo[i] = axpy(out_r_lo[i], c, {ar[r][0], ar[r][1]});
                        out_r_hi[i] = axpy(out_r_hi[i], c, {ar[r][2], ar[r][3]});
                    }
                }
            };
            analyze_one(0, Layout::left_even, Layout::right_even, 0, Cfg.ke, el_lo, el_hi, er_lo, er_hi);
            analyze_one(1, Layout::left_odd, Layout::right_odd, 0, Cfg.ke, ol_lo, ol_hi, or_lo, or_hi);
            if constexpr (Cfg.ko > 0) {
                analyze_one(Cfg.phi_table(true, false), Layout::left_even, Layout::right_even,
                            Cfg.ke, Cfg.ke + 1, el_lo, el_hi, er_lo, er_hi);
                analyze_one(Cfg.phi_table(true, true), Layout::left_odd, Layout::right_odd,
                            Cfg.ke, Cfg.ke + 1, ol_lo, ol_hi, or_lo, or_hi);
            }
        }

        int halves = (base + 8 < p.count) ? 2 : 1;
#pragma unroll 1
        for (int half = 0; half < halves; ++half) {
            Z el[n], ol[n], er[n], or_[n];
#pragma unroll
            for (int i = 0; i < n; ++i) {
                el[i] = half ? el_hi[i] : el_lo[i];
                ol[i] = half ? ol_hi[i] : ol_lo[i];
                er[i] = half ? er_hi[i] : er_lo[i];
                or_[i] = half ? or_hi[i] : or_lo[i];
            }
            int pole = base + half * 8 + g;
            bool p_ok = active && pole < p.count;
            if (p_ok) woodbury_both<Cfg>(p, j, pole, lam, one_plus, el, ol, er, or_);
            double *s_row = s_buf + (half * 8 + g) * s_stride;
#pragma unroll
            for (int i = 0; i < n; ++i) {
                int off = i * Layout::column_words + 2 * t;
                Layout::store(s_row + off, p_ok ? Channels{el[i], ol[i], er[i], or_[i]} : Channels{});
            }
        }
        if (halves == 1) {
            double *s_row = s_buf + (8 + g) * s_stride;
#pragma unroll
            for (int i = 0; i < n; ++i) {
                int off = i * Layout::column_words + 2 * t;
                Layout::store(s_row + off, {});
            }
        }
        __syncwarp();

        const double *sr0 = s_buf + t * s_stride + g;
        const double *sr1 = s_buf + (t + 4) * s_stride + g;
        const double *sr2 = s_buf + (t + 8) * s_stride + g;
        const double *sr3 = s_buf + (t + 12) * s_stride + g;

        if constexpr (RegOut && !Split) {
            auto synth_sp = [&](int a, double (&d_le)[4], double (&d_lo)[4], double (&d_re)[4],
                                double (&d_ro)[4]) {
                auto synth_one = [&](int tab, int ch_l, int ch_r, int i_begin, int i_end,
                                     double (&dl)[4], double (&dr)[4]) {
                    double a0, a1, a2, a3, a4, a5, a6, a7;
                    load_phi_sy(tab, a, base, 0, a0, a1, a2, a3, a4, a5, a6, a7);
                    for (int i = i_begin; i < i_end; ++i) {
                        double yl[4]{}, yr[4]{};
                        int off = i * Layout::column_words;
                        dm16n8k16(yl[0], yl[1], yl[2], yl[3], a0, a1, a2, a3, a4, a5, a6, a7,
                                  sr0[off + ch_l], sr1[off + ch_l], sr2[off + ch_l],
                                  sr3[off + ch_l]);
                        dm16n8k16(yr[0], yr[1], yr[2], yr[3], a0, a1, a2, a3, a4, a5, a6, a7,
                                  sr0[off + ch_r], sr1[off + ch_r], sr2[off + ch_r],
                                  sr3[off + ch_r]);
                        if (active) {
                            double c = coef(i, a, 0);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                dl[q] += c * yl[q];
                                dr[q] += c * yr[q];
                            }
                        }
                    }
                };
                synth_one(0, Layout::left_even, Layout::right_even, 0, Cfg.ke, d_le, d_re);
                synth_one(1, Layout::left_odd, Layout::right_odd, 0, Cfg.ke, d_lo, d_ro);
                if constexpr (Cfg.ko > 0) {
                    synth_one(Cfg.phi_table(true, false), Layout::left_even, Layout::right_even,
                              Cfg.ke, Cfg.ke + 1, d_le, d_re);
                    synth_one(Cfg.phi_table(true, true), Layout::left_odd, Layout::right_odd,
                              Cfg.ke, Cfg.ke + 1, d_lo, d_ro);
                }
            };
            synth_sp(0, ro0_le, ro0_lo, ro0_re, ro0_ro);
            if (p.na > 1) synth_sp(1, ro1_le, ro1_lo, ro1_re, ro1_ro);
        } else {
            for (int a = 0; a < p.na; ++a) {
                for (int v0 = 0; v0 < m; v0 += Layout::rows) {
                    auto synth_parity = [&](int tab_e, int tab_o, int ch_l, int ch_r) {
                        double acc_l[rank][4]{}, acc_r[rank][4]{};
                        auto run_mode = [&](int i, double a0, double a1, double a2, double a3,
                                            double a4, double a5, double a6, double a7) {
                            double yl[4]{}, yr[4]{};
                            int off = i * Layout::column_words;
                            dm16n8k16(yl[0], yl[1], yl[2], yl[3], a0, a1, a2, a3, a4, a5, a6, a7,
                                      sr0[off + ch_l], sr1[off + ch_l], sr2[off + ch_l],
                                      sr3[off + ch_l]);
                            if constexpr (!Split) {
                                dm16n8k16(yr[0], yr[1], yr[2], yr[3], a0, a1, a2, a3, a4, a5, a6, a7,
                                          sr0[off + ch_r], sr1[off + ch_r], sr2[off + ch_r],
                                          sr3[off + ch_r]);
                            }
                            if (!active) return;
#pragma unroll
                            for (int r = 0; r < rank; ++r) {
                                double c = coef(i, a, r);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    acc_l[r][q] += c * yl[q];
                                    acc_r[r][q] += c * yr[q];
                                }
                            }
                        };
                        {
                            double a0, a1, a2, a3, a4, a5, a6, a7;
                            load_phi_sy(tab_e, a, base, v0, a0, a1, a2, a3, a4, a5, a6, a7);
#pragma unroll
                            for (int i = 0; i < Cfg.ke; ++i)
                                run_mode(i, a0, a1, a2, a3, a4, a5, a6, a7);
                        }
                        if constexpr (Cfg.ko > 0) {
                            double a0, a1, a2, a3, a4, a5, a6, a7;
                            load_phi_sy(tab_o, a, base, v0, a0, a1, a2, a3, a4, a5, a6, a7);
                            run_mode(Cfg.ke, a0, a1, a2, a3, a4, a5, a6, a7);
                        }
                        if (!active) return;
                        if constexpr (Split) {
                            const int parity = ch_l / Layout::channel_words;
#pragma unroll
                            for (int r = 0; r < rank; ++r)
#pragma unroll
                                for (int q = 0; q < 4; ++q)
                                    incident[a][r][parity][q] += acc_l[r][q];
                        } else {
                            auto flush = [&](int v_idx, int h) {
                                if (v_idx >= m) return;
                                double *base_row = out_buf + (a * m + v_idx) * in_stride + 2 * t;
#pragma unroll
                                for (int r = 0; r < rank; ++r) {
                                    double *row = base_row + r * Layout::column_words;
                                    row[ch_l + 0] += acc_l[r][h];
                                    row[ch_l + 1] += acc_l[r][h + 1];
                                    row[ch_r + 0] += acc_r[r][h];
                                    row[ch_r + 1] += acc_r[r][h + 1];
                                }
                            };
                            flush(v0 + g, 0);
                            flush(v0 + g + 8, 2);
                        }
                    };
                    synth_parity(0, Cfg.phi_table(true, false), Layout::left_even, Layout::right_even);
                    synth_parity(1, Cfg.phi_table(true, true), Layout::left_odd, Layout::right_odd);
                }
            }
        }
        __syncwarp();
    }

    if (!active) return;
    if constexpr (Split) {
#pragma unroll
        for (int a = 0; a < 2; ++a) {
#pragma unroll
            for (int r = 0; r < rank; ++r) {
                const auto &even = incident[a][r][0], &odd = incident[a][r][1];
                store_channels<Cfg>(p, window, a, g, r, {{even[0], even[1]}, {odd[0], odd[1]}, {}, {}});
                store_channels<Cfg>(p, window, a, g + 8, r, {{even[2], even[3]}, {odd[2], odd[3]}, {}, {}});
            }
        }
    } else if constexpr (RegOut) {
        auto store_sp = [&](int a, const double (&le)[4], const double (&lo)[4],
                            const double (&re)[4], const double (&ro)[4]) {
            auto store_v = [&](int v, int h) {
                if (v >= m) return;
                store_channels<Cfg>(p, window, a, v, 0,
                                    {{le[h], le[h + 1]}, {lo[h], lo[h + 1]},
                                     {re[h], re[h + 1]}, {ro[h], ro[h + 1]}});
            };
            store_v(g, 0);
            store_v(g + 8, 2);
        };
        store_sp(0, ro0_le, ro0_lo, ro0_re, ro0_ro);
        if (p.na > 1) store_sp(1, ro1_le, ro1_lo, ro1_re, ro1_ro);
    } else {
        for (int u = g; u < total_u; u += 8) {
            int a = u / m, v = u - a * m;
            const double *row = out_buf + u * in_stride;
#pragma unroll
            for (int r = 0; r < rank; ++r) {
                int off = r * Layout::column_words + 2 * t;
                store_channels<Cfg>(p, window, a, v, r, Layout::load(row + off));
            }
        }
    }
#endif
}

// one-pass kernel using 128-bit Z shared staging across pole batches
template <UpwindCfg Cfg, bool Cached>
__global__ __launch_bounds__(PoleScratch<Cfg.order(), Cfg.rank>::threads,
                             PoleScratch<Cfg.order(), Cfg.rank>::blocks(Cached)) void sbp_upwind_zolotarev(Poles p) {
    constexpr int n = Cfg.order(), rank = Cfg.rank;
    using Layout = PoleScratch<n, rank>;
    constexpr int B = Layout::lanes, W = Layout::rows;
    extern __shared__ Z zolo_smem[];
    int lane = threadIdx.x, ty = threadIdx.y;
    int j = blockIdx.x * B + lane;
    int stride = p.chain.ns * p.chain.nk;
    const PoleWindow window = prepare_window<Cfg, W>(p, j, ty);
    const bool active = window.active();
    int m = Cfg.paired ? p.nv / 2 : p.nv;
    int total_u = p.na * m;
    auto coef = [&](int i, int a, int r) {
        return __ldg(p.coef + ((i * p.na + a) * rank + r) * stride + j);
    };
    if (!__any_sync(0xffffffffu, active)) return;

    double lam[n], one_plus[n];
    if (active) {
#pragma unroll
        for (int i = 0; i < n; ++i) {
            lam[i] = __ldg(p.lambda + i * stride + j);
            one_plus[i] = __ldg(p.one_plus + i * stride + j);
        }
    }

    Z *s_buf = zolo_smem;
    auto s_at = [&](int t, int i, int c) -> Z & {
        return s_buf[((t * n + i) * Layout::channels + c) * B + lane];
    };

    if constexpr (Cached) {
        Z *in_buf = zolo_smem + Layout::pole_words;
        Z *out_buf = in_buf + Layout::velocity_words(total_u);
        auto in_at = [&](int u, int r, int c) -> Z & {
            return in_buf[((u * rank + r) * Layout::channels + c) * B + lane];
        };
        auto out_at = [&](int u, int r, int c) -> Z & {
            return out_buf[((u * rank + r) * Layout::channels + c) * B + lane];
        };

        if (active) {
            for (int u = ty; u < total_u; u += W) {
                int a = u / m, v = u - a * m;
#pragma unroll
                for (int r = 0; r < rank; ++r) {
                    auto [xl_e, xl_o, xr_e, xr_o] = load_channels<Cfg>(p, window, j, a, v, r);
                    in_at(u, r, 0) = xl_e;
                    in_at(u, r, 1) = xl_o;
                    in_at(u, r, 2) = xr_e;
                    in_at(u, r, 3) = xr_o;
                    out_at(u, r, 0) = {};
                    out_at(u, r, 1) = {};
                    out_at(u, r, 2) = {};
                    out_at(u, r, 3) = {};
                }
            }
        }
        __syncthreads();

        int phi_species = p.count * m;
        int table_stride = p.na * phi_species;
        for (int base = 0; base < p.count; base += W) {
            int pole = base + ty;
            if (active && pole < p.count) {
                Z el[n]{}, ol[n]{}, er[n]{}, or_[n]{};
                for (int a = 0; a < p.na; ++a) {
                    Z ae_l[rank]{}, ao_l[rank]{}, ae_r[rank]{}, ao_r[rank]{};
                    Z oe_l{}, oo_l{}, oe_r{}, oo_r{};
                    double co[rank];
                    const double *pe0_p = p.phi + a * phi_species + pole * m;
                    if constexpr (Cfg.ko > 0) {
#pragma unroll
                        for (int r = 0; r < rank; ++r)
                            co[r] = coef(Cfg.ke, a, r);
                    }
                    const Z *in_p = in_buf + a * m * Layout::velocity_stride + lane;
                    for (int v = 0; v < m; ++v) {
                        double pe0 = __ldg(pe0_p + v);
                        double pe1 = __ldg(pe0_p + table_stride + v);
                        double po0 = 0.0, po1 = 0.0;
                        if constexpr (Cfg.ko > 0) {
                            po0 = __ldg(pe0_p + Cfg.phi_table(true, false) * table_stride + v);
                            po1 = __ldg(pe0_p + Cfg.phi_table(true, true) * table_stride + v);
                        }
#pragma unroll
                        for (int r = 0; r < rank; ++r) {
                            Z x0 = in_p[(r * 4 + 0) * B];
                            Z x1 = in_p[(r * 4 + 1) * B];
                            Z x2 = in_p[(r * 4 + 2) * B];
                            Z x3 = in_p[(r * 4 + 3) * B];
                            ae_l[r] = axpy(ae_l[r], pe0, x0);
                            ao_l[r] = axpy(ao_l[r], pe1, x1);
                            ae_r[r] = axpy(ae_r[r], pe0, x2);
                            ao_r[r] = axpy(ao_r[r], pe1, x3);
                            if constexpr (Cfg.ko > 0) {
                                double q0 = po0 * co[r], q1 = po1 * co[r];
                                oe_l = axpy(oe_l, q0, x0);
                                oo_l = axpy(oo_l, q1, x1);
                                oe_r = axpy(oe_r, q0, x2);
                                oo_r = axpy(oo_r, q1, x3);
                            }
                        }
                        in_p += Layout::velocity_stride;
                    }
#pragma unroll
                    for (int i = 0; i < Cfg.ke; ++i) {
#pragma unroll
                        for (int r = 0; r < rank; ++r) {
                            double c = coef(i, a, r);
                            el[i] = axpy(el[i], c, ae_l[r]);
                            ol[i] = axpy(ol[i], c, ao_l[r]);
                            er[i] = axpy(er[i], c, ae_r[r]);
                            or_[i] = axpy(or_[i], c, ao_r[r]);
                        }
                    }
                    if constexpr (Cfg.ko > 0) {
                        el[Cfg.ke] = axpy(el[Cfg.ke], 1.0, oe_l);
                        ol[Cfg.ke] = axpy(ol[Cfg.ke], 1.0, oo_l);
                        er[Cfg.ke] = axpy(er[Cfg.ke], 1.0, oe_r);
                        or_[Cfg.ke] = axpy(or_[Cfg.ke], 1.0, oo_r);
                    }
                }
                woodbury_both<Cfg>(p, j, pole, lam, one_plus, el, ol, er, or_);
#pragma unroll
                for (int i = 0; i < n; ++i) {
                    s_at(ty, i, 0) = el[i];
                    s_at(ty, i, 1) = ol[i];
                    s_at(ty, i, 2) = er[i];
                    s_at(ty, i, 3) = or_[i];
                }
            }
            __syncthreads();

            if (active) {
                int count_p = min(W, p.count - base);
                for (int u = ty; u < total_u; u += W) {
                    int a = u / m, v = u - a * m;
                    Z yl_e[n]{}, yl_o[n]{}, yr_e[n]{}, yr_o[n]{};
                    const double *pe0_p = p.phi + a * phi_species + base * m + v;
                    const Z *sp = s_buf + lane;
                    for (int t = 0; t < count_p; ++t) {
                        double pe0 = __ldg(pe0_p);
                        double pe1 = __ldg(pe0_p + table_stride);
#pragma unroll
                        for (int i = 0; i < Cfg.ke; ++i) {
                            yl_e[i] = axpy(yl_e[i], pe0, sp[(i * 4 + 0) * B]);
                            yl_o[i] = axpy(yl_o[i], pe1, sp[(i * 4 + 1) * B]);
                            yr_e[i] = axpy(yr_e[i], pe0, sp[(i * 4 + 2) * B]);
                            yr_o[i] = axpy(yr_o[i], pe1, sp[(i * 4 + 3) * B]);
                        }
                        if constexpr (Cfg.ko > 0) {
                            constexpr int i = Cfg.ke;
                            double po0 = __ldg(pe0_p + Cfg.phi_table(true, false) * table_stride);
                            double po1 = __ldg(pe0_p + Cfg.phi_table(true, true) * table_stride);
                            yl_e[i] = axpy(yl_e[i], po0, sp[(i * 4 + 0) * B]);
                            yl_o[i] = axpy(yl_o[i], po1, sp[(i * 4 + 1) * B]);
                            yr_e[i] = axpy(yr_e[i], po0, sp[(i * 4 + 2) * B]);
                            yr_o[i] = axpy(yr_o[i], po1, sp[(i * 4 + 3) * B]);
                        }
                        pe0_p += m;
                        sp += Layout::pole_stride;
                    }
#pragma unroll
                    for (int r = 0; r < rank; ++r) {
                        Z rl_e{}, rl_o{}, rr_e{}, rr_o{};
#pragma unroll
                        for (int i = 0; i < n; ++i) {
                            double c = coef(i, a, r);
                            rl_e = axpy(rl_e, c, yl_e[i]);
                            rl_o = axpy(rl_o, c, yl_o[i]);
                            rr_e = axpy(rr_e, c, yr_e[i]);
                            rr_o = axpy(rr_o, c, yr_o[i]);
                        }
                        Z o0 = out_at(u, r, 0), o1 = out_at(u, r, 1);
                        Z o2 = out_at(u, r, 2), o3 = out_at(u, r, 3);
                        out_at(u, r, 0) = {o0.x + rl_e.x, o0.y + rl_e.y};
                        out_at(u, r, 1) = {o1.x + rl_o.x, o1.y + rl_o.y};
                        out_at(u, r, 2) = {o2.x + rr_e.x, o2.y + rr_e.y};
                        out_at(u, r, 3) = {o3.x + rr_o.x, o3.y + rr_o.y};
                    }
                }
            }
            if (base + W < p.count) __syncthreads();
        }

        if (active) {
            for (int u = ty; u < total_u; u += W) {
                int a = u / m, v = u - a * m;
#pragma unroll
                for (int r = 0; r < rank; ++r) {
                    store_channels<Cfg>(p, window, a, v, r,
                                        {out_at(u, r, 0), out_at(u, r, 1),
                                         out_at(u, r, 2), out_at(u, r, 3)});
                }
            }
        }
        return;
    }

    // fallback for very large na * nv that exceed block shared memory
    auto phi_at = [&](int table, int a, int pole, int v) {
        return __ldg(p.phi + ((table * p.na + a) * p.count + pole) * m + v);
    };
    for (int base = 0; base < p.count; base += W) {
        int pole = base + ty;
        Z el[n]{}, ol[n]{}, er[n]{}, or_[n]{};
        for (int u0 = 0; u0 < total_u; u0 += W) {
            int u = u0 + ty;
            if (active && u < total_u) {
                int a = u / m, v = u - a * m;
                Z yl_e[n]{}, yl_o[n]{}, yr_e[n]{}, yr_o[n]{};
#pragma unroll
                for (int r = 0; r < rank; ++r) {
                    auto [xl_e, xl_o, xr_e, xr_o] = load_channels<Cfg>(p, window, j, a, v, r);
#pragma unroll
                    for (int i = 0; i < n; ++i) {
                        double c = coef(i, a, r);
                        yl_e[i] = axpy(yl_e[i], c, xl_e);
                        yl_o[i] = axpy(yl_o[i], c, xl_o);
                        yr_e[i] = axpy(yr_e[i], c, xr_e);
                        yr_o[i] = axpy(yr_o[i], c, xr_o);
                    }
                }
#pragma unroll
                for (int i = 0; i < n; ++i) {
                    s_at(ty, i, 0) = yl_e[i];
                    s_at(ty, i, 1) = yl_o[i];
                    s_at(ty, i, 2) = yr_e[i];
                    s_at(ty, i, 3) = yr_o[i];
                }
            }
            __syncthreads();
            if (active && pole < p.count) {
                int count_u = min(W, total_u - u0);
                for (int t = 0; t < count_u; ++t) {
                    int b = (u0 + t) / m, z = (u0 + t) - b * m;
#pragma unroll
                    for (int i = 0; i < n; ++i) {
                        double p0 = phi_at(Cfg.phi_table(i >= Cfg.ke, false), b, pole, z);
                        double p1 = phi_at(Cfg.phi_table(i >= Cfg.ke, true), b, pole, z);
                        el[i] = axpy(el[i], p0, s_at(t, i, 0));
                        ol[i] = axpy(ol[i], p1, s_at(t, i, 1));
                        er[i] = axpy(er[i], p0, s_at(t, i, 2));
                        or_[i] = axpy(or_[i], p1, s_at(t, i, 3));
                    }
                }
            }
            __syncthreads();
        }
        if (active && pole < p.count) {
            woodbury_both<Cfg>(p, j, pole, lam, one_plus, el, ol, er, or_);
#pragma unroll
            for (int i = 0; i < n; ++i) {
                s_at(ty, i, 0) = el[i];
                s_at(ty, i, 1) = ol[i];
                s_at(ty, i, 2) = er[i];
                s_at(ty, i, 3) = or_[i];
            }
        }
        __syncthreads();
        if (active) {
            int count_p = min(W, p.count - base);
            for (int u = ty; u < total_u; u += W) {
                int a = u / m, v = u - a * m;
                Z yl_e[n]{}, yl_o[n]{}, yr_e[n]{}, yr_o[n]{};
                for (int t = 0; t < count_p; ++t) {
#pragma unroll
                    for (int i = 0; i < n; ++i) {
                        double p0 = phi_at(Cfg.phi_table(i >= Cfg.ke, false), a, base + t, v);
                        double p1 = phi_at(Cfg.phi_table(i >= Cfg.ke, true), a, base + t, v);
                        yl_e[i] = axpy(yl_e[i], p0, s_at(t, i, 0));
                        yl_o[i] = axpy(yl_o[i], p1, s_at(t, i, 1));
                        yr_e[i] = axpy(yr_e[i], p0, s_at(t, i, 2));
                        yr_o[i] = axpy(yr_o[i], p1, s_at(t, i, 3));
                    }
                }
#pragma unroll
                for (int r = 0; r < rank; ++r) {
                    Z rl_e{}, rl_o{}, rr_e{}, rr_o{};
#pragma unroll
                    for (int i = 0; i < n; ++i) {
                        double c = coef(i, a, r);
                        rl_e = axpy(rl_e, c, yl_e[i]);
                        rl_o = axpy(rl_o, c, yl_o[i]);
                        rr_e = axpy(rr_e, c, yr_e[i]);
                        rr_o = axpy(rr_o, c, yr_o[i]);
                    }
                    store_channels<Cfg>(p, window, a, v, r, {rl_e, rl_o, rr_e, rr_o}, base != 0);
                }
            }
        }
        if (base + W < p.count) __syncthreads();
    }
}

ffi::Error project(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    Layout layout{args, rets, attrs};
    auto g = layout.input<Z>();
    auto psi = layout.input<Z>();
    auto apar = layout.input<Z>();
    auto bessel = layout.input<double>();
    auto vfac = layout.input<double>();
    auto amplitude = layout.input<double>();
    auto maxwell = layout.input<double>();
    auto basis = layout.input<double>();
    auto links = layout.input<int>();
    auto hl = layout.output();
    auto hr = layout.output();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid SBP project arguments");
    auto shape = layout.shape(g);
    if (shape.size() != 6 || layout.shape(basis).size() != 6)
        return ffi::Error::InvalidArgument("invalid SBP projection dimensions");
    int na = shape[0], nv = shape[1], nm = shape[2], ns = shape[3], rank = layout.shape(basis)[2];
    size_t nk = size_t(shape[4]) * shape[5], stride = ns * nk, cells = size_t(na) * nv * nm * ns;
    if (!nk || ns < sbp::min_cells || na < 1 || nv < 1 ||
        size_t(na) * nv > SmResources::max_grid_yz || nm < 1 || cells > INT_MAX ||
        size_t(na) * nm * stride > INT_MAX || (rank != 1 && rank != 2) ||
        layout.size(links) != 2 * nk || layout.size(psi) != na * nm * stride ||
        (layout.size(vfac) &&
         (layout.size(vfac) != size_t(na) * nv || layout.size(bessel) != na * nm * stride ||
          layout.size(apar) != stride)) ||
        layout.size(amplitude) != cells || layout.size(maxwell) != cells ||
        layout.size(basis) != na * nm * rank * stride ||
        layout.size(hl) != na * nv * rank * stride ||
        layout.size(hr) != layout.size(hl))
        return ffi::Error::InvalidArgument("inconsistent SBP projection buffers");
    auto [strips, tile] = StripPlan::balance(ns, ProjectTile::max_rows);
    int nk_blocks = divide_up(nk, ProjectTile::modes);
    if (nk_blocks > SmResources::max_grid_yz || size_t(na) * strips > SmResources::max_grid_yz)
        return ffi::Error::InvalidArgument("unsupported SBP projection grid");
    size_t smem_bytes = ProjectTile::bytes(tile);
    auto run = [&]<int Rank, bool HasSkin>() {
        auto bind = [=](Buffers b) {
            Projection<HasSkin> p{{links(b), ns, int(nk)}, g(b), psi(b), amplitude(b), maxwell(b),
                                  basis(b), {}, {}, {}, hl(b), hr(b), nm, nv, na};
            if constexpr (HasSkin) {
                p.apar.value = apar(b);
                p.bessel.value = bessel(b);
                p.vfac.value = vfac(b);
            }
            return p;
        };
        Launch launch{dim3(nv, nk_blocks, na * strips), dim3(ProjectTile::modes, tile), smem_bytes};
        return prepare(submit, launch, sbp_upwind_project<Rank, HasSkin>, bind);
    };
    return launch_status(specialize([&]<bool Two, bool Skin>() {
        return run.template operator()<Two ? 2 : 1, Skin>();
    }, rank == 2, layout.size(vfac) != 0));
}

ffi::Error zolotarev(Submit& submit, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attrs) {
    Layout layout{args, rets, attrs};
    const int paired = layout.integer(attr::paired);
    auto hl = layout.input<Z>();
    auto hr = layout.input<Z>();
    auto coef = layout.input<double>();
    auto lambda = layout.input<double>();
    auto one_plus = layout.input<double>();
    auto omega = layout.input<double>();
    auto phi = layout.input<double>();
    auto gram = layout.input<double>();
    auto links = layout.input<int>();
    auto ol = layout.output();
    auto on = layout.output();
    if (!layout.complete()) return ffi::Error::InvalidArgument("invalid SBP zolotarev arguments");
    auto shape = layout.shape(hl);
    if (shape.size() != 6 || layout.shape(coef).size() != 6 || layout.shape(phi).size() != 4 ||
        layout.shape(gram).size() != 3)
        return ffi::Error::InvalidArgument("invalid SBP pole dimensions");
    int na = shape[0], nv = shape[1], rank = shape[2], ns = shape[3];
    size_t nk = size_t(shape[4]) * shape[5], stride = ns * nk, count = layout.size(omega);
    int n = layout.shape(coef)[0], ko = layout.shape(phi)[0] == 4, ke = n - ko;
    int tables = gram_count(ko, paired);
    int m = paired ? nv / 2 : nv;
    if (na < 1 || nv < 1 || !nk || ns < sbp::min_cells || !count || (rank != 1 && rank != 2) ||
        (ke != 1 && ke != 2) || rank > ke || n * na * rank * stride > INT_MAX ||
        size_t(na) * nv > SmResources::max_grid_yz || layout.size(links) != 2 * nk ||
        layout.size(coef) != n * na * rank * stride || layout.size(lambda) != n * stride ||
        layout.size(one_plus) != n * stride ||
        m < 1 || layout.shape(phi)[0] != 2 * (1 + ko) || layout.shape(phi)[1] != na ||
        layout.shape(phi)[2] != count || layout.shape(phi)[3] != m ||
        layout.shape(gram)[0] != tables || layout.shape(gram)[1] != na ||
        layout.size(phi) > INT_MAX || layout.size(gram) != tables * na * count ||
        layout.size(hr) != layout.size(hl) || layout.size(ol) != layout.size(hl) ||
        layout.size(on) != layout.size(hl))
        return ffi::Error::InvalidArgument("inconsistent SBP pole buffers");
    auto bind = [=](Buffers b) {
        return Poles{{links(b), ns, int(nk)}, hl(b), hr(b), coef(b), lambda(b), one_plus(b),
                     omega(b), phi(b), gram(b), ol(b), on(b), na, nv, int(count)};
    };
    SharedMemory shared{};
    auto err = device_memory(shared);
    if (err != cudaSuccess) return launch_status(err);

    auto launch = [&]<UpwindCfg Cfg>() -> cudaError_t {
        using Dmma = DmmaScratch<Cfg.order(), Cfg.rank>;
        using ScalarTile = PoleScratch<Cfg.order(), Cfg.rank>;
        const int velocities = na * m;
        // check the compiled PTX target for the DMMA body
        cudaFuncAttributes attr{};
        auto status = cudaFuncGetAttributes(&attr, sbp_upwind_zolotarev_dmma<Cfg, false>);
        if (status != cudaSuccess) return status;
        if (attr.ptxVersion >= Dmma::min_ptx) {
            const int blocks = divide_up(stride, Dmma::cells);
            if constexpr (Cfg.rank == 1) {
                if (Dmma::register_output(na, m)) {
                    const size_t bytes = Dmma::template bytes<true>(velocities);
                    return prepare(submit, Launch{dim3(blocks), Dmma::threads, bytes, shared.per_block},
                                   sbp_upwind_zolotarev_dmma<Cfg, true>, bind);
                }
            }
            if constexpr (Cfg.rank == 2 && Cfg.paired) {
                using Split = DmmaScratch<Cfg.order(), Cfg.rank, true>;
                if (nv % 2 == 0 && Split::register_output(na, m)) {
                    const size_t bytes = Split::template bytes<true>(velocities);
                    return prepare(submit, Launch{dim3(blocks, 2), Split::threads, bytes, shared.per_block},
                                   sbp_upwind_zolotarev_dmma<Cfg, true>, bind);
                }
            }
            const size_t bytes = Dmma::template bytes<false>(velocities);
            if (bytes <= shared.per_block)
                return prepare(submit, Launch{dim3(blocks), Dmma::threads, bytes, shared.per_block},
                               sbp_upwind_zolotarev_dmma<Cfg, false>, bind);
        }

        dim3 grid(divide_up(stride, ScalarTile::lanes));
        dim3 block(ScalarTile::lanes, ScalarTile::rows);
        const size_t cached_bytes = ScalarTile::template bytes<true>(velocities);
        if (cached_bytes <= shared.per_block)
            return prepare(submit, Launch{grid, block, cached_bytes, shared.per_block},
                           sbp_upwind_zolotarev<Cfg, true>, bind);
        return prepare(submit, Launch{grid, block, ScalarTile::template bytes<false>(velocities), shared.per_block},
                       sbp_upwind_zolotarev<Cfg, false>, bind);
    };
    auto run = [&]<int Ke, int Ko, int Rank>() {
        if (paired) return launch.template operator()<UpwindCfg{Ke, Ko, Rank, true}>();
        return launch.template operator()<UpwindCfg{Ke, Ko, Rank, false}>();
    };
    auto dispatch = [&]<int Ko>() {
        if (ke == 1) return run.template operator()<1, Ko, 1>();
        if (rank == 1) return run.template operator()<2, Ko, 1>();
        return run.template operator()<2, Ko, 2>();
    };
    return launch_status(ko ? dispatch.template operator()<1>() : dispatch.template operator()<0>());
}
} // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_upwind_project_ffi_initialize, initialize<project>, bind_initialize());
XLA_FFI_DEFINE_HANDLER_SYMBOL(sbp_upwind_zolotarev_ffi_initialize, initialize<zolotarev>, bind_initialize());
