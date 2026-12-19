// Poisson bracket: cuFFT column passes along mrad on the retained ky columns only, with the
// inverse row transform, the bracket and the forward real row transform fused in cuFFTDx kernels.
//
//   P1   cuFFT C2C inverse along mrad, A = [mrad][planes][2 nky - 1], packed by a load callback (FP64,
//        or FP32 with fused) or by an explicit pack kernel
//   rows cuFFTDx: potential rows -> real space; df row pairs -> inverse, bracket, 2-for-1 forward
//   P3   cuFFT C2C forward along mrad, B = [mrad][b_df][nky], unpacked to [b_df, nkx, nky] by a store
//        callback (FP64, or FP32 with fused) or by an explicit unpack kernel; a callback cuFFT skips
//        runs as the explicit kernel instead

#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include "xla/ffi/api/ffi.h"
#include <cuda_runtime.h>
#include <cufft.h>
#include <cufftXt.h>
#include <cufftdx.hpp>

#include "columns.cuh"
#include "gyx_dx_config.h"

extern unsigned long long column_load_fatbin[], column_store_fatbin[];
extern const size_t column_load_bytes, column_store_bytes;

namespace xla_ffi = xla::ffi;

namespace {

template <unsigned... Ns> struct IntList {};
using Archs = IntList<GYX_DX_ARCHS>;
using Sizes = IntList<GYX_DX_SIZES>;

template <class T> struct Precision;
template <> struct Precision<float> {
    using cplx = float2;
    static constexpr cudaDataType data_type = CUDA_C_32F;
    static constexpr cufftXtCallbackType load_type = CUFFT_CB_LD_COMPLEX;
    static constexpr cufftXtCallbackType store_type = CUFFT_CB_ST_COMPLEX;
    static constexpr const char* load_name = "load_mixed";
    static constexpr const char* store_name = "store_mixed";
};
template <> struct Precision<double> {
    using cplx = double2;
    static constexpr cudaDataType data_type = CUDA_C_64F;
    static constexpr cufftXtCallbackType load_type = CUFFT_CB_LD_COMPLEX_DOUBLE;
    static constexpr cufftXtCallbackType store_type = CUFFT_CB_ST_COMPLEX_DOUBLE;
    static constexpr const char* load_name = "load_fp64";
    static constexpr const char* store_name = "store_fp64";
};

template <class T>
struct RowArgs {
    const typename Precision<T>::cplx* a;      // [mrad][n_planes][2 nky - 1]
    typename Precision<T>::cplx*       preal;  // [mrad][b_pot][N] real-space potential rows
    typename Precision<T>::cplx*       b;      // [mrad][b_df][nky]
    const double* dum_s;
    const double* vfac;
    int mrad, n_planes, b_df, b_pot, b_phi, b_sp, b_inner, nv, nspec, nky, em;
    T scale;
};

template <unsigned Arch, unsigned N, class T>
struct Desc {
    using Base = decltype(cufftdx::Size<N>() + cufftdx::Precision<T>() +
                          cufftdx::Type<cufftdx::fft_type::c2c>() + cufftdx::Block() + cufftdx::SM<Arch>());
    using Probe = decltype(Base() + cufftdx::Direction<cufftdx::fft_direction::inverse>() +
                           cufftdx::FFTsPerBlock<1>());
};

template <unsigned Arch, unsigned N, class T>
struct Fft {
    using Base = typename Desc<Arch, N, T>::Base;
    using Probe = typename Desc<Arch, N, T>::Probe;
    static constexpr unsigned fpb = Probe::block_dim.x >= 128 ? 1 : 128 / Probe::block_dim.x;
    using Inv = decltype(Base() + cufftdx::Direction<cufftdx::fft_direction::inverse>() +
                         cufftdx::ElementsPerThread<Probe::elements_per_thread>() + cufftdx::FFTsPerBlock<fpb>());
    using Fwd = decltype(Base() + cufftdx::Direction<cufftdx::fft_direction::forward>() +
                         cufftdx::ElementsPerThread<Probe::elements_per_thread>() + cufftdx::FFTsPerBlock<fpb>());
    using C = typename Inv::value_type;
    static constexpr size_t fft_smem =
        Inv::shared_memory_size > Fwd::shared_memory_size ? Inv::shared_memory_size : Fwd::shared_memory_size;
    static constexpr size_t smem_pot = fft_smem;
    static constexpr size_t exchange = (size_t)fpb * N * sizeof(C);
    static constexpr size_t smem_df = ((fft_smem + 15) / 16) * 16 + exchange;
    static constexpr size_t smem_es32 = fft_smem > exchange ? fft_smem : exchange;
};

// expand a retained-column row into the cuFFTDx thread layout (zeros in the dealiased ky band)
template <class Inv, unsigned N, class C, class Cplx>
__device__ __forceinline__ void load_row(C* x, const Cplx* src, int nky)
{
    for (unsigned e = 0; e < Inv::elements_per_thread; ++e) {
        const int j = (int)(threadIdx.x + e * Inv::stride);
        int jj = -1;
        if (j < nky) jj = j;
        else if (j > (int)N - nky && j < (int)N) jj = j - ((int)N - 2 * nky + 1);
        const Cplx v = jj >= 0 ? src[jj] : Cplx{0, 0};
        x[e] = C{v.x, v.y};
    }
}

template <unsigned Arch, unsigned N, class T>
__global__ __launch_bounds__(Fft<Arch, N, T>::Inv::max_threads_per_block)
void pot_rows_kernel(const RowArgs<T> args)
{
#if defined(__CUDA_ARCH__)
    if constexpr (Arch == __CUDA_ARCH__) {
        using F = Fft<Arch, N, T>;
        using Inv = typename F::Inv;
        using C = typename F::C;
        using Cplx = typename Precision<T>::cplx;
        extern __shared__ __align__(16) unsigned char smem[];
        const int n_rows = args.mrad * args.b_pot;
        int row = (int)(blockIdx.x * Inv::ffts_per_block + threadIdx.y);
        const bool live = row < n_rows;
        if (!live) row = 0;
        const int i = row / args.b_pot, pb = row - i * args.b_pot;
        C x[Inv::storage_size];
        load_row<Inv, N>(x, args.a + ((size_t)i * args.n_planes + args.b_df + pb) * (2 * args.nky - 1),
                            args.nky);
        Inv().execute(x, reinterpret_cast<C*>(smem));
        if (live) {
            Cplx* dst = args.preal + ((size_t)i * args.b_pot + pb) * N;
            for (unsigned e = 0; e < Inv::elements_per_thread; ++e) {
                const unsigned j = threadIdx.x + e * Inv::stride;
                if (j < N) dst[j] = Cplx{x[e].x, x[e].y};
            }
        }
    }
#endif
}

template <unsigned Arch, unsigned N, class T, bool Es32 = false>
__global__ __launch_bounds__(Fft<Arch, N, T>::Inv::max_threads_per_block)
void df_rows_kernel(const RowArgs<T> args)
{
#if defined(__CUDA_ARCH__)
    if constexpr (Arch == __CUDA_ARCH__) {
        const int nky = Es32 ? 32 : args.nky;
        const bool em = !Es32 && args.em;
        using F = Fft<Arch, N, T>;
        using Inv = typename F::Inv;
        using Fwd = typename F::Fwd;
        using C = typename F::C;
        using Cplx = typename Precision<T>::cplx;
        extern __shared__ __align__(16) unsigned char smem[];
        C* fft_smem = reinterpret_cast<C*>(smem);

        // Pad the last pair locally. All lanes must still enter both FFTs.
        const int pairs_per_row = (args.b_df + 1) / 2;
        const int n_pairs = args.mrad * pairs_per_row;
        int pair = (int)(blockIdx.x * Inv::ffts_per_block + threadIdx.y);
        const bool live = pair < n_pairs;
        if (!live) pair = 0;
        const int i = pair / pairs_per_row;
        const int gb0 = 2 * (pair - i * pairs_per_row);
        const int n_cols = 2 * nky - 1;

        // bracket rows of the two planes gb0, gb0 + 1, packed as the real/imag part of one row
        C z[Inv::storage_size];
        for (int q = 0; q < 2; ++q) {
            const int gb = gb0 + q < args.b_df ? gb0 + q : gb0;
            C x[Inv::storage_size];
            load_row<Inv, N>(x, args.a + ((size_t)i * args.n_planes + gb) * n_cols, nky);
            Inv().execute(x, fft_smem);
            const int pidx = (gb / args.b_sp) * args.b_inner + gb % args.b_inner;
            const Cplx* pa = args.preal + ((size_t)i * args.b_pot + pidx) * N;
            const Cplx* pv = pa + (size_t)args.b_phi * N;
            const T w = em ? (T)args.vfac[(gb / args.b_sp) * args.nv + (gb % args.b_sp) / args.b_inner] : T(0);
            const T dum = (T)args.dum_s[gb % args.nspec];
            for (unsigned e = 0; e < Inv::elements_per_thread; ++e) {
                const unsigned j = threadIdx.x + e * Inv::stride;
                T br = T(0);
                if (j < N) {
                    Cplx p = pa[j];
                    if (em) {
                        const Cplx pq = pv[j];
                        p = Cplx{p.x + w * pq.x, p.y + w * pq.y};
                    }
                    br = args.scale * dum * (p.x * x[e].y - p.y * x[e].x);
                }
                if (q == 0) z[e].x = br; else z[e].y = gb0 + 1 < args.b_df ? br : T(0);
            }
        }
        Fwd().execute(z, fft_smem);
        // The 96-point electrostatic kernel can fit three blocks per SM if the
        // split reuses FFT scratch. Every warp must finish its FFT reads first.
        if constexpr (Es32) __syncthreads();
        constexpr size_t offset = Es32 ? 0 : ((F::fft_smem + 15) / 16) * 16;
        C* xch = reinterpret_cast<C*>(smem + offset) + threadIdx.y * N;

        // Hermitian split X[k] = (Z[k] + conj Z[N-k]) / 2, Y[k] = (Z[k] - conj Z[N-k]) / 2i
        for (unsigned e = 0; e < Inv::elements_per_thread; ++e) {
            const unsigned j = threadIdx.x + e * Inv::stride;
            if (j < N) xch[j] = z[e];
        }
        __syncthreads();
        if (live) {
            Cplx* out0 = args.b + ((size_t)i * args.b_df + gb0) * nky;
            Cplx* out1 = out0 + nky;
            for (unsigned e = 0; e < Inv::elements_per_thread; ++e) {
                const int k = (int)(threadIdx.x + e * Inv::stride);
                if (k < nky) {
                    const C zk = xch[k];
                    const C zm = xch[(N - k) % N];
                    out0[k] = Cplx{T(0.5) * (zk.x + zm.x), T(0.5) * (zk.y - zm.y)};
                    if (gb0 + 1 < args.b_df) out1[k] = Cplx{T(0.5) * (zk.y + zm.y), T(0.5) * (zm.x - zk.x)};
                }
            }
        }
    }
#endif
}

template <unsigned Arch, unsigned N, class T>
cudaError_t launch_rows(const RowArgs<T>& args, cudaStream_t stream)
{
    using F = Fft<Arch, N, T>;
    const unsigned fpb = F::Inv::ffts_per_block;
    cudaError_t err;
    if ((err = cudaFuncSetAttribute(pot_rows_kernel<Arch, N, T>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)F::smem_pot)) != cudaSuccess)
        return err;
    auto df_kernel = df_rows_kernel<Arch, N, T>;
    size_t df_smem = F::smem_df;
    if constexpr (N == 96 && std::is_same_v<T, float>) {
        if (args.nky == 32 && !args.em) {
            df_kernel = df_rows_kernel<Arch, N, T, true>;
            df_smem = F::smem_es32;
        }
    }
    if ((err = cudaFuncSetAttribute(df_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)df_smem)) != cudaSuccess)
        return err;
    const unsigned pot_rows = (unsigned)args.mrad * args.b_pot;
    const unsigned pairs = (unsigned)args.mrad * ((args.b_df + 1) / 2);
    pot_rows_kernel<Arch, N, T><<<(pot_rows + fpb - 1) / fpb, F::Inv::block_dim, F::smem_pot, stream>>>(args);
    df_kernel<<<(pairs + fpb - 1) / fpb, F::Inv::block_dim, df_smem, stream>>>(args);
    return cudaGetLastError();
}

template <class T, unsigned Arch, unsigned N, unsigned... Ns>
bool dispatch_size(unsigned mphi, const RowArgs<T>* args, cudaStream_t stream, cudaError_t* err)
{
    // sizes cuFFTDx runs only with a global workspace get no row kernels
    if constexpr (!Desc<Arch, N, T>::Probe::requires_workspace) {
        if (mphi == N) {
            if (args) *err = launch_rows<Arch, N, T>(*args, stream);
            return true;
        }
    }
    if constexpr (sizeof...(Ns) > 0) return dispatch_size<T, Arch, Ns...>(mphi, args, stream, err);
    return false;
}

template <class T, unsigned Arch, unsigned... Ns>
bool dispatch_size_list(IntList<Ns...>, unsigned mphi, const RowArgs<T>* args, cudaStream_t stream,
                           cudaError_t* err)
{
    return dispatch_size<T, Arch, Ns...>(mphi, args, stream, err);
}

// run (or, with args == nullptr, only check) the row kernels for the device architecture and mphi
template <class T, unsigned A, unsigned... As>
bool dispatch(unsigned arch, unsigned mphi, const RowArgs<T>* args, cudaStream_t stream, cudaError_t* err)
{
    if (arch == A) return dispatch_size_list<T, A>(Sizes{}, mphi, args, stream, err);
    if constexpr (sizeof...(As) > 0) return dispatch<T, As...>(arch, mphi, args, stream, err);
    return false;
}

template <class T, unsigned... As>
bool dispatch_list(IntList<As...>, unsigned arch, unsigned mphi, const RowArgs<T>* args,
                      cudaStream_t stream, cudaError_t* err)
{
    return dispatch<T, As...>(arch, mphi, args, stream, err);
}

template <class T>
__global__ void col_pack_kernel(typename Precision<T>::cplx* a, const ColumnInput ci, unsigned long long n)
{
    for (unsigned long long k = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; k < n;
         k += (unsigned long long)gridDim.x * blockDim.x) {
        a[k] = pack_column<T, typename Precision<T>::cplx>(k, ci);
    }
}

template <class T>
__global__ void unpack_kernel(const typename Precision<T>::cplx* __restrict__ b, const ColumnOutput si,
                                 const int* __restrict__ jind)
{
    // one thread per packed output element (gb, i_pack, k), k fastest
    const size_t n = (size_t)si.n_df * si.nkx * si.nky;
    for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < n; t += (size_t)gridDim.x * blockDim.x) {
        const int k = (int)(t % si.nky);
        const size_t r = t / si.nky;
        const int i_pack = (int)(r % si.nkx);
        const int gb = (int)(r / si.nkx);
        const typename Precision<T>::cplx v = b[((size_t)__ldg(&jind[i_pack]) * si.n_df + gb) * si.nky + k];
        unpack_column(t, i_pack, k, v, si);
    }
}

unsigned device_arch(int device)
{
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    return (unsigned)(major * 100 + minor * 10);
}

struct PlanKey {
    int device;
    cudaStream_t stream;
    int b_df, b_pot, mrad, mphi, nkx, nky, em, fp64, fused;
    auto fields() const {
        return std::tie(device, stream, b_df, b_pot, mrad, mphi, nkx, nky, em, fp64, fused);
    }
    bool operator<(const PlanKey& other) const { return fields() < other.fields(); }
};

struct PlanState {
    cufftHandle plan_col = 0, plan_out = 0;
    void *a = nullptr, *preal = nullptr, *b = nullptr;
    ColumnInput* d_col = nullptr;
    ColumnOutput* d_store = nullptr;
    void *d_col_ptr = nullptr, *d_store_ptr = nullptr;
    bool explicit_pack = false;    // P1 packed by col_pack_kernel instead of the load callback
    bool explicit_unpack = false;  // P3 unpacked by unpack_kernel instead of the store callback
    ~PlanState() {
        if (plan_col) cufftDestroy(plan_col);
        if (plan_out) cufftDestroy(plan_out);
        if (a) cudaFree(a);
        if (preal) cudaFree(preal);
        if (b) cudaFree(b);
        if (d_col) cudaFree(d_col);
        if (d_store) cudaFree(d_store);
    }
};

static std::map<PlanKey, std::unique_ptr<PlanState>> g_cache;
static std::mutex g_mutex;
static void (*g_warn)(const char*) = nullptr;

#define CHECK_CUDA(call) do { cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) return xla_ffi::Error::Internal(std::string("CUDA ") + cudaGetErrorString(err_)); \
} while (0)
#define CHECK_CUFFT(call) do { cufftResult res_ = (call); \
    if (res_ != CUFFT_SUCCESS) return xla_ffi::Error::Internal(std::string("cuFFT code ") + std::to_string((int)res_)); \
} while (0)

template <class T, bool raw = false>
xla_ffi::Error BracketImpl(
    cudaStream_t stream,
    xla_ffi::Buffer<xla_ffi::DataType::C128> df,
    xla_ffi::Buffer<xla_ffi::DataType::C128> phi,
    xla_ffi::Buffer<xla_ffi::DataType::F64>  kx,
    xla_ffi::Buffer<xla_ffi::DataType::F64>  ky,
    xla_ffi::Buffer<xla_ffi::DataType::S32>  jind,
    xla_ffi::Buffer<xla_ffi::DataType::S32>  inverse_jind,
    xla_ffi::Buffer<xla_ffi::DataType::F64>  dum_s,
    xla_ffi::Buffer<xla_ffi::DataType::F64>  vfac,
    xla_ffi::Result<xla_ffi::Buffer<raw ? xla_ffi::DataType::C64 : xla_ffi::DataType::C128>> out,
    int32_t batch, int32_t mrad, int32_t mphi, int32_t nkx, int32_t nky, int32_t nspec,
    int32_t ixzero, int32_t iyzero, int32_t nsp, int32_t nv, int32_t b_inner, int32_t em,
    double out_scale, int32_t fused)
{
    using Out = std::conditional_t<raw, float2, double2>;
    using Cplx = typename Precision<T>::cplx;
    constexpr bool fp64 = sizeof(T) == 8;
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    const unsigned arch = device_arch(device);

    if (nkx <= 0 || nky <= 0 || mrad < nkx || nv <= 0 || nspec <= 0 || batch <= 0)
        return xla_ffi::Error::InvalidArgument("bracket: invalid dimensions");
    const int b_df = batch * nspec;
    size_t phi_elems = 1;
    for (auto d : phi.dimensions()) phi_elems *= d;
    const int b_pot = (int)(phi_elems / ((size_t)nkx * nky));
    const int b_phi = em ? b_pot / 2 : b_pot;
    if (b_df <= 0 || nsp <= 0 || b_inner <= 0 || mphi < 3 * nky - 2 ||
        !dispatch_list<T>(Archs{}, arch, (unsigned)mphi, nullptr, stream, nullptr))
        return xla_ffi::Error(XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "bracket: no row kernel for mphi " + std::to_string(mphi) + ", SM " + std::to_string(arch) + ", "
            + std::to_string(b_df) + " planes");
    if (b_df % nsp != 0 || (b_df / nsp) % b_inner != 0 || b_phi != nsp * b_inner || (em && b_pot != 2 * b_phi))
        return xla_ffi::Error(XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "bracket: potential planes inconsistent with nsp/b_inner");
    const int b_sp = b_df / nsp;
    const int n_planes = b_df + b_pot;
    const int n_cols = 2 * nky - 1;
    const size_t n_a = (size_t)mrad * n_planes * n_cols;

    PlanKey key = {device, stream, b_df, b_pot, mrad, mphi, nkx, nky, em, fp64, fused};
    std::lock_guard<std::mutex> lock(g_mutex);
    auto& cached = g_cache[key];
    PlanState* s = cached.get();

    ColumnInput h_col = {(const double2*)df.typed_data(), (const double2*)phi.typed_data(),
                         kx.typed_data(), ky.typed_data(), inverse_jind.typed_data(),
                         mrad, nkx, nky, b_df, n_planes, n_cols};
    ColumnOutput h_store = {out->typed_data(), inverse_jind.typed_data(),
                            b_df, nkx, nky, ixzero, iyzero, raw, out_scale};

    if (!s) {
        auto pending = std::make_unique<PlanState>();
        s = pending.get();
        CHECK_CUDA(cudaMalloc(&s->a, n_a * sizeof(Cplx)));
        CHECK_CUDA(cudaMalloc(&s->preal, (size_t)mrad * b_pot * mphi * sizeof(Cplx)));
        CHECK_CUDA(cudaMalloc(&s->b, (size_t)mrad * b_df * nky * sizeof(Cplx)));
        const bool callbacks = fp64 || fused;
        if (callbacks) {
            CHECK_CUDA(cudaMalloc(&s->d_col, sizeof(ColumnInput)));
            CHECK_CUDA(cudaMalloc(&s->d_store, sizeof(ColumnOutput)));
            s->d_col_ptr = s->d_col;
            s->d_store_ptr = s->d_store;
        }

        long long n_ll[1] = {mrad};
        long long emb[1] = {mrad};
        size_t ws = 0;
        auto make_plan = [&](cufftHandle* plan, long long stride, const char* cb_name, const void* fatbin,
                             size_t bytes, cufftXtCallbackType cb_type, void** info) -> xla_ffi::Error {
            CHECK_CUFFT(cufftCreate(plan));
            if (cb_name)
                CHECK_CUFFT(cufftXtSetJITCallback(*plan, cb_name, (void*)fatbin, bytes, cb_type, info));
            CHECK_CUFFT(cufftXtMakePlanMany(*plan, 1, n_ll, emb, stride, 1, Precision<T>::data_type,
                emb, stride, 1, Precision<T>::data_type, stride, &ws, Precision<T>::data_type));
            CHECK_CUFFT(cufftSetStream(*plan, stream));
            return xla_ffi::Error::Success();
        };
        // cuFFT can skip a callback silently: a NaN-filled probe that stays NaN switches to the explicit kernel
        auto ends_finite = [&](const auto* buf, size_t n, bool* ok) -> xla_ffi::Error {
            std::remove_const_t<std::remove_pointer_t<decltype(buf)>> v[2];
            CHECK_CUDA(cudaMemcpyAsync(&v[0], buf, sizeof(v[0]), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(&v[1], buf + n - 1, sizeof(v[1]), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            *ok = std::isfinite((double)v[0].x) && std::isfinite((double)v[1].x);
            return xla_ffi::Error::Success();
        };
        bool ok = false;
        xla_ffi::Error e = xla_ffi::Error::Success();
        s->explicit_pack = s->explicit_unpack = !callbacks;

        const long long col_stride = (long long)n_planes * n_cols;
        if ((e = make_plan(&s->plan_col, col_stride, callbacks ? Precision<T>::load_name : nullptr,
                           column_load_fatbin, column_load_bytes,
                           Precision<T>::load_type, &s->d_col_ptr)).failure())
            return e;
        if (callbacks) {
            CHECK_CUDA(cudaMemcpyAsync(s->d_col, &h_col, sizeof(ColumnInput), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(s->a, 0xFF, n_a * sizeof(Cplx), stream));
            CHECK_CUFFT(cufftXtExec(s->plan_col, s->a, s->a, CUFFT_INVERSE));
            if ((e = ends_finite((const Cplx*)s->a, n_a, &ok)).failure()) return e;
            if (!ok) {
                CHECK_CUFFT(cufftDestroy(s->plan_col));
                s->plan_col = 0;
                e = make_plan(&s->plan_col, col_stride, nullptr, nullptr, 0, Precision<T>::load_type, nullptr);
                if (e.failure()) return e;
                s->explicit_pack = true;
                if (g_warn) g_warn("bracket: cuFFT skipped the pack callback, the explicit pack kernel runs");
            }
        }

        const long long out_stride = (long long)b_df * nky;
        const size_t n_out = (size_t)b_df * nkx * nky;
        if ((e = make_plan(&s->plan_out, out_stride, callbacks ? Precision<T>::store_name : nullptr,
                           column_store_fatbin, column_store_bytes,
                           Precision<T>::store_type, &s->d_store_ptr)).failure())
            return e;
        if (callbacks) {
            CHECK_CUDA(cudaMemcpyAsync(s->d_store, &h_store, sizeof(ColumnOutput), cudaMemcpyHostToDevice,
                                          stream));
            CHECK_CUDA(cudaMemsetAsync(s->b, 0, (size_t)mrad * b_df * nky * sizeof(Cplx), stream));
            CHECK_CUDA(cudaMemsetAsync(h_store.out, 0xFF, n_out * sizeof(Out), stream));
            CHECK_CUFFT(cufftXtExec(s->plan_out, s->b, s->b, CUFFT_FORWARD));
            if ((e = ends_finite((const Out*)h_store.out, n_out, &ok)).failure()) return e;
            if (!ok) {
                CHECK_CUFFT(cufftDestroy(s->plan_out));
                s->plan_out = 0;
                e = make_plan(&s->plan_out, out_stride, nullptr, nullptr, 0, Precision<T>::store_type, nullptr);
                if (e.failure()) return e;
                s->explicit_unpack = true;
                if (g_warn) g_warn("bracket: cuFFT skipped the unpack callback, the explicit unpack kernel runs");
            }
        }
        cached = std::move(pending);
    }

    if (!s->explicit_pack)
        CHECK_CUDA(cudaMemcpyAsync(s->d_col, &h_col, sizeof(ColumnInput), cudaMemcpyHostToDevice, stream));
    if (!s->explicit_unpack)
        CHECK_CUDA(cudaMemcpyAsync(s->d_store, &h_store, sizeof(ColumnOutput), cudaMemcpyHostToDevice, stream));

    if (s->explicit_pack) {
        const unsigned long long blocks = (n_a + 255) / 256;
        col_pack_kernel<T><<<(unsigned)(blocks < 65535ull * 64 ? blocks : 65535ull * 64), 256, 0, stream>>>(
            (Cplx*)s->a, h_col, n_a);
        CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUFFT(cufftXtExec(s->plan_col, s->a, s->a, CUFFT_INVERSE));

    const T scale = (T)(1.0 / ((double)mrad * mphi * (double)mrad * mphi));
    RowArgs<T> args = {(const Cplx*)s->a, (Cplx*)s->preal, (Cplx*)s->b, dum_s.typed_data(), vfac.typed_data(),
                         mrad, n_planes, b_df, b_pot, b_phi, b_sp, b_inner, nv, nspec, nky, em, scale};
    cudaError_t err = cudaSuccess;
    dispatch_list<T>(Archs{}, arch, (unsigned)mphi, &args, stream, &err);
    CHECK_CUDA(err);

    CHECK_CUFFT(cufftXtExec(s->plan_out, s->b, s->b, CUFFT_FORWARD));
    if (s->explicit_unpack) {
        const size_t n = (size_t)b_df * nkx * nky;
        const unsigned long long blocks = (n + 255) / 256;
        unpack_kernel<T><<<(unsigned)(blocks < 65535ull * 64 ? blocks : 65535ull * 64), 256, 0, stream>>>(
            (const Cplx*)s->b, h_store, jind.typed_data());
        CHECK_CUDA(cudaGetLastError());
    }
    return xla_ffi::Error::Success();
}

}  // namespace

#define BRACKET_BIND(TYPE)                                                                   \
    xla_ffi::Ffi::Bind()                                                          \
        .Ctx<xla_ffi::PlatformStream<cudaStream_t>>()                             \
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>()                          \
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::C128>>()                          \
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F64>>()                           \
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F64>>()                           \
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::S32>>()                           \
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::S32>>()                           \
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F64>>()                           \
        .Arg<xla_ffi::Buffer<xla_ffi::DataType::F64>>()                           \
        .Ret<xla_ffi::Buffer<xla_ffi::DataType::TYPE>>()                          \
        .Attr<int32_t>("batch").Attr<int32_t>("mrad").Attr<int32_t>("mphi")      \
        .Attr<int32_t>("nkx").Attr<int32_t>("nky").Attr<int32_t>("nspec")        \
        .Attr<int32_t>("ixzero").Attr<int32_t>("iyzero")                         \
        .Attr<int32_t>("nsp").Attr<int32_t>("nv").Attr<int32_t>("b_inner").Attr<int32_t>("em")  \
        .Attr<double>("out_scale").Attr<int32_t>("fused")

XLA_FFI_DEFINE_HANDLER_SYMBOL(bracket_mixed_ffi, BracketImpl<float>, BRACKET_BIND(C128));
XLA_FFI_DEFINE_HANDLER_SYMBOL(bracket_fp64_ffi, BracketImpl<double>, BRACKET_BIND(C128));
XLA_FFI_DEFINE_HANDLER_SYMBOL(bracket_spectrum_ffi, (BracketImpl<float, true>), BRACKET_BIND(C64));

// python-side warning for kernel fallbacks found at plan time
extern "C" void gyaradax_set_warn_hook(void (*hook)(const char*))
{
    g_warn = hook;
}

// SM values (e.g. 800, 1030) the cuFFTDx row kernels are built for
extern "C" int gyaradax_cufftdx_archs(int* out, int cap)
{
    const int archs[] = {GYX_DX_ARCHS};
    int n = 0;
    for (const int a : archs)
        if (n < cap) out[n++] = a;
    return n;
}

// row FFT sizes with cuFFTDx row kernels on SM sm (none when sm is not built)
extern "C" int gyaradax_cufftdx_sizes(int sm, int fp64, int* out, int cap)
{
    const int sizes[] = {GYX_DX_SIZES};
    int n = 0;
    cudaError_t no_err = cudaSuccess;
    for (const int m : sizes) {
        const bool ok = fp64 ? dispatch_list<double>(Archs{}, (unsigned)sm, (unsigned)m, nullptr, nullptr, &no_err)
                             : dispatch_list<float>(Archs{}, (unsigned)sm, (unsigned)m, nullptr, nullptr, &no_err);
        if (ok && n < cap) out[n++] = m;
    }
    return n;
}

// workspace cuFFT plans for the bracket's batched column transform of length m (0: one kernel); -1 on error
extern "C" long long gyaradax_fft_workspace(int m, long long stride, int fp64)
{
    long long n[1] = {m};
    const cudaDataType t = fp64 ? CUDA_C_64F : CUDA_C_32F;
    cufftHandle plan = 0;
    size_t ws = 0;
    if (cufftCreate(&plan) != CUFFT_SUCCESS) return -1;
    const bool ok = cufftSetAutoAllocation(plan, 0) == CUFFT_SUCCESS
        && cufftXtMakePlanMany(plan, 1, n, n, stride, 1, t, n, stride, 1, t, stride, &ws, t) == CUFFT_SUCCESS;
    cufftDestroy(plan);
    return ok ? (long long)ws : -1;
}
