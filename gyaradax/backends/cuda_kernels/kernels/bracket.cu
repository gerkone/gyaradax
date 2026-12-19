#include <algorithm>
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
#include "gyaradax/types/views.cuh"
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
    typename Precision<T>::cplx *columns, *preal;
    const double* dum_s;
    const double* vfac;
    int mrad, b_df, b_pot, nspec, nky, live;
    bool em, potential, configure;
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
};

// expand a retained-column row into the cuFFTDx thread layout (zeros in the dealiased ky band)
template <class Inv, unsigned N, class C, class Cplx>
__device__ __forceinline__ void load_row(C* x, const Cplx* row, int planes, int plane, int nky, bool live)
{
    for (unsigned e = 0; e < Inv::elements_per_thread; ++e) {
        const int j = (int)(threadIdx.x + e * Inv::stride);
        Cplx v{};
        if (live && j < nky)
            v = row[plane * nky + j];
        else if (live && j > (int)N - nky && j < (int)N)
            v = row[planes * nky + (plane + 1) * (nky - 1) + j - (int)N];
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
        const size_t pitch = (size_t)args.b_pot * (2 * args.nky - 1);
        load_row<Inv, N>(x, args.columns + i * pitch, args.b_pot, pb, args.nky, live);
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

        const int pairs_per_row = (args.b_df + 1) / 2;
        const int n_pairs = args.mrad * pairs_per_row;
        int pair = (int)(blockIdx.x * Inv::ffts_per_block + threadIdx.y);
        const bool live = pair < n_pairs;
        if (!live) pair = 0;
        const int i = pair / pairs_per_row;
        const int gb0 = 2 * (pair - i * pairs_per_row);
        Cplx* row = args.columns + (size_t)i * args.b_df * (2 * nky - 1);

        // bracket rows of the two planes gb0, gb0 + 1, packed as the real/imag part of one row
        C z[Inv::storage_size];
        for (int q = 0; q < 2; ++q) {
            const int gb = gb0 + q < args.b_df ? gb0 + q : gb0;
            C x[Inv::storage_size];
            load_row<Inv, N>(x, row, args.b_df, gb, nky, live);
            Inv().execute(x, fft_smem);
            const int pidx = em ? gb % args.nspec : gb % args.b_pot;
            const Cplx* pa = args.preal + ((size_t)i * args.b_pot + pidx) * N;
            const T w = em && gb < args.live ? (T)args.vfac[gb / args.nspec] : T(0);
            const T dum = (T)args.dum_s[gb % args.nspec];
            for (unsigned e = 0; e < Inv::elements_per_thread; ++e) {
                const unsigned j = threadIdx.x + e * Inv::stride;
                T br = T(0);
                if (j < N) {
                    Cplx p = pa[j];
                    if (em) {
                        const Cplx pq = pa[(size_t)args.nspec * N + j];
                        p = Cplx{p.x + w * pq.x, p.y + w * pq.y};
                    }
                    br = args.scale * dum * (p.x * x[e].y - p.y * x[e].x);
                }
                if (q == 0) z[e].x = br; else z[e].y = gb0 + 1 < args.b_df ? br : T(0);
            }
        }
        Fwd().execute(z, fft_smem);
        if constexpr (Es32) __syncthreads();
        constexpr size_t offset = Es32 ? 0 : ((F::fft_smem + 15) / 16) * 16;
        C* xch = reinterpret_cast<C*>(smem + offset) + threadIdx.y * N;

        for (unsigned e = 0; e < Inv::elements_per_thread; ++e) {
            const unsigned j = threadIdx.x + e * Inv::stride;
            if (j < N) xch[j] = z[e];
        }
        __syncthreads();
        if (live) {
            Cplx* out0 = row + gb0 * nky;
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
    if (args.potential) {
        if (args.configure && (err = cudaFuncSetAttribute(pot_rows_kernel<Arch, N, T>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)F::smem_pot)) != cudaSuccess)
            return err;
        const unsigned rows = (unsigned)args.mrad * args.b_pot;
        pot_rows_kernel<Arch, N, T><<<(rows + fpb - 1) / fpb, F::Inv::block_dim, F::smem_pot, stream>>>(args);
        return cudaGetLastError();
    }
    auto df_kernel = df_rows_kernel<Arch, N, T>;
    size_t df_smem = F::smem_df;
    if constexpr (N == 96 && std::is_same_v<T, float>) {
        if (args.nky == 32 && !args.em) {
            df_kernel = df_rows_kernel<Arch, N, T, true>;
            df_smem = std::max(F::fft_smem, F::exchange);
        }
    }
    if (args.configure && (err = cudaFuncSetAttribute(df_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)df_smem)) != cudaSuccess)
        return err;
    const unsigned pairs = (unsigned)args.mrad * ((args.b_df + 1) / 2);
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
                              const int* __restrict__ indices)
{
    const stencil::view<const int, stencil::mode_index> jind{indices};
    // one thread per packed output element (gb, i_pack, k), k fastest
    const size_t n = (size_t)si.tile.live * si.nkx * si.nky;
    for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < n; t += (size_t)gridDim.x * blockDim.x) {
        const int k = (int)(t % si.nky);
        const size_t r = t / si.nky;
        const int i_pack = (int)(r % si.nkx);
        const int gb = (int)(r / si.nkx);
        const size_t pitch = (size_t)si.tile.planes * (2 * si.nky - 1);
        const auto v = b[jind.read({i_pack}) * pitch + gb * si.nky + k];
        unpack_column(gb, i_pack, k, v, si);
    }
}

unsigned device_arch(int device)
{
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    return (unsigned)(major * 100 + minor * 10);
}

static void (*g_log)(bool, const char*) = nullptr;

#define CHECK_CUDA(call) do { cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) return xla_ffi::Error::Internal(std::string("CUDA ") + cudaGetErrorString(err_)); \
} while (0)
#define CHECK_CUFFT(call) do { cufftResult res_ = (call); \
    if (res_ != CUFFT_SUCCESS) return xla_ffi::Error::Internal(std::string("cuFFT code ") + std::to_string((int)res_)); \
} while (0)

struct ColumnPlan {
    cufftHandle handle = 0;
    size_t work = 0;
    void* info = nullptr;

    ~ColumnPlan() { if (handle) cufftDestroy(handle); }

    xla_ffi::Error bind(cudaStream_t stream, void* area) const {
        CHECK_CUFFT(cufftSetStream(handle, stream));
        if (work) CHECK_CUFFT(cufftSetWorkArea(handle, area));
        return xla_ffi::Error::Success();
    }
};

struct Callbacks {
    ColumnInput input;
    ColumnOutput output;
};

__global__ void set_callbacks(Callbacks* dst, ColumnInput input, ColumnOutput output)
{
    *dst = {input, output};
}

struct DeviceWorkspace {
    std::mutex mutex;
    cudaEvent_t done = nullptr;
    Callbacks* info = nullptr;
    void* data = nullptr;
    size_t capacity = 0;
    using Key = std::tuple<int, int, int, bool, bool, bool>;
    std::map<Key, std::unique_ptr<ColumnPlan>> plans;

    ~DeviceWorkspace() {
        plans.clear();
        if (data) cudaFree(data);
        if (info) cudaFree(info);
        if (done) cudaEventDestroy(done);
    }

    void report_allocation(const char* name, size_t bytes) const {
        if (!g_log) return;
        int device;
        if (cudaGetDevice(&device) != cudaSuccess) return;
        const auto msg = "CUDA device " + std::to_string(device) + " allocated " +
            std::to_string(bytes) + " bytes for shared FFT " + name;
        g_log(false, msg.c_str());
    }

    xla_ffi::Error reserve(size_t bytes) {
        if (capacity >= bytes) return xla_ffi::Error::Success();
        if (data) {
            CHECK_CUDA(cudaFree(data));
            data = nullptr;
            capacity = 0;
        }
        CHECK_CUDA(cudaMalloc(&data, bytes));
        capacity = bytes;
        report_allocation("workspace", bytes);
        return xla_ffi::Error::Success();
    }

    template<class Run>
    xla_ffi::Error submit(cudaStream_t stream, Run run) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!done) CHECK_CUDA(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        CHECK_CUDA(cudaStreamWaitEvent(stream, done, 0));
        auto status = run();
        const auto recorded = cudaEventRecord(done, stream);
        if (recorded != cudaSuccess) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(recorded);
        }
        return status;
    }
};

DeviceWorkspace& workspace_for(int device)
{
    static std::mutex mutex;
    static std::map<int, DeviceWorkspace> devices;
    std::lock_guard<std::mutex> lock(mutex);
    return devices[device];
}

template<class T>
xla_ffi::Error prepare_column(DeviceWorkspace& ws, cudaStream_t stream, const ColumnInput& in,
                              const ColumnOutput& out, bool forward, bool callbacks, size_t tile_bytes,
                              ColumnPlan*& result)
{
    using P = Precision<T>;
    using Cplx = typename P::cplx;
    const int pitch = in.tile.planes * (2 * in.nky - 1);
    const int count = forward ? in.tile.planes * in.nky : pitch;
    auto& cached = ws.plans[{in.mrad, pitch, count, sizeof(T) == 8, forward, callbacks}];
    if (cached) {
        result = cached.get();
        return xla_ffi::Error::Success();
    }
    long long n[] = {in.mrad};
    auto plan = std::make_unique<ColumnPlan>();
    auto make = [&](bool callback) -> xla_ffi::Error {
        CHECK_CUFFT(cufftCreate(&plan->handle));
        CHECK_CUFFT(cufftSetAutoAllocation(plan->handle, 0));
        if (callback) {
            if (!ws.info) {
                CHECK_CUDA(cudaMalloc(&ws.info, sizeof(Callbacks)));
                ws.report_allocation("callback metadata", sizeof(Callbacks));
            }
            plan->info = forward ? (void*)&ws.info->output : (void*)&ws.info->input;
            CHECK_CUFFT(cufftXtSetJITCallback(plan->handle, forward ? P::store_name : P::load_name,
                forward ? (void*)column_store_fatbin : (void*)column_load_fatbin,
                forward ? column_store_bytes : column_load_bytes, forward ? P::store_type : P::load_type, &plan->info));
        }
        CHECK_CUFFT(cufftXtMakePlanMany(plan->handle, 1, n, n, pitch, 1, P::data_type,
            n, pitch, 1, P::data_type, count, &plan->work, P::data_type));
        return xla_ffi::Error::Success();
    };
    auto status = make(callbacks);
    if (status.failure()) return status;
    if (callbacks) {
        const size_t elements = (size_t)in.mrad * pitch;
        const size_t bytes = elements * sizeof(Cplx);
        status = ws.reserve(tile_bytes + plan->work);
        if (status.failure()) return status;
        status = plan->bind(stream, (char*)ws.data + tile_bytes);
        if (status.failure()) return status;
        set_callbacks<<<1, 1, 0, stream>>>(ws.info, in, out);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemsetAsync(ws.data, forward ? 0 : 0xff, bytes, stream));
        const size_t plane = (size_t)in.nkx * in.nky;
        if (forward) CHECK_CUDA(cudaMemsetAsync(out.out, 0xff, plane * sizeof(double2), stream));
        CHECK_CUFFT(cufftXtExec(plan->handle, ws.data, ws.data, forward ? CUFFT_FORWARD : CUFFT_INVERSE));
        bool ok = false;
        auto check = [&](auto* buf, size_t length) -> xla_ffi::Error {
            std::remove_pointer_t<decltype(buf)> v[2];
            CHECK_CUDA(cudaMemcpyAsync(v, buf, sizeof(*buf), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(v + 1, buf + length - 1, sizeof(*buf), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            ok = std::isfinite((double)v[0].x) && std::isfinite((double)v[1].x);
            return xla_ffi::Error::Success();
        };
        status = forward ? check(out.out, plane) : check((Cplx*)ws.data, elements);
        if (status.failure()) return status;
        if (!ok) {
            plan = std::make_unique<ColumnPlan>();
            status = make(false);
            if (status.failure()) return status;
            if (g_log) g_log(true, forward ? "bracket: cuFFT skipped the store callback, using explicit unpack"
                                      : "bracket: cuFFT skipped the load callback, using explicit pack");
        }
    }
    cached = std::move(plan);
    result = cached.get();
    return xla_ffi::Error::Success();
}

template <class T>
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
    xla_ffi::Result<xla_ffi::Buffer<xla_ffi::DataType::C128>> out,
    int32_t tile_v, int32_t mrad, int32_t mphi, int32_t nkx, int32_t nky, int32_t nspec,
    int32_t ixzero, int32_t iyzero, int32_t nsp, int32_t nv, int32_t nmu, int32_t em,
    double out_scale, int32_t fused)
{
    using Cplx = typename Precision<T>::cplx;
    constexpr bool fp64 = sizeof(T) == 8;
    int device = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    const unsigned arch = device_arch(device);

    if (nkx <= 0 || nky <= 0 || mrad < nkx || nv <= 0 || nspec <= 0 || nsp <= 0 ||
        nmu <= 0 || tile_v <= 0 || tile_v > nv || mphi < 3 * nky - 2)
        return xla_ffi::Error::InvalidArgument("bracket: invalid dimensions");
    if (!dispatch_list<T>(Archs{}, arch, (unsigned)mphi, nullptr, stream, nullptr))
        return xla_ffi::Error::InvalidArgument("bracket: no row kernel for mphi " + std::to_string(mphi) +
                                               ", SM " + std::to_string(arch));
    const size_t plane = (size_t)nkx * nky;
    const int step = nmu * nspec;
    const int field_step = nsp * step;
    const bool shared = phi.element_count() == plane * field_step * (1 + em);
    if ((!shared && (em || phi.element_count() != plane * field_step * nv)) ||
        df.element_count() != plane * field_step * nv || out->element_count() != df.element_count() ||
        (em && vfac.element_count() != (size_t)nsp * nv))
        return xla_ffi::Error::InvalidArgument("bracket: inconsistent distribution or potential planes");

    const int b_df = tile_v * nspec;
    const int b_pot = shared ? (1 + em) * nspec : b_df;
    const PlaneTile dist{b_df, b_df, nspec, step};
    const PlaneTile field{b_pot, b_pot, nspec, shared ? field_step : step};
    ColumnInput input{(const double2*)df.typed_data(), kx.typed_data(), ky.typed_data(),
                      inverse_jind.typed_data(), mrad, nkx, nky, dist};
    ColumnInput pot = input;
    pot.src = (const double2*)phi.typed_data();
    pot.tile = field;
    ColumnOutput output{(double2*)out->typed_data(), inverse_jind.typed_data(), nkx, nky, ixzero, iyzero,
                        dist, out_scale};
    const size_t columns = (size_t)mrad * std::max(b_pot, b_df) * (2 * nky - 1);
    const size_t gradients = (size_t)mrad * b_pot * mphi;
    const size_t bytes = ((columns + gradients) * sizeof(Cplx) + 255) / 256 * 256;
    DeviceWorkspace& ws = workspace_for(device);
    return ws.submit(stream, [&]() -> xla_ffi::Error {
        ColumnPlan *potential, *inverse, *forward;
        const bool callbacks = fp64 || fused;
        auto status = prepare_column<T>(ws, stream, pot, output, false, callbacks, bytes, potential);
        if (status.failure()) return status;
        status = prepare_column<T>(ws, stream, input, output, false, callbacks, bytes, inverse);
        if (status.failure()) return status;
        status = prepare_column<T>(ws, stream, input, output, true, callbacks, bytes, forward);
        if (status.failure()) return status;

        const size_t work = std::max({potential->work, inverse->work, forward->work});
        status = ws.reserve(bytes + work);
        if (status.failure()) return status;
        for (auto* plan : {potential, inverse, forward}) {
            status = plan->bind(stream, (char*)ws.data + bytes);
            if (status.failure()) return status;
        }
        auto* a = (Cplx*)ws.data;
        const T scale = (T)(1.0 / ((double)mrad * mphi * (double)mrad * mphi));
        RowArgs<T> args{a, a + columns, dum_s.typed_data(), vfac.typed_data(),
                        mrad, b_df, b_pot, nspec, nky, b_df, bool(em), false, true, scale};

        auto transform = [&](ColumnPlan* plan, const ColumnInput& src, bool is_pot) -> xla_ffi::Error {
            if (plan->info || (!is_pot && forward->info)) {
                set_callbacks<<<1, 1, 0, stream>>>(ws.info, src, output);
                CHECK_CUDA(cudaGetLastError());
            }
            if (!plan->info) {
                const size_t n = (size_t)mrad * src.tile.planes * (2 * nky - 1);
                col_pack_kernel<T><<<(n + 255) / 256, 256, 0, stream>>>(a, src, n);
                CHECK_CUDA(cudaGetLastError());
            }
            CHECK_CUFFT(cufftXtExec(plan->handle, a, a, CUFFT_INVERSE));
            args.potential = is_pot;
            cudaError_t err = cudaSuccess;
            dispatch_list<T>(Archs{}, arch, (unsigned)mphi, &args, stream, &err);
            CHECK_CUDA(err);
            return xla_ffi::Error::Success();
        };

        for (int sp = 0; sp < nsp; ++sp) {
            for (int mu = 0; mu < nmu; ++mu) {
                for (int v = 0; v < nv; v += tile_v) {
                    args.configure = sp == 0 && mu == 0 && v == 0;
                    const int live = std::min(tile_v, nv - v) * nspec;
                    const size_t start = (size_t)(sp * nv + v) * step + mu * nspec;
                    if (!shared || v == 0) {
                        const size_t pb = shared ? sp * step + mu * nspec : start;
                        pot.src = (const double2*)phi.typed_data() + pb * plane;
                        pot.tile.live = shared ? b_pot : live;
                        status = transform(potential, pot, true);
                        if (status.failure()) return status;
                    }
                    input.src = (const double2*)df.typed_data() + start * plane;
                    output.out = (double2*)out->typed_data() + start * plane;
                    input.tile.live = output.tile.live = live;
                    args.live = live;
                    if (em) args.vfac = vfac.typed_data() + sp * nv + v;
                    status = transform(inverse, input, false);
                    if (status.failure()) return status;
                    CHECK_CUFFT(cufftXtExec(forward->handle, a, a, CUFFT_FORWARD));
                    if (!forward->info) {
                        unpack_kernel<T><<<(live * plane + 255) / 256, 256, 0, stream>>>(
                            a, output, jind.typed_data());
                        CHECK_CUDA(cudaGetLastError());
                    }
                }
            }
        }
        return xla_ffi::Error::Success();
    });
}

}  // namespace

#define BRACKET_BIND                                                                       \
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
        .Ret<xla_ffi::Buffer<xla_ffi::DataType::C128>>()                          \
        .Attr<int32_t>("tile_v").Attr<int32_t>("mrad").Attr<int32_t>("mphi")      \
        .Attr<int32_t>("nkx").Attr<int32_t>("nky").Attr<int32_t>("nspec")        \
        .Attr<int32_t>("ixzero").Attr<int32_t>("iyzero")                         \
        .Attr<int32_t>("nsp").Attr<int32_t>("nv").Attr<int32_t>("nmu").Attr<int32_t>("em")  \
        .Attr<double>("out_scale").Attr<int32_t>("fused")

XLA_FFI_DEFINE_HANDLER_SYMBOL(bracket_mixed_ffi, BracketImpl<float>, BRACKET_BIND);
XLA_FFI_DEFINE_HANDLER_SYMBOL(bracket_fp64_ffi, BracketImpl<double>, BRACKET_BIND);

extern "C" void gyaradax_set_log_hook(void (*hook)(bool, const char*))
{
    g_log = hook;
}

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
extern "C" long long gyaradax_column_workspace(int m, long long stride, long long count, int fp64)
{
    long long n[1] = {m};
    const cudaDataType t = fp64 ? CUDA_C_64F : CUDA_C_32F;
    cufftHandle plan = 0;
    size_t ws = 0;
    if (cufftCreate(&plan) != CUFFT_SUCCESS) return -1;
    const bool ok = cufftSetAutoAllocation(plan, 0) == CUFFT_SUCCESS
        && cufftXtMakePlanMany(plan, 1, n, n, stride, 1, t, n, stride, 1, t, count, &ws, t) == CUFFT_SUCCESS;
    cufftDestroy(plan);
    return ok ? (long long)ws : -1;
}
