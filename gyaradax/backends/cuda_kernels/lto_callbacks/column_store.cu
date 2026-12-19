#include <cufftXt.h>
#include "columns.cuh"

template<class C>
__device__ __forceinline__ void store(unsigned long long offset, C value, void* info)
{
    const auto& o = *static_cast<const ColumnOutput*>(info);
    const unsigned long long stride = (unsigned long long)o.n_df * o.nky;
    const int i = int(offset / stride);
    const int ix = o.inverse_jind[i];
    if (ix < 0) return;
    const int col = int(offset - i * stride);
    const int plane = col / o.nky, j = col - plane * o.nky;
    unpack_column((size_t(plane) * o.nkx + ix) * o.nky + j, ix, j, value, o);
}

__device__ void store_mixed(void*, unsigned long long offset, cufftComplex v, void* info, void*)
{
    store(offset, v, info);
}

__device__ void store_fp64(void*, unsigned long long offset, cufftDoubleComplex v, void* info, void*)
{
    store(offset, v, info);
}

__device__ cufftJITCallbackStoreC store_mixed_addr = store_mixed;
__device__ cufftJITCallbackStoreZ store_fp64_addr = store_fp64;
