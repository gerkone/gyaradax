#include <cufftXt.h>
#include "columns.cuh"

__device__ cufftComplex load_mixed(void*, unsigned long long offset, void* info, void*)
{
    return pack_column<float, float2>(offset, *static_cast<const ColumnInput*>(info));
}

__device__ cufftDoubleComplex load_fp64(void*, unsigned long long offset, void* info, void*)
{
    return pack_column<double, double2>(offset, *static_cast<const ColumnInput*>(info));
}

__device__ cufftJITCallbackLoadC load_mixed_addr = load_mixed;
__device__ cufftJITCallbackLoadZ load_fp64_addr = load_fp64;
