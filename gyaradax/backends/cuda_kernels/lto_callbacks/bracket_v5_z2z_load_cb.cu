// inverse column loads for v6 and full inverse loads for v5, in FP64 or early-cast FP32

#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime.h>

#include "bracket_v5_z2z_pack.cuh"
#include "bracket_v6_info.cuh"

__device__ cufftDoubleComplex d_v5_z2z_fp64_load(
    void *dataIn, unsigned long long offset,
    void *callerInfo, void *sharedPointer)
{
    return v5_z2z_pack(offset, (const V5Z2zInfo*)callerInfo);
}

__device__ cufftJITCallbackLoadZ d_v5_z2z_fp64_load_addr = d_v5_z2z_fp64_load;

__device__ cufftComplex d_v5_z2z_true_fp32_load(
    void *dataIn, unsigned long long offset,
    void *callerInfo, void *sharedPointer)
{
    return v5_z2z_true_fp32_pack(offset, (const V5Z2zInfo*)callerInfo);
}

__device__ cufftJITCallbackLoadC d_v5_z2z_true_fp32_load_addr = d_v5_z2z_true_fp32_load;

// v6 column pass: pack read straight into the retained-column layout
__device__ cufftComplex d_v6_col_true_fp32_load(
    void *dataIn, unsigned long long offset,
    void *callerInfo, void *sharedPointer)
{
    const V6ColInfo* ci = (const V6ColInfo*)callerInfo;
    int gb, i, j;
    v6_col_split(offset, ci, &gb, &i, &j);
    return v5_z2z_true_fp32_pack_at(gb, i, j, &ci->z);
}

__device__ cufftDoubleComplex d_v6_col_fp64_load(
    void *dataIn, unsigned long long offset,
    void *callerInfo, void *sharedPointer)
{
    const V6ColInfo* ci = (const V6ColInfo*)callerInfo;
    int gb, i, j;
    v6_col_split(offset, ci, &gb, &i, &j);
    return v5_z2z_pack_at(gb, i, j, &ci->z);
}

__device__ cufftJITCallbackLoadC d_v6_col_true_fp32_load_addr = d_v6_col_true_fp32_load;
__device__ cufftJITCallbackLoadZ d_v6_col_fp64_load_addr      = d_v6_col_fp64_load;
