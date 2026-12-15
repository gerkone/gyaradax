#pragma once

#include <gyaradax/ops/complex.cuh>
#include <gyaradax/ops/distribution.cuh>
#include <gyaradax/types/windows.cuh>
#include <gyaradax/types/sbp.cuh>

namespace sbp {
using stencil::axpy;

// Face traces fold their trace coefficient into the amplitude before this
// accumulation. Interior projection stages one weighted response per sample.
__device__ inline Z accumulate_response(Z value, double weight, stencil::Physical f,
                                        double maxwell, Z psi) {
    return axpy(value, weight, stencil::gyroaverage(f, maxwell, psi).data);
}

template <stencil::WindowFor<stencil::Project4> W>
__device__ inline Z third_difference(const W &w) {
    Z outer = axpy(w.template get<2>(), -1, w.template get<-1>());
    return axpy(outer, 3, axpy(w.template get<0>(), -1, w.template get<1>()));
}

} // namespace sbp
