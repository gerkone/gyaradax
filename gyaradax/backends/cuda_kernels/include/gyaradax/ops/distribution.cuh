#pragma once

#include <gyaradax/types/views.cuh>
#include <gyaradax/ops/complex.cuh>

namespace stencil {

struct Physical { double2 data; };
struct Mixed { double2 data; };
struct Response { double2 data; };

__device__ __forceinline__ Physical reconstruct(Mixed g, double skin, double2 apar) {
    return {axpy(g.data, skin, apar)};
}

__device__ __forceinline__ Physical load_physical(const double2* f, phase_index<size_t> i) {
    return {phase_view<const double2>{f}[i]};
}

__device__ __forceinline__ Physical load_physical(const double2* g, phase_index<size_t> i,
                                                  const double* skin, const double2* apar,
                                                  field_index j) {
    return reconstruct(Mixed{phase_view<const double2>{g}[i]}, phase_view<const double>{skin}[i],
                       __ldg(&field_view<const double2>{apar}[j]));
}

__device__ __forceinline__ Response gyroaverage(Physical f, double maxwell, double2 psi) {
    return {axpy(f.data, maxwell, psi)};
}

} // namespace stencil
