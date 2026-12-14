#pragma once

#include <gyaradax/types/windows.cuh>
#include <gyaradax/ops/complex.cuh>

namespace stencil {

struct fp64 {
    using Scalar = double;
    double2 value{};

    __device__ static __forceinline__ double load(const double* p) { return __ldg(p); }
    __device__ __forceinline__ void add(double2 f, double c) {
        value = axpy(value, c, f);
    }
};

template <class Math>
struct velocity_weights {
    const typename Math::Scalar* data;

    template <int D> requires Velocity5::contains<D>
    __device__ __forceinline__ auto get() const {
        return Math::load(data + (D - Velocity5::lower));
    }
};

// The caller selects the initial sum and the rounding policy. In particular,
// double-single renormalization occurs at the caller's operator boundaries.
template <class Acc, WindowFor<Velocity5> W, class Math>
__device__ __forceinline__ void velocity_stencil(Acc& acc, const W& f, velocity_weights<Math> w) {
    // Load the coefficient before the sample to preserve the streaming load order.
    auto weight = w.template get<-2>();
    acc.add(f.template get<-2>(), weight);
    weight = w.template get<-1>();
    acc.add(f.template get<-1>(), weight);
    weight = w.template get< 0>();
    acc.add(f.template get< 0>(), weight);
    weight = w.template get< 1>();
    acc.add(f.template get< 1>(), weight);
    weight = w.template get< 2>();
    acc.add(f.template get< 2>(), weight);
}

} // namespace stencil
