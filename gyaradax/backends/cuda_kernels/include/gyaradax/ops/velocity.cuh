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

// weights already copied out of global memory
struct staged_weights {
    const double* data;

    template <int D> requires Velocity5::contains<D>
    __device__ __forceinline__ double get() const { return data[D - Velocity5::lower]; }
};

enum class VelocitySum { accumulate, first_derivative, fourth_derivative };

// The caller selects the initial sum and the rounding policy. In particular,
// double-single renormalization occurs at the caller's operator boundaries.
template <VelocitySum Sum = VelocitySum::accumulate, class Acc, WindowFor<Velocity5> W, class Weights>
__device__ __forceinline__ void velocity_stencil(Acc& acc, const W& f, Weights w) {
    if constexpr (Sum != VelocitySum::accumulate) {
        static_assert(WindowFor<Weights, Velocity5>);
        auto l = f.template get<-2>(), r = f.template get<-1>();
        auto a = w.template get<-2>(), b = w.template get<-1>();
        acc.value = {a * l.x + b * r.x, a * l.y + b * r.y};
    } else {
        auto weight = w.template get<-2>();
        acc.add(f.template get<-2>(), weight);
        weight = w.template get<-1>();
        acc.add(f.template get<-1>(), weight);
    }
    if constexpr (Sum != VelocitySum::first_derivative) {
        auto weight = w.template get<0>();
        acc.add(f.template get<0>(), weight);
    }
    auto weight = w.template get< 1>();
    acc.add(f.template get< 1>(), weight);
    weight = w.template get< 2>();
    acc.add(f.template get< 2>(), weight);
}

} // namespace stencil
