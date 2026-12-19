#pragma once

#include <cuda_runtime.h>
#include <concepts>
#include <type_traits>
#include <utility>

namespace stencil {

enum class axis { spatial, velocity, mu };

template <axis Axis, int Lo, int Hi>
struct support {
    static_assert(Lo <= Hi);
    static constexpr axis dimension = Axis;
    static constexpr int lower = Lo, upper = Hi, size = Hi - Lo + 1;
    template <int D> static constexpr bool contains = Lo <= D && D <= Hi;
};

using Velocity5 = support<axis::velocity, -2, 2>;
using Stream5 = support<axis::spatial, -2, 2>;
using Stream7 = support<axis::spatial, -3, 3>;
using Project4 = support<axis::spatial, -1, 2>;
using Correct4 = support<axis::spatial, -2, 1>;

template <class Available, class Required>
concept covers = Available::dimension == Required::dimension &&
                 Available::lower <= Required::lower && Available::upper >= Required::upper;

template <class W, int D>
concept SampleAt = requires(const W& w) {
    requires std::same_as<std::remove_cvref_t<decltype(w.template get<D>())>, typename W::value_type>;
};

template <class W, class S, int... I>
consteval bool samples_all(std::integer_sequence<int, I...>) {
    return (SampleAt<W, S::lower + I> && ...);
}

template <class W, class S>
concept WindowFor = covers<typename W::support_type, S> &&
                    samples_all<W, S>(std::make_integer_sequence<int, S::size>{});

// Explicitly staged values, also available for reuse by a second operator.
template <class T, class S>
struct register_window {
    using value_type = T;
    using support_type = S;
    T values[S::size];

    template <int D> requires S::template contains<D>
    __host__ __device__ __forceinline__ constexpr T get() const { return values[D - S::lower]; }
};

// A relative accessor can read an existing plane without staging a second copy.
template <class S, class Read>
struct window {
    using support_type = S;
    using value_type = std::remove_cvref_t<decltype(std::declval<const Read&>()(S::lower))>;
    Read read;

    template <int D> requires S::template contains<D>
    __device__ __forceinline__ value_type get() const { return read(D); }
};

template <class S, class Read>
__device__ __forceinline__ auto make_window(Read read) {
    return window<S, Read>{read};
}

} // namespace stencil
