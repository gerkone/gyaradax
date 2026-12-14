#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace stencil {

// Precomputed offsets stay in the domain and integer width of their layout.
// A phase offset includes velocity, a gyro offset excludes it, and a field
// offset only addresses spatial and Fourier coordinates.
template <class Int = size_t> struct phase_index { Int offset; };
struct gyro_index { int offset; };
struct field_index { int offset; };

template <class T, class Index>
struct view {
    T* data;

    __host__ __device__ __forceinline__ constexpr T& operator[](Index i) const { return data[i.offset]; }
};

template <class T, class Int = size_t> using phase_view = view<T, phase_index<Int>>;
template <class T> using field_view = view<T, field_index>;
template <class T> using gyro_view = view<T, gyro_index>;

} // namespace stencil
