#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <concepts>
#include <cuda/std/type_traits>

namespace stencil {

// Precomputed offsets stay in the domain and integer width of their layout.
// A phase offset includes velocity, a gyro offset excludes it, and a field
// offset only addresses spatial and Fourier coordinates.
template <class Int = size_t> struct phase_index { Int offset; };
struct gyro_index { int offset; };
struct field_index { int offset; };
struct species_v_index { int offset; };
struct coeff_index { int offset; };
struct kx_index { int offset; };    // retained kx column
struct mode_index { int offset; };  // flattened kx * nky + ky
struct position_index { int offset; };
struct velocity_index { int offset; };
// one end of a field line, side * modes + mode
struct end_index { int offset; };

// a point projects only onto layouts whose offsets it contains
template <class... Indices>
struct point : Indices... {};

template <class T, class Index, int Stride = 1>
struct view {
    static_assert(Stride > 0);
    using index_type = Index;
    T* data;

    __host__ __device__ __forceinline__ constexpr T& operator[](Index i) const {
        return data[i.offset * Stride];
    }

    // read-only global load on the device
    __host__ __device__ constexpr auto read(Index i) const { return load(&(*this)[i]); }

    // entry m of the record at i
    __host__ __device__ constexpr auto read(Index i, int m) const {
        return load(&(*this)[i] + m);
    }

    // aligned entries M and M + 1 of a record of doubles
    template <int M>
        requires (std::same_as<cuda::std::remove_cv_t<T>, double> && Stride % 2 == 0 && M % 2 == 0 && M + 1 < Stride)
    __host__ __device__ constexpr double2 read_pair(Index i) const {
        const T* p = &(*this)[i] + M;
#ifdef __CUDA_ARCH__
        if (!cuda::std::is_constant_evaluated()) return __ldg(reinterpret_cast<const double2*>(p));
#endif
        return {p[0], p[1]};
    }

private:
    __host__ __device__ static constexpr auto load(const T* p) {
#ifdef __CUDA_ARCH__
        if (!cuda::std::is_constant_evaluated()) return __ldg(p);
#endif
        return *p;
    }
};

template <class T, class Int = size_t> using phase_view = view<T, phase_index<Int>>;
template <class T> using field_view = view<T, field_index>;
template <class T> using gyro_view = view<T, gyro_index>;

// a factor loaded once before a loop
template <class T, class Index>
struct fixed_factor {
    using index_type = Index;
    T value;
    __host__ __device__ constexpr T read(Index) const { return value; }
};

// multiplies its factors from left to right
template <class... Views>
struct factored_view : Views... {
    static_assert(sizeof...(Views) >= 2);

    template <class Point>
        requires (std::convertible_to<Point, typename Views::index_type> && ...)
    __host__ __device__ constexpr auto operator[](Point p) const {
        return (... * static_cast<const Views&>(*this).read(p));
    }
};

template <class... Views>
factored_view(Views...) -> factored_view<Views...>;

} // namespace stencil
