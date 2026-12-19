#pragma once

#include <gyaradax/types/windows.cuh>

namespace stencil {

using CollisionVelocity = support<axis::velocity, -1, 1>;
using CollisionMu = support<axis::mu, -1, 1>;
constexpr int collision_width = CollisionVelocity::size * CollisionMu::size;

template <class Math, class Stride>
struct CollisionStencil {
    const typename Math::Scalar* weights;
    Stride stride;
    static constexpr int first_neighbour = CollisionVelocity::size;

    __device__ __forceinline__ auto weight(int k) const { return Math::load(weights + k * stride); }

    template <WindowFor<CollisionVelocity> Column>
    __device__ __forceinline__ void centre(Math& sum, const Column& column) const {
        sum.add(column.template get<0>(), weight(0));
        sum.add(column.template get<1>(), weight(1));
        sum.add(column.template get<-1>(), weight(2));
    }

    template <WindowFor<CollisionVelocity> Column, class Read>
    __device__ __forceinline__ void apply(Math& sum, const Column& column, Read read) const {
        centre(sum, column);
        #pragma unroll
        for (int k = first_neighbour; k < collision_width; ++k)
            sum.add(read(neighbour(k)), weight(k));
    }

    __host__ __device__ static constexpr int2 neighbour(int k) {
        constexpr int2 offsets[collision_width - first_neighbour] = {
            {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}
        };
        return offsets[k - first_neighbour];
    }
};

} // namespace stencil
