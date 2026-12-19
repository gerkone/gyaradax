#pragma once

#include <gyaradax/types/windows.cuh>

namespace stencil {

// native parallel tables store nine shifts, only the central five can be nonzero
constexpr int parallel_width = 9;
constexpr int first_tap = parallel_width / 2 + Stream5::lower;
constexpr int end_tap = first_tap + Stream5::size;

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

    __host__ __device__ static constexpr int2 neighbour(int k) {
        constexpr int2 offsets[collision_width - first_neighbour] = {
            {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}
        };
        return offsets[k - first_neighbour];
    }
};

} // namespace stencil
