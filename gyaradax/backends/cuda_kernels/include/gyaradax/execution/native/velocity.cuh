#pragma once

#include <gyaradax/execution/schedule.cuh>
#include <gyaradax/ops/collision.cuh>

namespace stencil {

struct CollisionTile : LaunchBounds<128, 2> {
    static constexpr int chunk = 2 * (CollisionVelocity::size - 1);
    static constexpr int samples = chunk + CollisionVelocity::size - 1;
};

} // namespace stencil
