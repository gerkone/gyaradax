#pragma once

#include <gyaradax/execution/schedule.cuh>
#include <gyaradax/ops/native/tables.cuh>

namespace stencil {

struct CollisionTile : LaunchBounds<128, 2> {
    static constexpr int chunk = 2 * (CollisionVelocity::size - 1);
    static constexpr int samples = chunk + CollisionVelocity::size - 1;
};

struct MomentTile : PointBlock {
    static constexpr int partial_blocks = 2048;
    static constexpr int chunks(int rows, int spatial) {
        int n = partial_blocks / count(spatial);
        return n < 1 ? 1 : n < rows ? n : rows;
    }
};

} // namespace stencil
