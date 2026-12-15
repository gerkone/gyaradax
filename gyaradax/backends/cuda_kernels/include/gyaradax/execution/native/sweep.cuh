#pragma once

#include <gyaradax/memory/ring.cuh>
#include <cstddef>
#include <cstdint>

namespace electrostatic {

struct Grid {
    int nsp, nv, nmu, ns, nkx, nky, n_class;
    int64_t points() const { return int64_t(nsp) * nv * nmu * ns * nkx * nky; }
};

// Each lane owns (s, ky) throughout its vpar chunk. The last ky tile can
// contain padding, so it has the same shared layout as a full tile.
struct SweepGrid {
    static constexpr int max_threads = 576;
    int n_tiles, nv, nmu, ns, nkx, nky, n_class, ky_tile;

    static SweepGrid tile(Grid g) {
        const int capacity = max_threads / g.ns;
        const int count = (g.nky + capacity - 1) / capacity;
        return {count, g.nv, g.nmu, g.ns, g.nkx, g.nky, g.n_class, (g.nky + count - 1) / count};
    }

    // Pass the lane dimensions already loaded by the kernel to avoid a second ns load.
    __host__ __device__ __forceinline__ static int threads(int rows, int width) { return rows * width; }
};

enum class Boundary { zero, sharded };

template <int Chunk, Boundary Edges>
struct Sweep {
    static_assert(Chunk > 0);
    static constexpr bool halo = Edges == Boundary::sharded;
    static constexpr int chunk = Chunk;

    __host__ __device__ __forceinline__ static int chunks(int nv) { return (nv + chunk - 1) / chunk; }
    static int blocks(SweepGrid g, int nsp) { return nsp * g.nmu * g.nkx * g.n_tiles * chunks(g.nv); }
};

// The gyro plane is constant over the sweep and follows the rotating df planes.
template <class Value>
struct Scratch {
    using Ring = stencil::plane_ring<Value, stencil::Velocity5>;
    Ring ring;
    Value* gyro;

    static size_t bytes(int nt) { return (Ring::elements(nt) + nt) * sizeof(Value); }

    __device__ Scratch(Value* storage, int nt)
        : ring{storage, nt}, gyro(storage + Ring::elements(nt)) {}
};

} // namespace electrostatic
