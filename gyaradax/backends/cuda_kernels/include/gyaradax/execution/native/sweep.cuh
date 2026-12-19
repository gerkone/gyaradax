#pragma once

#include <gyaradax/memory/ring.cuh>
#include <gyaradax/execution/native/grid.cuh>
#include <cstddef>
#include <cstdint>

namespace electrostatic {

struct Grid {
    int nsp, nv, nmu, ns, nkx, nky, n_class;
    int64_t points() const { return int64_t(nsp) * nv * nmu * ns * nkx * nky; }
};

using DsBounds = stencil::LaunchBounds<56, 2>;
using FusedBounds = stencil::LaunchBounds<64, 2>;
using TallBounds = stencil::LaunchBounds<96, 1>;
static_assert(TallBounds::threads >= DsBounds::threads);
constexpr int max_rows = DsBounds::threads;

struct SweepGrid {
    int nv, nmu, ns, nkx, nky, n_class;
    stencil::ModeTile modes;

    __host__ __device__ constexpr int threads() const { return ns * modes.width; }
};

enum class Boundary { zero, sharded };

template <int Chunk, Boundary Edges, class Bounds>
struct Sweep : Bounds {
    using bounds = Bounds;
    static_assert(Chunk > 0);
    template <class Submit>
    static cudaError_t dispatch(int nv, Submit submit) {
        constexpr int halo_width = stencil::Velocity5::size - 1;
        if constexpr (Chunk > 2 * halo_width) {
            if (nv % Chunk) return Sweep<Chunk / 2, Edges, Bounds>::dispatch(nv, submit);
        }
        return submit.template operator()<Sweep>();
    }

    static constexpr bool halo = Edges == Boundary::sharded;
    static constexpr int chunk = Chunk;

    __host__ __device__ __forceinline__ static int chunks(int nv) { return stencil::divide_up(nv, chunk); }
    static int grid_size(SweepGrid g, int nsp) { return nsp * g.nmu * g.nkx * g.modes.count * chunks(g.nv); }
};

template <bool Compact, Boundary Edges>
struct SweepFamily {
    using Bounds = std::conditional_t<Compact, DsBounds, FusedBounds>;
    using Columns = stencil::ColumnFamily<Bounds, std::conditional_t<Compact, DsBounds, TallBounds>>;

    template <class Submit>
    static cudaError_t select(SweepGrid& grid, Submit submit) {
        return Columns::select(grid.ns, grid.nky, [&]<class Policy>(stencil::ModeTile modes) {
            grid.modes = modes;
            using Full = Sweep<stencil::SmResources::warp, Edges, Policy>;
            if constexpr (Policy::blocks == 1) return submit.template operator()<Full>();
            else return Full::dispatch(grid.nv, submit);
        });
    }
};

// The gyro plane is constant over the sweep and follows the rotating df planes.
template <class Value>
struct Scratch {
    using Ring = stencil::plane_ring<Value, stencil::Velocity5>;
    Ring ring;
    Value* gyro;

    static constexpr size_t bytes(int nt) { return (Ring::elements(nt) + nt) * sizeof(Value); }

    __device__ Scratch(Value* storage, int nt)
        : ring{storage, nt}, gyro(storage + Ring::elements(nt)) {}
};

} // namespace electrostatic
