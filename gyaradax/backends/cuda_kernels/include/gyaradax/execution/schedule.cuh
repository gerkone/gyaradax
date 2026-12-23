#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <variant>

namespace stencil {

// sm80+ register file, split across four scheduler partitions (cuda_occupancy.h)
struct SmResources {
    static constexpr int warp = 32, partitions = 4;
    static constexpr int registers = 65536, allocation = 256;
    static constexpr int max_threads = 1024, max_grid_yz = 65535;
    static constexpr size_t default_shared = 48 * 1024;

    static constexpr int reg_cap(int threads, int blocks) {
        int warps = (threads + warp - 1) / warp;
        int busiest = (warps * blocks + partitions - 1) / partitions;
        int cap = registers / partitions / busiest / allocation * allocation / warp;
        return cap < 255 ? cap : 255;
    }
};

template <int Registers, int Blocks, class Arch = SmResources>
struct LaunchBounds {
    static constexpr int register_floor = Registers;
    static_assert(Blocks > 0 && Registers > 0);
    static constexpr int blocks = Blocks;
    static constexpr int threads = [] {
        int n = Arch::max_threads;
        while (n && Arch::reg_cap(n, blocks) < Registers) n -= Arch::warp;
        return n;
    }();
    static_assert(threads > 0);
};

__host__ __device__ constexpr int divide_up(int extent, int width) {
    return 1 + (extent - 1) / width;
}

struct PointBlock {
    static constexpr int threads = SmResources::warp * SmResources::partitions;
    static constexpr int count(int points) { return divide_up(points, threads); }
    static constexpr int active(int points) {
        return points >= threads ? threads : divide_up(points, SmResources::warp) * SmResources::warp;
    }
};

struct SharedMemory {
    size_t per_sm, per_block, reserved;

    constexpr size_t budget(int blocks) const {
        size_t share = per_sm / blocks;
        size_t available = share > reserved ? share - reserved : 0;
        return available < per_block ? available : per_block;
    }
};

struct StripPlan {
    int strips, rows;

    static constexpr StripPlan balance(int extent, int capacity) {
        if (capacity <= 0 || extent <= 0) return {};
        int strips = divide_up(extent, capacity);
        return {strips, divide_up(extent, strips)};
    }
};

// only schedule S can create a plan for its kernels
template <class S> class Plan {
    friend S;
    int strips_ = 0, rows_ = 0;
    constexpr Plan(StripPlan plan) : strips_(plan.strips), rows_(plan.rows) {}

public:
    constexpr Plan() = default;
    constexpr int strips() const { return strips_; }
    constexpr int rows() const { return rows_; }
    constexpr int threads() const { return rows_ * S::lanes; }
    constexpr explicit operator bool() const { return strips_ > 0; }
};

template <class S, class Tile, class Arch>
struct StripSchedule {
    using tile_type = Tile;
    static constexpr int lanes = Tile::modes;
    static constexpr int rows_per_warp = Arch::warp / lanes;
    static constexpr int min_rows = Tile::min_rows;
    static_assert(Arch::warp % lanes == 0);
    static_assert(Tile::min_extent >= Tile::min_rows);

    static constexpr int capacity(int moments, SharedMemory shared, int threads = S::threads) {
        size_t shared_bytes = shared.budget(S::blocks);
        size_t fixed = Tile{0, moments}.bytes();
        size_t stride = Tile{1, moments}.bytes() - fixed;
        if (shared_bytes < fixed) return 0;
        size_t rows = (shared_bytes - fixed) / stride;
        return rows < threads / lanes ? int(rows) : threads / lanes;
    }

    static constexpr size_t bytes(Plan<S> plan, int moments) {
        return Tile{plan.rows(), moments}.bytes();
    }

protected:
    static constexpr StripPlan fit(int ns, int moments, SharedMemory shared, int threads) {
        constexpr int max_strips = Arch::max_grid_yz;
        int rows = capacity(moments, shared, threads);
        if (ns < Tile::min_extent || rows < Tile::min_rows) return {};
        auto plan = StripPlan::balance(ns, rows);
        if (plan.strips > max_strips || plan.rows < Tile::min_rows) return {};
        return plan;
    }
};

template <class Tile, class Arch = SmResources>
struct CompiledSchedule : StripSchedule<CompiledSchedule<Tile, Arch>, Tile, Arch> {
    static constexpr int blocks = 1;

    static constexpr Plan<CompiledSchedule> plan(int ns, int moments, SharedMemory shared, int threads) {
        return CompiledSchedule::fit(ns, moments, shared, threads);
    }
};

template <class Tile, int Registers, int Blocks, class Arch = SmResources>
struct Schedule : LaunchBounds<Registers, Blocks, Arch>,
                  StripSchedule<Schedule<Tile, Registers, Blocks, Arch>, Tile, Arch> {
    using LaunchBounds<Registers, Blocks, Arch>::threads;
    using LaunchBounds<Registers, Blocks, Arch>::blocks;
    static_assert(threads / Tile::modes >= Tile::min_rows);

    static constexpr Plan<Schedule> plan(int ns, int moments, SharedMemory shared) {
        return Schedule::fit(ns, moments, shared, threads);
    }

    static constexpr int resident_warps(int rows, int moments, SharedMemory shared) {
        int warps = divide_up(rows * Tile::modes, Arch::warp);
        int n = blocks;
        while (Arch::reg_cap(rows * Tile::modes, n + 1) >= Registers &&
               Tile{rows, moments}.bytes() <= shared.budget(n + 1)) ++n;
        return n * warps;
    }
};

enum class TileLayout : int32_t { automatic, compact, wide };

template <class Compact, class Wide>
struct TileFamily {
    static_assert(Compact::blocks > Wide::blocks);
    static_assert(Compact::rows_per_warp == Wide::rows_per_warp);
    static_assert(Compact::tile_type::internal_halos == Wide::tile_type::internal_halos);
    static_assert(Compact::min_rows == Wide::min_rows);
    static_assert(Compact::tile_type::min_extent == Wide::tile_type::min_extent);

    using Choice = std::variant<Plan<Compact>, Plan<Wide>>;

    static constexpr Choice select(int ns, int moments, SharedMemory shared,
                                   TileLayout layout = TileLayout::automatic) {
        auto compact = Compact::plan(ns, moments, shared);
        auto wide = Wide::plan(ns, moments, shared);
        if (layout == TileLayout::compact) return compact;
        if (layout == TileLayout::wide) return wide;
        if (!wide) return Plan<Compact>{};
        if (!compact) return wide;
        if (compact.strips() == wide.strips()) return compact;

        auto cost = [](int strips, int rows) {
            constexpr int per_warp = Compact::rows_per_warp;
            int aligned = (rows + per_warp - 1) / per_warp * per_warp;
            return int64_t(strips) * (aligned + Compact::tile_type::internal_halos);
        };
        int64_t compact_cost = cost(compact.strips(), compact.rows());
        int64_t wide_cost = cost(wide.strips(), wide.rows());
        auto compact_warps = Compact::resident_warps(compact.rows(), moments, shared);
        auto wide_warps = Wide::resident_warps(wide.rows(), moments, shared);
        if (compact_warps * wide_cost > wide_warps * compact_cost) return compact;
        return wide;
    }
};

} // namespace stencil
