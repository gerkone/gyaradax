#include <gyaradax/execution/native/parallel.cuh>
#include <gyaradax/execution/native/sweep.cuh>
#include <gyaradax/execution/native/velocity.cuh>
#include <gyaradax/ops/native/tables.cuh>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    using namespace stencil;
    using namespace electrostatic;
    if (argc != 11) return 1;
    auto arg = [&](int i) { return std::atoi(argv[i]); };
    const int sp = arg(1), nv = arg(2), mu = arg(3), ns = arg(4), nx = arg(5), ny = arg(6);
    const bool general = arg(7), projection = arg(8), wide = arg(9);
    if (ns > (general ? ParallelFamily::max_rows : max_rows)) return 2;
    const int spatial = ns * nx * ny;
    printf("field_chunks=%d projection_chunks=%d moment_threads=%d collision_chunk=%d "
           "collision_threads=%d first_tap=%d end_tap=%d\n",
           MomentTile::chunks(sp * nv * mu, spatial), MomentTile::chunks(nv * mu, spatial),
           MomentTile::threads, CollisionTile::chunk, CollisionTile::threads, first_tap, end_tap);
    SweepGrid g{nv, mu, ns, nx, ny, arg(10), {}};
    auto report = [&]<class Policy>(int chunk, size_t bytes) {
        printf("ky_tiles=%d ky_width=%d threads=%d velocity_chunk=%d shared_bytes=%zu "
               "launch_bound_threads=%d launch_bound_blocks=%d register_floor=%d\n",
               g.modes.count, g.modes.width, g.threads(), chunk, bytes,
               Policy::threads, Policy::blocks, Policy::register_floor);
        return cudaSuccess;
    };
    if (general) {
        return ParallelFamily::plan<StageColumns>(ns, ny, wide, [&]<class Policy>(ModeTile modes) {
            g.modes = modes;
            auto bytes = projection ? ParallelScratch<true>::bytes(g.threads())
                                    : ParallelScratch<false>::bytes(g.threads());
            return report.template operator()<Policy>(1, bytes);
        });
    }
    return SweepFamily<false, Boundary::zero>::select(g, [&]<class Policy>() {
        return report.template operator()<Policy>(Policy::chunk, Scratch<double2>::bytes(g.threads()));
    });
}
