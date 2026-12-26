#pragma once

namespace stencil {

struct Fields {
    bool apar, bpar;
};

struct ParallelTerms {
    Fields fields;
    bool conservative, rk, collisions;
};

struct ElectrostaticTerms {
    bool double_single, collisions, rk;

    consteval bool compact() const { return double_single && !collisions; }
};

struct VolumeTerms {
    int upwind_rank;
    bool has_apar, rk, collisions;
    // restores the self-collision momentum and energy
    bool conserve = false;
    // accumulates the quadratic forms of the adaptive step
    bool measured = false;

    consteval bool upwind() const { return upwind_rank != 0; }
    consteval int stream_width() const { return upwind() ? 10 : 8; }
    // weights of both magnetic moment neighbours, then their maxwellian for the reconstruction
    consteval int neighbour_width() const { return 6 + 2 * has_apar; }
    // velocity moments carried to the next stage
    consteval int moments() const { return rk ? 2 + !upwind() + has_apar + 2 * conserve : 0; }
};

template <class Run>
constexpr auto specialize(Run run) {
    return run.template operator()<>();
}

template <class Run, class... Rest>
constexpr auto specialize(Run run, bool flag, Rest... rest) {
    auto step = [&]<bool Value>() {
        return specialize([&]<bool... Tail>() {
            return run.template operator()<Value, Tail...>();
        }, rest...);
    };
    return flag ? step.template operator()<true>() : step.template operator()<false>();
}

} // namespace stencil
