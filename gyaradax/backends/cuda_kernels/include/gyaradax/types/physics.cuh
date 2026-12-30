#pragma once

namespace stencil {

struct VolumeTerms {
    int upwind_rank;
    bool has_apar, rk, collisions;
    // restores the self-collision momentum and energy
    bool conserve = false;
    // accumulates the quadratic forms of the adaptive step
    bool measured = false;
    // upwinded differences without face lifts
    bool native = false;
    // native source projection or sbp energy projection
    bool projected = false;
    bool mode_taps = false;

    consteval bool sbp() const { return !native; }
    consteval bool upwind() const { return upwind_rank != 0; }
    consteval bool curvature() const { return sbp() && !upwind() && !projected; }
    consteval bool energy_projection() const { return sbp() && projected; }
    consteval bool source_projection() const { return native && projected; }
    // carries the charge weighted by a function of the velocity
    consteval bool speed() const { return curvature() || source_projection(); }
    consteval int stream_width() const { return native ? 6 : upwind() ? 10 : 8; }
    // weights of both magnetic moment neighbours, then their maxwellian for the reconstruction
    consteval int neighbour_width() const { return 6 + 2 * has_apar; }
    // velocity moments carried to the next stage
    consteval int moments() const { return rk ? 1 + sbp() + speed() + has_apar + 2 * conserve : 0; }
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
