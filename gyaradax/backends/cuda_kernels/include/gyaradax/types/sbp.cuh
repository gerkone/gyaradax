#pragma once

#include <cuda_runtime.h>

namespace sbp {

using Z = double2;
// Each reciprocal link couples four rows per side. Open traces have a zero fourth weight.
inline constexpr int closure_rows = 4;
inline constexpr int min_cells = 2 * closure_rows;

// Distinct tags let disabled fields have the same address.
template <bool Enabled, class T, int Tag = 0> struct OptionalField {};
template <class T, int Tag> struct OptionalField<true, T, Tag> {
    T value;
};

struct Empty {};

} // namespace sbp
