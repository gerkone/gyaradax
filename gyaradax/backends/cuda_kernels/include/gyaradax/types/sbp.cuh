#pragma once

#include <cuda_runtime.h>

namespace sbp {

using Z = double2;
inline constexpr int min_cells = 8;

// Distinct tags let disabled fields have the same address.
template <bool Enabled, class T, int Tag = 0> struct OptionalField {};
template <class T, int Tag> struct OptionalField<true, T, Tag> {
    T value;
};

} // namespace sbp
