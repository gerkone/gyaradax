#pragma once

#include <gyaradax/types/windows.cuh>

namespace stencil {

// native parallel tables store nine shifts, only the central five can be nonzero
constexpr int parallel_width = 9;
constexpr int first_tap = parallel_width / 2 + Stream5::lower;
constexpr int end_tap = first_tap + Stream5::size;

} // namespace stencil
