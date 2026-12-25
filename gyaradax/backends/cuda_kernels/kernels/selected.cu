#include "kernels/native/linear_rhs_ds.cuh"
#include "kernels/sbp/volume.cuh"
#include "recipe.h"

auto instantiate() { return Selected::kernel(); }
