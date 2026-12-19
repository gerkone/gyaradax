#include "kernels/native/parallel.cuh"
#include "kernels/native/linear_rhs_es.cuh"
#include "kernels/sbp/volume.cuh"
#include "recipe.h"

auto instantiate() { return Selected::kernel(); }
