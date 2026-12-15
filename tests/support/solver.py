"""Common compiled RK4 step for reference comparisons."""

import jax
from gyaradax.solver.rk4 import gksolve


@jax.jit
def step_jitted(prev_df, geom, params, state, pre):
    return gksolve(prev_df, geom, params, state, n_steps=1, pre=pre)
