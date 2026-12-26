"""Common RK4 steps for reference comparisons."""

from typing import Any, NamedTuple

import jax

from gyaradax.solver.rk4 import gksolve
from gyaradax.solver.stages import first_stages, last_stage


class RKResult(NamedTuple):
    df: Any
    carry: Any
    fields: Any
    sums: Any


@jax.jit
def step_jitted(prev_df, geom, params, state, pre):
    return gksolve(prev_df, geom, params, state, n_steps=1, pre=pre)


def run_stages(df, geometry, params, ops, dt, carry, plan, metric=None):
    """Run all four stages without the projection and field solve that end a step."""
    start = first_stages(df, geometry, params, ops, dt, carry, plan, metric)
    end, final = last_stage(start, geometry, params, ops, dt, plan)
    return RKResult(end, final, start.fields, start.sums)
