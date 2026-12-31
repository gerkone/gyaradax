"""Bind numerical data and static implementation choices for repeated solver calls."""

import dataclasses
from typing import Any, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp

from gyaradax.backends import create_ops
from gyaradax.backends.ops import SolverOps
from gyaradax.backends.planning import ExecutionPlan
from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre, GKState
from gyaradax.io import gkw
from gyaradax.operators.poisson import calculate_phi
from gyaradax.operators.precompute import linear_precompute, stage_coefficients
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.operators.sbp_origin import project_origin
from gyaradax.sharding import GridShape, distributed, grid_shape_from, shard_df
from gyaradax.solver.initialization import init_f
from gyaradax.solver.rk4 import advance, default_state, mode_amplitude


class SolverState(NamedTuple):
    """The evolving distribution and the integration history needed to resume."""

    df: jax.Array
    time_state: GKState


class RunResult(NamedTuple):
    state: SolverState
    phi: jax.Array
    fluxes: Any
    dt_info: dict[str, jax.Array] | None


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class PreparedSolver:
    """One phase-space grid and its operators. Only arrays cross the JIT boundary."""

    geometry: dict[str, jax.Array]
    params: GKParams
    grid: GridShape
    ops: SolverOps
    plan: ExecutionPlan

    @property
    def pre(self) -> GKPre:
        return self.ops.pre

    @property
    def shape(self) -> tuple[int, ...]:
        return self.grid.distribution_shape(kinetic=not self.params.physics.adiabatic_electrons)

    def initialize(self, *, seed: int = 42) -> SolverState:
        """Create a fresh distribution and its initial mode amplitudes."""
        return _initialize(self.geometry, self.params, self.pre, seed)

    def load_gkw(self, path: str) -> SolverState:
        """Start the time and growth windows from a GKW distribution dump."""
        df, info = gkw.load_gkw_dump(path, self.grid[1:], n_species=self.grid.nsp)
        df = shard_df(df.reshape(self.shape), self.ops.mesh, self.grid)
        return SolverState(*_initial_state(df, self.geometry, self.params, self.pre, info["time"]))

    def run(self, state: SolverState, *, steps: int, return_dt_info: bool = False) -> RunResult:
        """Advance a block. Pass the result's state to the next call."""
        if state.df.shape != self.shape:
            raise ValueError(
                f"Distribution shape {state.df.shape} does not match grid {self.shape}"
            )
        df, (phi, fluxes), history, *info = advance(
            state.df,
            self.geometry,
            self.params,
            state.time_state,
            steps,
            self.ops,
            return_dt_info,
            self.plan,
        )
        return RunResult(SolverState(df, history), phi, fluxes, info[0] if info else None)


def prepare_solver(
    geometry: dict[str, jax.Array], params: GKParams, *, curvature_weight=None
) -> PreparedSolver:
    """Normalize species, build coefficients and resolve a plan without allocating df.

    A nonnegative scalar, parallel profile or (s, kx, ky) array in
    curvature_weight selects projected SBP curvature on JAX. It is the
    complete weight of each second-difference row. A constrained origin
    applies it to h over shared velocity nodes. Omit it for the configured
    operator.
    """
    geometry = species_geometry(geometry, params)
    grid = grid_shape_from(params, geometry)
    pre = linear_precompute(geometry, params, curvature_weight=curvature_weight)
    ops = create_ops(pre, params)
    shape = grid.distribution_shape(kinetic=not params.physics.adiabatic_electrons)
    plan = ops.plan(jax.ShapeDtypeStruct(shape, jnp.complex128), params)
    return PreparedSolver(geometry, params, grid, ops, plan)


def _initial_state(df, geometry, params, pre, time=0.0):
    def start(d, p):
        origin = p.origin if p is not None else None
        if origin is not None:
            d = project_origin(jnp.asarray(d), params, origin)
        phi = calculate_phi(geometry, d, params=params, pre=p)
        state = dataclasses.replace(
            default_state(nky=len(geometry["krho"])),
            time=jnp.asarray(time, dtype=jnp.float64),
            window_start_amp=mode_amplitude(phi, geometry, params.integration.norm_eps),
        )
        return d, state

    # initialize all history leaves on the same mesh as subsequent blocks
    return (jax.jit(start) if distributed(df) else start)(df, pre)


def gk_init(
    geometry: Dict[str, jnp.ndarray],
    params: GKParams,
    pre: Optional[GKPre] = None,
    *,
    seed: int = 42,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray], GKState]:
    """Create the initial ``(df, geometry, state)``, without I/O.

    For kinetic electrons the returned geometry uses the species arrays
    from ``params`` for the field solve and diagnostics.

    Args:
        geometry: Geometry dict.
        params: Run parameters; ``finit`` and ``amp_init`` set the initial condition.
        pre: Stage coefficients for this geometry, if already available.
        seed: Seed for the noise profiles.

    Returns:
        ``(df, geometry, state)``.
    """
    geometry = species_geometry(geometry, params)
    initial = _initialize(geometry, params, pre, seed)
    return initial.df, geometry, initial.time_state


def _initialize(geometry, params, pre, seed) -> SolverState:
    df = init_f(
        geometry,
        seed=seed,
        finit=params.integration.finit,
        amp_init_real=params.integration.amp_init,
        norm_eps=params.integration.norm_eps,
        params=params,
    )
    if pre is None and (params.constrained_origin or params.physics.nlbpar):
        pre = stage_coefficients(geometry, params)
    return SolverState(*_initial_state(df, geometry, params, pre))
