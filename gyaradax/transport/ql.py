"""ql-gyx: a linear gyaradax solve per radius, saturated by a quasilinear rule."""

import dataclasses
from typing import Annotated, Any, Dict, Literal, Optional, Tuple

import jax
import jax.numpy as jnp
import pydantic

from gyaradax.core.params import GKParams
from gyaradax.quasilinear import point_eval
from gyaradax.quasilinear import calibration

from . import base
from .base import STATIC

RuntimeParams = base.RuntimeParams


@dataclasses.dataclass(kw_only=True, frozen=True, eq=False)
class GyaradaxQLTransportModel(base.GyaradaxTransportModel):
    """Quasilinear gyaradax transport model."""

    n_steps_linear: int
    linear_time: Optional[float]
    spinup_time: Optional[float]
    rule: str
    rule_options: Tuple[Tuple[str, Any], ...]
    calibration: str
    cn: float
    early_stop: bool
    early_stop_block: int
    early_stop_atol: float
    early_stop_rtol: float
    early_stop_min_steps: int
    early_stop_patience: int
    warm_start: bool
    warm_start_steps: int

    @classmethod
    def from_config(cls, cfg) -> "GyaradaxQLTransportModel":
        if (cfg.linear_time is None) != (cfg.spinup_time is None):
            raise ValueError("Set `linear_time` and `spinup_time` together.")
        if cfg.dispatch == "jax" and cfg.linear_time is None and cfg.early_stop:
            raise ValueError(
                "dispatch='jax' requires early_stop=False or linear_time set "
                "(adaptive early stopping uses a data-dependent while_loop that breaks reverse-mode AD "
                "and can jump step counts under perturbation)."
            )
        options = tuple(sorted((cfg.rule_options or {}).items()))
        electrons = "kinetic" if cfg.kinetic else "adiabatic"
        if cfg.rule not in point_eval.RULES_GYX and cfg.cn is not None:
            return super().from_config(cfg, rule_options=options, cn=float(cfg.cn), calibration="")
        if not cfg.calibration and cfg.preset() not in calibration.WEIGHTS:
            raise ValueError(
                f"no bundled weight set for the grid preset {cfg.preset()!r} (has {sorted(calibration.WEIGHTS)}): "
                "set `calibration` to a weight set, or `cn` with rule canonical or sat0."
            )
        path = str(cfg.calibration or calibration.bundled(cfg.preset()))
        # the record must exist and be fitted for these electrons
        fitted = calibration.parameters(calibration.load(cfg.rule, path), electrons)
        if cfg.rule in point_eval.RULES_GYX:
            return super().from_config(cfg, rule_options=options, cn=float(cfg.cn if cfg.cn is not None else 1.0),
                                       calibration=path)
        return super().from_config(cfg, rule_options=options, cn=float(fitted["cn"]), calibration=path)

    def _rule_args(self):
        if self.rule in point_eval.RULES_GYX:
            cal = calibration.load(self.rule, self.calibration)
            options = {**calibration.parameters(cal, "kinetic" if self.kinetic else "adiabatic"),
                       "dky": self.krhomax / (self.nky - 1)}
            return dict(rule_options={**options, **dict(self.rule_options)}, cn=self.cn)
        return dict(rule_options=dict(self.rule_options), cn=self.cn)

    def _warm_df_shape(self) -> Optional[Tuple[int, ...]]:
        if not self.warm_start:
            return None
        shape = (self.nvpar, self.nmu, self.ns, self.nkx, self.nky)
        return (2, *shape) if self.kinetic else shape

    def _per_radius(
        self, params: GKParams, geom: Dict[str, Any], df_prev: Optional[jax.Array] = None, warm: Optional[jax.Array] = None
    ) -> Tuple[Any, ...]:
        grid = (self.nvpar, self.nmu, self.ns, self.nkx, self.nky)
        df0, n_steps, spinup = None, self.n_steps_linear, self.spinup_time
        if df_prev is not None:
            seed = point_eval.initial_df(*grid, nsp=2 if self.kinetic else 0)
            df0 = jnp.where(warm, df_prev.astype(jnp.complex128), seed)
            if self.early_stop:
                n_steps = jnp.where(warm, self.warm_start_steps, self.n_steps_linear)
            if spinup is not None:
                spinup = jnp.where(warm, 0.0, spinup)
        return point_eval.ql_at_point(
            params,
            geom,
            grid,
            rule=self.rule,
            **self._rule_args(),
            n_steps_linear=n_steps,
            linear_time=self.linear_time,
            spinup_time=spinup,
            early_stop=self.early_stop,
            early_stop_opts=dict(
                block=self.early_stop_block,
                min_steps=self.early_stop_min_steps,
                atol=self.early_stop_atol,
                rtol=self.early_stop_rtol,
                patience=self.early_stop_patience,
            ),
            return_diagnostics=True,
            df0=df0,
            return_df=df0 is not None,
        )


class GyaradaxQLConfig(base.GyaradaxConfig):
    """Config of the ql-gyx transport model (fields in docs/applications/torax.md)."""

    model_name: Annotated[Literal["ql-gyx"], STATIC] = "ql-gyx"
    n_steps_linear: Annotated[int, STATIC] = 2000
    linear_time: Annotated[Optional[pydantic.PositiveFloat], STATIC] = None
    spinup_time: Annotated[Optional[pydantic.NonNegativeFloat], STATIC] = None
    rule: Annotated[str, STATIC] = "sat2"
    rule_options: Annotated[Optional[Dict[str, Any]], STATIC] = None
    calibration: Annotated[Optional[str], STATIC] = None
    cn: Annotated[Optional[float], STATIC] = None
    early_stop: Annotated[bool, STATIC] = True
    early_stop_block: Annotated[int, STATIC] = 100
    early_stop_atol: Annotated[float, STATIC] = 1e-4
    early_stop_rtol: Annotated[float, STATIC] = 1e-3
    early_stop_min_steps: Annotated[int, STATIC] = 200
    early_stop_patience: Annotated[int, STATIC] = 2
    warm_start: Annotated[bool, STATIC] = True
    warm_start_steps: Annotated[int, STATIC] = 1000

    def preset(self) -> str:
        return self.grid_preset or ("kinetic_linear" if self.kinetic else "adiabatic")

    def build_transport_model(self) -> GyaradaxQLTransportModel:
        return GyaradaxQLTransportModel.from_config(self)
