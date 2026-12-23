"""Contract between serialized controls, typed dispatch and JAX transformations."""

import json
from dataclasses import FrozenInstanceError, asdict, fields, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from gyaradax.core.config import (
    SBP,
    Backend,
    DriftGradPType,
    InitialCondition,
    LinearArithmetic,
    Native,
    ParallelClosure,
    SBPDamping,
    SBPOrigin,
)
from gyaradax.core.params import (
    GKParams,
    gkparams_from_config,
    gkparams_from_input_and_geometry,
    gkparams_from_runtime,
)


def test_views_partition_inputs_without_duplicating_serialized_state():
    p = GKParams()
    names = [
        f.name
        for group in (p.physics, p.numerics, p.integration, p.execution)
        for f in fields(group)
        if f.name not in ("parallel", "parallel_disp")
    ]
    names.extend(("parallel_closure", "sbp_origin", "sbp_damping", "disp_par", "sbp_disp", "q", "eps", "shat"))
    assert sorted(names) == sorted(vars(p)) == sorted(asdict(p))
    assert p.numerics.parallel == SBP(SBPDamping.CURVATURE, SBPOrigin.CONSTRAINED)
    assert p.integration.finit is InitialCondition.COSINE2
    assert p.physics.drift_gradp_type is DriftGradPType.FULL_DRIFT
    assert p.execution.backend is Backend.CUDA
    with pytest.raises(FrozenInstanceError):
        p.execution.backend = Backend.AUTO


def test_solver_defaults_and_explicit_overrides():
    config = OmegaConf.create({"solver": {}, "grid": {}})
    for params in (gkparams_from_config(config), gkparams_from_runtime({})):
        assert params.execution.backend is Backend.CUDA
        assert params.numerics.parallel.closure is ParallelClosure.SBP_4_2_LINKED
        assert params.numerics.parallel.damping is SBPDamping.CURVATURE

    config.solver.update(backend="jax", parallel_closure="native")
    params = gkparams_from_config(config)
    assert params.execution.backend is Backend.JAX
    assert params.numerics.parallel == Native()


def test_removed_nonlinear_safety_factor_is_rejected():
    config = OmegaConf.create({"solver": {"fac_dtim_nl": 0.4}, "grid": {}})
    with pytest.raises(ValueError, match=r"solver\.fac_dtim_nl"):
        gkparams_from_config(config)


def test_parallel_strength_belongs_to_one_closure():
    sbp = GKParams()
    assert sbp.numerics.parallel_disp == 0.1
    assert replace(sbp, parallel_closure="native").numerics.parallel_disp == 1.0
    assert replace(sbp, sbp_disp=0.3).numerics.parallel_disp == 0.3
    assert GKParams(parallel_closure="native", disp_par=0.0).numerics.parallel_disp == 0.0

    config = OmegaConf.create({"solver": {"disp_par": 1}, "grid": {}})
    with pytest.raises(ValueError, match="Set sbp_disp"):
        gkparams_from_config(config)
    assert gkparams_from_config(config, parallel_closure="native").disp_par == 1.0
    with pytest.raises(ValueError, match="Set disp_par"):
        GKParams(parallel_closure="native", sbp_disp=0.1)


def test_gkw_deck_strength_applies_to_native_only():
    deck = {"control": {"disp_par": 0.4}}
    native = gkparams_from_input_and_geometry(deck, {}, parallel_closure="native")
    assert native.numerics.parallel_disp == 0.4
    assert gkparams_from_input_and_geometry(deck, {}).numerics.parallel_disp == 0.1
    sbp = gkparams_from_input_and_geometry(deck, {}, sbp_disp=0.2)
    assert sbp.numerics.parallel_disp == 0.2


def test_replace_rebuilds_views_and_keeps_external_spelling():
    p = replace(
        GKParams(backend="jax", parallel_closure="native"),
        backend=Backend.CUDA,
        linear_arith="ds",
        parallel_closure="sbp_4_2_linked",
        sbp_damping="upwind",
        sbp_origin="constrained",
    )
    assert type(p.backend) is str
    assert p.execution.backend is Backend.CUDA
    assert p.execution.linear_arith is LinearArithmetic.DS
    scheme = p.numerics.parallel
    assert isinstance(scheme, SBP)
    assert scheme.closure is ParallelClosure.SBP_4_2_LINKED
    assert scheme.damping is SBPDamping.UPWIND
    assert scheme.origin is SBPOrigin.CONSTRAINED
    assert str(scheme.closure) == "sbp_4_2_linked"
    assert json.loads(json.dumps(asdict(p)))["backend"] == "cuda"
    with pytest.raises(ValueError, match="sbp_damping"):
        replace(p, parallel_closure="native")


@pytest.mark.parametrize(
    "key",
    [
        "backend",
        "linear_arith",
        "parallel_closure",
        "sbp_damping",
        "sbp_origin",
        "finit",
        "drift_gradp_type",
        "disp_par_conserve",
    ],
)
def test_unknown_choices_fail_at_construction(key):
    with pytest.raises(ValueError, match=key):
        GKParams(**{key: "unknown"})


def test_yaml_and_runtime_use_same_choices_with_source_specific_defaults():
    controls = {"backend": "auto", "non_linear": True, "parallel_closure": "sbp_4_2_linked"}
    cfg = OmegaConf.create(
        {
            "solver": controls,
            "physics": {"mas": [1, 0.25], "tmp": [1, 4], "de": [0.3, 0.7]},
            "grid": {"ns": 10},
            "collisions": {"freq_override": True, "freq": 0.3},
        }
    )
    yaml = gkparams_from_config(cfg)
    runtime = gkparams_from_runtime(controls)
    assert yaml.execution.backend is runtime.execution.backend is Backend.AUTO
    assert yaml.numerics.parallel == runtime.numerics.parallel
    assert not yaml.integration.adaptive_dt and runtime.integration.adaptive_dt
    np.testing.assert_array_equal(yaml.physics.de, [0.3, 0.7])
    assert yaml.physics.collisions and yaml.physics.coll_freq == 0.3
    np.testing.assert_array_equal(yaml.physics.vthrat, [1, 4])


def test_traced_views_share_leaves_and_rebuild_after_transform():
    p = GKParams(rlt=jnp.array([2.0, 3.0]), mas=jnp.array([1.0, 0.5]), beta=0.25)
    assert sum(leaf is p.mas for leaf in jax.tree.leaves(p)) == 1

    @jax.jit
    def loss(params):
        updated = replace(params, rlt=params.physics.rlt * params.physics.beta)
        return jnp.vdot(updated.physics.rlt, updated.physics.mas)

    grad = jax.grad(loss)(p)
    assert grad.physics.mas is grad.mas
    np.testing.assert_allclose(grad.physics.mas, [0.5, 0.75])
    np.testing.assert_allclose(grad.physics.rlt, [0.25, 0.125])
    assert grad.physics.beta == 3.5


def test_constrained_origin_checks_use_replaced_physics_and_grid():
    p = GKParams(
        parallel_closure="sbp_4_2_linked", sbp_origin="constrained", adiabatic_electrons=False
    )
    p.validate_origin_grid(7)
    with pytest.raises(ValueError, match="odd ns"):
        p.validate_origin_grid(8)
    with pytest.raises(ValueError, match="requires nlapar"):
        replace(p, nlbpar=True)
    with pytest.raises(ValueError, match="kinetic electrons"):
        replace(p, nlapar=True, adiabatic_electrons=True)
    replace(p, nlapar=True).validate_origin_grid(8)
