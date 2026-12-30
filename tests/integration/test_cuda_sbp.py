"""CUDA summation-by-parts kernels and fused stages against JAX."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax import sharding
from gyaradax.backends import _sbp, create_ops
from gyaradax.backends._cuda import CUDAOps
from gyaradax.backends.cuda import dispatch, sweep
from gyaradax.backends.cuda.library import register_ffi
from gyaradax.backends.planning import CollisionStrategy, RKStrategy
from gyaradax.core.config import SBPDamping
from gyaradax.core.sbp import SBPCoefficients
from gyaradax.operators import sbp_parallel as sbp
from gyaradax.operators.fields import g_to_f, stage_carry, stage_fields
from gyaradax.operators.precompute import (
    linear_precompute,
    stage_coefficients,
)
from gyaradax.operators.sbp_parallel import (
    _face_correction,
    _face_values,
    _parallel_stencil,
    _third,
    _traces,
    block_weights,
    slice_sbp_ky,
)
from gyaradax.solver.prepare import gk_init
from gyaradax.solver.rk4 import gksolve
from gyaradax.solver.stability import free_energy_metric
from tests.support.cases import noisy_case
from tests.support.sbp import _assert_close, _case, _grid_case, _mode_weights, _state, quadrature_id
from tests.support.solver import run_stages

pytestmark = pytest.mark.cuda

CONSERVING = {
    "collisions": True,
    "coll_freq_override": True,
    "coll_freq": 0.1,
    "coll_mom_conservation": True,
    "coll_ene_conservation": True,
}


@pytest.mark.parametrize(
    "model", ["adiabatic", "adiabatic_em", "kinetic", "em", "bpar_only", "compressive"]
)
@pytest.mark.parametrize(
    "nv,quadrature",
    [(8, None), (9, None), (9, "balanced"), (32, None), (48, None)],
    ids=quadrature_id,
)
def test_cuda_upwind_factors(model, nv, quadrature):
    """Check both incident projections and both masked pole sums on full and sliced grids."""
    register_ffi()
    _, params, pre, _ = _grid_case(model, nv, quadrature, nmu=3, damping="upwind")
    g = _state(pre)
    _, (phi, apar, bpar) = stage_fields(g, params, pre)
    psi = sbp._gyro_field(phi, bpar, pre)
    bessel = pre.species.bessel if apar is not None else None
    vfac = pre.fields.apar_chi_vfac if apar is not None else None
    data = pre.sbp
    f = g_to_f(g, apar, params, pre)
    d = _third(data.amplitude * (f + data.maxwell * psi), data)
    if g.ndim == 5:
        g, d = g[None], d[None]
    basis = data.volume_basis

    def project(q):
        return jnp.sum(q[:, None] * d[:, :, :, None], axis=2)

    hl = project(basis)
    hr = project(sbp._forward(basis, data.plus))
    solve = sbp._zolotarev_paired if quadrature is None else sbp._zolotarev_general
    ol, right = jax.jit(solve)(hl, sbp._backward(hr, data.minus), data.volume_upwind)
    valid = sbp._complete_windows(g.shape[-3], data)
    expected = (
        hl,
        hr,
        jnp.where(valid, ol, 0),
        jnp.where(valid, sbp._forward(right, data.plus), 0),
    )
    for block, ky in ((data, slice(None)), (slice_sbp_ky(data, 1), slice(1, 2))):
        links = _sbp._links(block)
        inputs = [x[..., ky] if x is not None else None for x in (g, psi, apar, bessel)]
        projected = _sbp._upwind_project(*inputs, vfac, block, links)
        lifted = _sbp._upwind_zolotarev(*projected, block.volume_upwind, links)
        for actual, ref in zip((*projected, *lifted), expected):
            _assert_close(actual, ref[..., ky], 5e-14)


@pytest.mark.parametrize(
    "model", ["adiabatic", "adiabatic_em", "kinetic", "em", "bpar_only", "compressive"]
)
def test_cuda_upwind_volume(model):
    """Check mixed and physical inputs with partial Fourier tiles."""
    geom, params, _, _ = _case(
        model, ns=19, nvpar=9, damping="upwind", compute=stage_coefficients
    )
    params = replace(params, backend="cuda", drive_scale=1.0, disp_vp=0.1)
    pre = stage_coefficients(geom, params)
    g = _state(pre)
    ops = create_ops(pre, params)
    ref = create_ops(pre, replace(params, backend="jax"))
    rhs, phi, apar, bpar = ref.linear_stage(g, geom, params)
    f = g_to_f(g, apar, params, pre)
    _assert_close(ops.linear_rhs(f, phi, params, apar, bpar), rhs, 5e-14)
    _assert_close(ops.linear_stage(g, geom, params)[0], rhs, 5e-14)


@pytest.mark.parametrize("mixed", [False, True], ids=("fp64", "mixed"))
@pytest.mark.parametrize(
    "config,ns,nkx,nky,physics,mesh",
    [
        pytest.param("adiabatic/nonlinear/itg_high_shear.yaml", 16, 7, 4, {}, {}, id="adiabatic"),
        pytest.param("kinetic/nonlinear/benchmark.yaml", 18, 11, 5, {}, {}, id="kinetic_es"),
        pytest.param("em/nl_em_apar.yaml", 9, 11, 5, {}, {}, id="apar"),
        pytest.param(
            "em/nl_em_apar.yaml",
            9,
            11,
            5,
            {},
            {"n_gpus_sp": 2},
            marks=pytest.mark.multi_device,
            id="apar_species",
        ),
        pytest.param(
            "em/nl_em_apar.yaml",
            9,
            11,
            5,
            {},
            {"n_gpus_mu": 2},
            marks=pytest.mark.multi_device,
            id="apar_mu",
        ),
        pytest.param(
            "em/nl_em_apar.yaml",
            9,
            11,
            5,
            {"nlapar": False, "nlbpar": True, "sbp_origin": "frozen"},
            {},
            id="bpar_only",
        ),
        pytest.param(
            "em/nl_em_apar.yaml",
            37,
            7,
            5,
            {"sbp_damping": "upwind", "nlbpar": True, "collisions": True, "coll_freq": 1e-3},
            {},
            id="compressive_collisions",
        ),
        *(
            pytest.param(
                config,
                ns,
                7,
                5,
                {"parallel_closure": "native", **physics},
                {},
                id=f"native_{name}",
            )
            for config, ns, physics, name in (
                ("adiabatic/nonlinear/itg_high_shear.yaml", 16, {}, "adiabatic"),
                ("em/nl_em_apar.yaml", 19, {"nlbpar": True, "disp_par_conserve": 2}, "projected"),
                ("em/nl_em_apar.yaml", 5, CONSERVING, "conserving"),
            )
        ),
        *(
            pytest.param(
                "em/nl_em_apar.yaml",
                19,
                7,
                5,
                {"sbp_damping": damping, **CONSERVING},
                mesh,
                marks=[pytest.mark.multi_device] if mesh else [],
                id=f"conserving_{name}",
            )
            for damping, mesh, name in (
                ("curvature", {}, "curvature"),
                ("upwind", {}, "upwind"),
                ("curvature", {"n_gpus_sp": 2}, "species"),
                ("curvature", {"n_gpus_mu": 2}, "mu"),
            )
        ),
    ],
)
def test_cuda_stage_measurements(config, ns, nkx, nky, physics, mesh, mixed):
    """Compare CUDA states with JAX and fused sums with explicit single-device reductions."""
    df, geom, params, _ = noisy_case(
        config,
        {"ns": ns, "nkx": nkx, "nky": nky, "nvpar": 8, "nmu": 4},
        {
            "backend": "cuda",
            "fused_linear": True,
            "mixed_precision": mixed,
            "non_linear": True,
            **physics,
        },
    )
    pre = stage_coefficients(geom, params)
    grid = sharding.grid_shape_from(params, geom)

    def advance(p, coefficients, *, explicit=False):
        metric = free_energy_metric(geom, p, coefficients)
        ops = create_ops(coefficients, p)
        initial = sharding.shard_df(df, ops.mesh, grid)
        plan = ops.plan(initial, p)
        if p.backend == "cuda":
            assert plan.rk is RKStrategy.VOLUME
        if explicit:
            plan = replace(plan, rk=RKStrategy.EXPLICIT)

        @jax.jit
        def step(g):
            carry = stage_carry(g, p, coefficients)
            result = run_stages(g, geom, p, ops, 0.001, carry, plan, metric)
            return result.df, result.sums

        output, sums = step(initial)
        assert output.sharding.is_equivalent_to(initial.sharding, initial.ndim)
        return output, sums

    cuda = replace(params, **mesh)
    actual, sums = advance(cuda, stage_coefficients(geom, cuda) if mesh else pre)
    reference, expected = advance(replace(params, backend="jax"), pre)
    assert len(actual.addressable_shards) == cuda.n_gpus_sp * cuda.n_gpus_mu
    assert jax.tree.structure(sums) == jax.tree.structure(expected)
    _assert_close(actual, reference, 1e-6 if mixed else 5e-14)
    _assert_close(sums.blocks.state, expected.blocks.state, 5e-14)
    _assert_close(sums.total.state, expected.total.state, 5e-14)
    if mixed:
        # hold the fp32 bracket fixed when differencing nearly equal stages
        explicit, expected = advance(params, pre, explicit=True)
        _assert_close(actual, explicit, 5e-14)
    for value, ref in zip(jax.tree.leaves(sums), jax.tree.leaves(expected), strict=True):
        assert value.shape == ref.shape
        _assert_close(value, ref, 5e-11)


@pytest.mark.parametrize(
    "model,ns,nv,idisp,quadrature,conserve",
    [
        ("adiabatic", 8, 8, 2, None, False),
        ("kinetic", 18, 12, 1, None, False),
        ("kinetic", 19, 9, 2, None, False),
        ("adiabatic", 24, 8, 2, None, False),
        ("kinetic", 37, 8, 1, None, False),
        ("compressive", 21, 8, 2, None, False),
        ("compressive", 18, 8, 1, None, False),
        ("em", 11, 9, 1, "balanced", False),
        ("compressive", 9, 9, 2, None, False),
        ("compressive", 53, 9, 2, None, False),
        ("kinetic", 18, 12, 1, None, True),
        ("compressive", 21, 8, 2, None, True),
    ],
    ids=quadrature_id,
)
def test_cuda_sbp_volume(model, ns, nv, idisp, quadrature, conserve):
    """Check physical and mixed inputs, both RK outputs and every carried contraction."""
    geom, params, _, _ = _grid_case(model, nv, quadrature, ns=ns)
    params = replace(params, backend="cuda", disp_vp=0.1, drive_scale=1.0, idisp=idisp)
    if conserve:
        params = replace(params, fused_linear=True, **CONSERVING)
    _check_volume(geom, params, conserve)


@pytest.mark.parametrize(
    "model,ns,box,quadrature,conserve,shared",
    [
        ("adiabatic", 9, True, None, False, False),
        ("adiabatic_em", 19, True, None, False, False),
        ("kinetic", 17, False, "one-sided", False, False),
        ("em", 11, True, "balanced", False, False),
        ("bpar_only", 17, True, None, False, False),
        ("compressive", 37, True, None, True, False),
        ("adiabatic", 13, True, None, False, True),
        ("em", 17, False, None, True, True),
        ("compressive", 37, True, None, True, True),
    ],
)
def test_cuda_projected_curvature(model, ns, box, quadrature, conserve, shared):
    geom, params, _, _ = _grid_case(model, 9, quadrature, ns=ns, box=box)
    params = replace(params, backend="cuda", drive_scale=1.0, disp_vp=0.1)
    if conserve:
        params = replace(params, fused_linear=True, **CONSERVING)
    shape = (ns, len(geom["kxrh"]), len(geom["krho"]))
    weight = np.linspace(0.1, 1, ns) if shared else _mode_weights(shape)
    _check_volume(geom, params, conserve, weight)


def _check_volume(geom, params, conserve, weight=None):
    pre = stage_coefficients(geom, params, curvature_weight=weight)
    g = _state(pre)
    ops = create_ops(pre, params)
    ref = create_ops(pre, replace(params, backend="jax"))
    plan = ops.plan(g, params)
    assert plan.rk is RKStrategy.VOLUME
    assert plan.collisions is (CollisionStrategy.FUSED if conserve else CollisionStrategy.OFF)
    if weight is not None:
        assert "Projected curvature" in str(plan)
    moments, fields = stage_fields(g, params, pre)
    phi, apar, bpar = fields
    f = g_to_f(g, apar, params, pre)
    rhs = ref.linear_stage(g, geom, params)[0]
    _assert_close(ops.linear_rhs(f, phi, params, apar, bpar), rhs, 5e-14)
    _assert_close(ops.linear_stage(g, geom, params)[0], rhs, 5e-14)
    if weight is not None and apar is not None:
        without_apar = ref.linear_rhs(f, phi, params, bpar=bpar)
        _assert_close(ops.linear_rhs(f, phi, params, bpar=bpar), without_apar, 5e-14)
    if params.non_linear:
        rhs = rhs + ref.nonlinear_term_iii(g, phi, apar=apar, bpar=bpar)
    # Recover the first sum from mixed g2. Using the skin-corrected f2
    # instead would contaminate the second sum with an A_parallel term.
    empty, half, carry, _ = ops.rk_stage(g, fields, params, g, None, None, 0.03, moments, plan=plan)
    assert empty is None
    _assert_close(half, g + 0.03 * rhs, 5e-14)
    second_moments, second_fields = stage_fields(half, params, pre, carry)
    second = ref.linear_stage(half, geom, params)[0]
    if params.non_linear:
        phi2, apar2, bpar2 = second_fields
        second += ref.nonlinear_term_iii(half, phi2, apar=apar2, bpar=bpar2)
    total, _, _, _ = ops.rk_stage(
        half, second_fields, params, g, None, 0.02, 0.03, second_moments, plan=plan
    )
    _assert_close(total, g + 0.01 * rhs + 0.02 * second, 5e-14)
    for prev in (g, None):
        acc, stage, sums, _ = ops.rk_stage(
            g, fields, params, prev, 2 * g, 0.01, 0.03, moments, plan=plan
        )
        _assert_close(acc, 2 * g + 0.01 * rhs, 5e-14)
        if prev is None:
            assert stage is None
        else:
            _assert_close(stage, g + 0.03 * rhs, 5e-14)
        expected = stage_carry(acc if prev is None else stage, params, pre)
        assert jax.tree.structure(sums) == jax.tree.structure(expected)
        for actual, reference in zip(jax.tree.leaves(sums), jax.tree.leaves(expected)):
            _assert_close(actual, reference, 5e-14)


@pytest.mark.parametrize(
    "model,ns,nv,damping,collisions",
    [
        ("em", 11, 9, "curvature", False),
        ("compressive", 19, 9, "curvature", False),
        ("kinetic", 37, 8, "curvature", True),
        ("compressive", 19, 9, "upwind", True),
        ("adiabatic", 53, 8, "upwind", False),
    ],
)
def test_cuda_sbp_volume_layouts(model, ns, nv, damping, collisions):
    """Require identical RHS and RK outputs from the compact, wide and dispatched layouts."""
    geom, params, _, _ = _case(
        model, ns=ns, nvpar=nv, damping=damping, compute=stage_coefficients
    )
    params = replace(
        params, backend="cuda", drive_scale=1.0, disp_vp=0.1,
        fused_linear=True, collisions=collisions, coll_freq=1e-3
    )
    pre = stage_coefficients(geom, params)
    register_ffi()
    g = _state(pre)
    moments, fields = stage_fields(g, params, pre)
    for rk in (None, (g, 2 * g, None, 0.01, 0.03)):
        outputs = [
            sweep.volume(
                g,
                fields,
                moments,
                params,
                pre,
                mixed=True,
                collision=dispatch.volume_collisions(params, pre),
                rk=rk,
                layout=layout,
            )
            for layout in sweep.VolumeLayout
        ]
        reference = jax.tree.leaves(outputs[0])
        for output in outputs[1:]:
            for actual, expected in zip(jax.tree.leaves(output), reference, strict=True):
                np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("paired", [True, False], ids=("paired", "unpaired"))
def test_cuda_sbp_face_tiles(paired):
    """Exercise a partial second tile, rank > 2 and a nontrivial reciprocal link."""
    register_ffi()
    rng = np.random.default_rng(42)
    nv, nm, ns = 45, 3, 8
    shape = (2, nv, nm, ns, 3, 1)
    g = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    psi = g[:, :1]
    minus = jnp.array([[2], [-1], [-1]], dtype=jnp.int32)
    plus = jnp.array([[-1], [-1], [0]], dtype=jnp.int32)
    links = jnp.stack((minus, plus))
    dim = 2 * (nv // 2 if paired else nv) * nm
    core = rng.normal(size=((4, 2) if paired else (4,)) + (dim, dim))
    correction = jnp.asarray(core + core.mT)
    stencil = _parallel_stencil(block_weights(ns), minus, plus)
    unit = jnp.ones_like(g[..., :1, :].real)
    data = SBPCoefficients(
        **vars(stencil),
        damping=SBPDamping.CURVATURE,
        active=jnp.ones_like(minus, dtype=bool),
        velocity=unit,
        mass=unit,
        faces=jnp.argwhere(links < 0),
        face_slot=jnp.array([[[-1], [0], [1]], [[2], [3], [-1]]], dtype=jnp.int32),
        amplitude=unit,
        maxwell=unit,
        mu_basis=jnp.asarray(rng.normal(size=(4, 2, nm, nm))),
        face_even_odd=correction if paired else None,
        face_correction=None if paired else correction,
    )
    x = data.amplitude * (g + data.maxwell * psi)
    traces = _traces(lambda i: x[..., i, :, :], data.trace)
    expected = _face_correction(_face_values(*traces, data), data)
    # A single-ky slice can have fewer open faces than its padded core.
    padded = jnp.concatenate((correction, correction[:1]))
    data = replace(
        data,
        trace=jnp.pad(data.trace, (0, 1)),
        mu_basis=jnp.concatenate((data.mu_basis, data.mu_basis[:1])),
        face_even_odd=padded if paired else None,
        face_correction=None if paired else padded,
    )
    actual = jnp.moveaxis(_sbp._face_response(g, psi, None, None, None, data), -1, 0)
    _assert_close(actual[:-1], expected, 5e-14)
    np.testing.assert_array_equal(actual[-1], 0)


@pytest.mark.parametrize("damping", ["curvature", "upwind"])
def test_cuda_sbp_periodic_volume(damping):
    """Linked corrections still contribute with no characteristic solve and uneven strips."""
    geom, params, _, _ = _case(
        "adiabatic_em", ns=37, nvpar=11, damping=damping, compute=stage_coefficients
    )
    nx, ny = geom["ixminus"].shape
    geom["ixminus"] = geom["ixplus"] = jnp.broadcast_to(jnp.arange(nx)[:, None], (nx, ny))
    pre = stage_coefficients(geom, params)
    assert pre.sbp.faces.shape[0] == 0
    g = _state(pre)
    cuda = create_ops(pre, replace(params, backend="cuda"))
    ref = create_ops(pre, replace(params, backend="jax"))
    rhs = cuda.linear_stage(g, geom, params)[0]
    _assert_close(rhs, ref.linear_stage(g, geom, params)[0], 5e-14)


@pytest.mark.parametrize("nonlinear", [False, True], ids=("linear", "nonlinear"))
@pytest.mark.parametrize(
    "damping,ns",
    [
        ("curvature", 8),
        ("curvature", 17),
        ("upwind", 8),
        ("upwind", 17),  # wide strip above the compact register limit
        ("upwind", 47),  # short last strip and partial mode tile
        ("projected", 13),
        ("projected", 14),
    ],
)
def test_cuda_sbp_scan(nonlinear, damping, ns):
    """Exercise the one-ky CFL path, normalized restart and adaptive nonlinear scan."""
    weight = 0.2 if damping == "projected" else None
    geom, params, _, _ = _case(
        "em", ns=ns, compute=stage_coefficients, damping="curvature" if weight else damping
    )
    if weight is not None:
        params = replace(params, fused_linear=True, **CONSERVING)
    params = replace(
        params,
        backend="cuda",
        drive_scale=1.0,
        non_linear=nonlinear,
        adaptive_dt=nonlinear,
        naverage=2,
    )
    _, geom, state = gk_init(geom, params)
    pre = linear_precompute(geom, params, curvature_weight=weight)
    g = _state(pre)
    out, (phi, _), _, info = gksolve(g, geom, params, state, 3, pre, return_dt_info=True)
    ref_params = replace(params, backend="jax")
    ref, (expected_phi, _), _, ref_info = gksolve(
        g, geom, ref_params, state, 3, pre, return_dt_info=True
    )
    _assert_close(out, ref, 2e-12)
    _assert_close(phi, expected_phi, 2e-12)
    np.testing.assert_allclose(info["dt_used"], ref_info["dt_used"], rtol=2e-12)


@pytest.mark.parametrize("damping", ["curvature", "upwind"])
@pytest.mark.parametrize("em,conserve", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("fused", [False, True])
def test_cuda_volume_collisions_and_mask(damping, em, conserve, fused):
    """The collision contribution shares the linear mask, including at a partial tile."""

    g, geom, params, _ = noisy_case(
        "kinetic/nonlinear/benchmark.yaml",
        {"nvpar": 12, "nmu": 4, "ns": 13, "nkx": 7, "nky": 5},
        {
            "parallel_closure": "sbp_4_2_linked",
            "sbp_damping": damping,
            "fused_linear": fused,
            "collisions": True,
            "nlapar": em,
            "nlbpar": em,
            "beta": 0.01 if em else 0.0,
            "coll_mom_conservation": conserve,
            "coll_ene_conservation": conserve,
            "coll_freq": 1e-3,
        },
        backend="cuda",
        mixed_precision=False,
    )
    pre = stage_coefficients(geom, params)
    ops = create_ops(pre, replace(params, backend="auto"))
    plan = ops.plan(g, params)
    assert plan.rk is RKStrategy.VOLUME
    expected = CollisionStrategy.FUSED if fused else CollisionStrategy.JAX
    assert plan.collisions is expected
    ref = create_ops(pre, replace(params, backend="jax"))
    rhs = ops.linear_stage(g, geom, params)[0]
    _assert_close(rhs, ref.linear_stage(g, geom, params)[0], 5e-14)
    np.testing.assert_array_equal(rhs[..., pre.grid.ixzero, pre.grid.iyzero], 0)


@pytest.mark.parametrize(
    "nv,nmu,ns,paired",
    [
        (9, 5, 9, False),
        (32, 12, 19, True),
        (14, 3, 10, True),
        (48, 16, 9, False),
    ],
    ids=["v9-mu5-s9-full", "v32-mu12-s19-paired", "v14-mu3-s10-paired", "v48-mu16-s9-full"],
)
def test_cuda_landau(nv, nmu, ns, paired):
    """Test both column counts, central nodes, and partial warps on complex inputs."""
    from gyaradax.operators.sbp_landau import apply_landau

    register_ffi()
    rng = np.random.default_rng(42)
    width = 2 * ((nv + 1) // 2) * nmu
    cells = (ns + 1) // 2 if paired else ns
    blocks = jnp.asarray(rng.normal(size=(cells, 2, width, width)))
    shape = (2, nv, nmu, ns)
    x = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    actual = jax.jit(_sbp._landau)(x, blocks)
    expected = jax.jit(apply_landau)(x, blocks)
    _assert_close(actual, expected, 2e-14)


@pytest.mark.parametrize("collisions", [False, True], ids=("collisionless", "collisions"))
@pytest.mark.parametrize("model", ["adiabatic", "kinetic", "compressive"])
@pytest.mark.parametrize("damping", ["curvature", "upwind", "projected"])
def test_cuda_constrained_origin(model, collisions, damping):
    """Compare the origin slope and a two-step fused scan with the JAX evolution."""
    weight = 0.2 if damping == "projected" else None
    ns = 19 if model == "kinetic" else 9
    geom, params, _, _ = _case(
        model,
        ns=ns,
        nvpar=8,
        compute=stage_coefficients,
        damping="curvature" if weight is not None else damping,
    )
    params = replace(
        params,
        backend="cuda",
        sbp_origin="constrained",
        non_linear=False,
        drive_scale=1.0,
        collisions=collisions,
        coll_freq_override=True,
        coll_freq=0.002,
    )
    _, geom, state = gk_init(geom, params)
    pre = linear_precompute(geom, params, curvature_weight=weight)
    origin = pre.sbp.origin
    ix, iy = origin.ix, origin.iy
    noise = np.random.default_rng(42).standard_normal(origin.fm.shape)
    g = _state(pre).at[..., ix, iy].set(origin.fm * noise)
    cuda = create_ops(pre, replace(params, backend="cuda"))
    ref = create_ops(pre, replace(params, backend="jax"))
    expected = ref.linear_stage(g, geom, params)[0]
    assert np.any(expected[..., ix, iy])
    actual = cuda.linear_stage(g, geom, params)[0]
    _assert_close(actual[..., ix, iy], expected[..., ix, iy], 5e-14)
    out, (phi, _), _ = gksolve(g, geom, params, state, 2, pre)
    reference, (potential, _), _ = gksolve(g, geom, replace(params, backend="jax"), state, 2, pre)
    _assert_close(out[..., ix, iy], reference[..., ix, iy], 2e-12)
    _assert_close(out, reference, 2e-12)
    _assert_close(phi, potential, 2e-12)


def test_auto_selects_cuda_for_upwind():
    _, params, pre, _ = _case("adiabatic", damping="upwind", compute=stage_coefficients)
    assert isinstance(create_ops(pre, replace(params, backend="auto")), CUDAOps)
