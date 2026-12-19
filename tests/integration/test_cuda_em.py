"""CUDA backend parity against the JAX backend for electromagnetic (A_par / B_par) runs.

Cases are built from the repo YAML configs on a reduced grid with analytic geometry,
so no GKW reference data is needed.
"""

import logging
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.backends import create_ops
from gyaradax.backends.ops import em_chi_correction
from gyaradax.backends.planning import BracketStrategy, LinearStrategy, RKStrategy
from gyaradax.core.params import GKParams
from gyaradax.operators.fields import _compute_fields, g_to_f
from gyaradax.operators.precompute import linear_precompute, stage_coefficients
from gyaradax.solver.rk4 import gksolve, gkstep_single
from tests.support.cases import noisy_case, rel_l2

pytestmark = pytest.mark.cuda

SMALL_GRID = {"nvpar": 16, "nmu": 4, "ns": 16, "nkx": 21, "nky": 5}
# 9 x 5 modes -> 16 x 16 dealiased planes (power-of-two FFT path)
POW2_GRID = {"nvpar": 16, "nmu": 4, "ns": 16, "nkx": 9, "nky": 5}
TILED_GRID = {"nvpar": 8, "nmu": 2, "ns": 32, "nkx": 11, "nky": 40}
# nky = 23 -> 70-point dealiased ky planes, a length cuFFTDx runs only with a workspace
NKY23_GRID = dict(SMALL_GRID, nky=23)
GRIDS = {
    "small": SMALL_GRID,
    "pow2": POW2_GRID,
    "tiled": TILED_GRID,
    "odd": dict(TILED_GRID, ns=19, nky=35),
    "tall": dict(TILED_GRID, ns=513, nky=3),
    "nky23": NKY23_GRID,
    "nky32": dict(SMALL_GRID, nky=32),
}

# freq_override collisions with zero-flux velocity boundaries
_ZERO_FLUX_COLLISIONS = {"coll_freq": 0.05, "coll_freq_override": True, "coll_mass_conserve": True}

CASES = {
    "kinetic_es": ("em/nl_em_waltz_b01.yaml", {"nlapar": False, "beta": 0.0}),
    "kinetic_apar": ("em/nl_em_waltz_b01.yaml", {}),
    "kinetic_apar_bpar": ("em/nl_em_waltz_b01.yaml", {"nlbpar": True}),
    "kinetic_bpar": ("em/nl_em_waltz_b01.yaml", {"nlapar": False, "nlbpar": True}),
    "kinetic_apar_dpc": ("em/nl_em_waltz_b01.yaml", {"disp_par_conserve": 1}),
    "kinetic_apar_dpc3": ("em/nl_em_waltz_b01.yaml", {"disp_par_conserve": 3}),
    "adiabatic_apar": (
        "adiabatic/nonlinear/itg_high_shear.yaml",
        {"non_linear": True, "nlapar": True, "beta": 0.002},
    ),
    "adiabatic_collisions": (
        "adiabatic/nonlinear/itg_high_shear.yaml",
        dict(collisions=True, **_ZERO_FLUX_COLLISIONS),
    ),
    "adiabatic_collisions_cons": (
        "adiabatic/nonlinear/itg_high_shear.yaml",
        dict(
            collisions=True,
            **_ZERO_FLUX_COLLISIONS,
            coll_mom_conservation=True,
            coll_ene_conservation=True,
        ),
    ),
}


def _setup(name, mixed_precision=False, grid="small", **extra):
    cfg_name, overrides = CASES[name]
    df, geometry, params, state = noisy_case(
        cfg_name, GRIDS[grid], {**overrides, **extra}, seed=3, mixed_precision=mixed_precision
    )
    return df, geometry, params, state, linear_precompute(geometry, params)


def _fields(df, geometry, params, pre):
    return jax.jit(lambda d: _compute_fields(d, geometry, params, pre))(df)


def _per_backend(pre, mixed_precision, call, *arrays):
    """``call(ops, *arrays)`` jitted over ``arrays`` with the JAX and with the CUDA backend."""
    return {
        backend: jax.jit(
            partial(
                call, create_ops(pre, GKParams(backend=backend, mixed_precision=mixed_precision))
            )
        )(*arrays)
        for backend in ("jax", "cuda")
    }


@pytest.mark.parametrize(
    "name, grid",
    [(name, "small") for name in CASES]
    + [
        ("kinetic_apar", "odd"),
        ("kinetic_apar_bpar", "odd"),
        ("kinetic_apar", "tall"),
        ("kinetic_apar_dpc", "tall"),
    ]
    + [
        (name, "tiled")
        for name in ("kinetic_es", "kinetic_apar_bpar", "kinetic_apar_dpc", "adiabatic_apar")
    ],
)
def test_linear_rhs_from_g_matches_jax(name, grid):
    df, geometry, params, _, pre = _setup(name, grid=grid)
    phi, apar, bpar = _fields(df, geometry, params, pre)
    out = _per_backend(
        pre,
        False,
        lambda ops, d, p, a, b: ops.linear_rhs_from_g(d, p, geometry, params, apar=a, bpar=b),
        df,
        phi,
        apar,
        bpar,
    )
    assert rel_l2(out["cuda"], out["jax"]) < 1e-12


@pytest.mark.parametrize(
    "name, off",
    [
        ("kinetic_apar_dpc", {"disp_par_conserve": 0}),
        ("kinetic_apar_dpc3", {"disp_par_conserve": 0}),
        ("adiabatic_collisions", {"collisions": False}),
        ("adiabatic_collisions_cons", {"collisions": False}),
    ],
    ids=["apar-dpc1", "apar-dpc3", "collisions", "conserving-collisions"],
)
def test_linear_rhs_optional_term_matches_jax(name, off):
    df, geometry, params, _, pre = _setup(name)
    params_off = replace(params, **off)
    pre_off = linear_precompute(geometry, params_off)
    phi, apar, bpar = _fields(df, geometry, params, pre)
    rhs = [
        _per_backend(
            prc,
            False,
            lambda ops, d, p, a, b, prm=prm: ops.linear_rhs_from_g(
                d, p, geometry, prm, apar=a, bpar=b
            ),
            df,
            phi,
            apar,
            bpar,
        )
        for prm, prc in ((params, pre), (params_off, pre_off))
    ]
    term = {b: rhs[0][b] - rhs[1][b] for b in rhs[0]}
    assert float(jnp.linalg.norm(term["jax"])) > 0.0
    assert rel_l2(term["cuda"], term["jax"]) < 1e-9


@pytest.mark.parametrize("name", ["kinetic_apar", "kinetic_apar_bpar", "adiabatic_apar"])
def test_linear_rhs_physical_f_with_apar_matches_jax(name):
    df, geometry, params, _, pre = _setup(name)
    phi, apar, bpar = _fields(df, geometry, params, pre)
    f = g_to_f(df, apar, params, pre)
    out = _per_backend(
        pre,
        False,
        lambda ops, d, p, a, b: ops.linear_rhs(d, p, geometry, params, apar=a, bpar=b),
        f,
        phi,
        apar,
        bpar,
    )
    assert rel_l2(out["cuda"], out["jax"]) < 1e-12


@pytest.mark.parametrize(
    "mixed_precision, tol", [(False, 1e-12), (True, 1e-5)], ids=["fp64", "mixed"]
)
@pytest.mark.parametrize(
    "name, grid",
    [
        (name, "small")
        for name in (
            "kinetic_es",
            "kinetic_apar",
            "kinetic_apar_bpar",
            "kinetic_bpar",
            "adiabatic_apar",
        )
    ]
    + [("kinetic_es", "pow2"), ("kinetic_apar", "pow2")],
)
def test_nonlinear_term_matches_jax(name, grid, mixed_precision, tol):
    df, geometry, params, _, pre = _setup(name, mixed_precision=mixed_precision, grid=grid)
    phi, apar, bpar = _fields(df, geometry, params, pre)
    out = _per_backend(
        pre,
        mixed_precision,
        lambda ops, d, p, a, b: ops.nonlinear_term_iii(d, p, geometry, apar=a, bpar=b),
        df,
        phi,
        apar,
        bpar,
    )
    assert float(jnp.linalg.norm(out["jax"])) > 0.0
    assert rel_l2(out["cuda"], out["jax"]) < tol


@pytest.mark.parametrize(
    "mixed_precision, tol", [(False, 1e-12), (True, 1e-5)], ids=["fp64", "mixed"]
)
def test_nonlinear_term_explicit_chi_correction_matches_jax(mixed_precision, tol):
    df, geometry, params, _, pre = _setup("kinetic_apar_bpar", mixed_precision=mixed_precision)
    phi, apar, bpar = _fields(df, geometry, params, pre)
    chi = (
        pre.fields.apar_chi_factor * apar[None, None, None]
        + pre.fields.bpar_chi_factor * bpar[None, None, None]
    )
    out = _per_backend(
        pre,
        mixed_precision,
        lambda ops, d, p, c: ops.nonlinear_term_iii(d, p, geometry, chi_correction=c),
        df,
        phi,
        chi,
    )
    assert rel_l2(out["cuda"], out["jax"]) < tol


def test_nonlinear_term_keeps_zero_mode_when_not_excluded():
    df, geometry, params, _, pre = _setup("kinetic_apar")
    phi, apar, _ = _fields(df, geometry, params, pre)
    out = _per_backend(
        pre,
        False,
        lambda ops, d, p, a: ops.nonlinear_term_iii(
            d, p, geometry, apar=a, exclude_zero_mode=False
        ),
        df,
        phi,
        apar,
    )
    zero_mode = out["jax"][..., pre.grid.ixzero, pre.grid.iyzero]
    assert float(jnp.max(jnp.abs(zero_mode))) > 0.0
    assert rel_l2(out["cuda"], out["jax"]) < 1e-12


@pytest.mark.parametrize("name", ["kinetic_apar", "kinetic_apar_bpar", "adiabatic_apar"])
def test_gksolve_em_trajectory_matches_jax(name):
    df, geometry, params, state, pre = _setup(name)
    params = replace(params, adaptive_dt=True)
    final = {}
    for backend in ("jax", "cuda"):
        p = replace(params, backend=backend)
        df_out, (phi, _), _, dt_info = gksolve(
            df, geometry, p, state, n_steps=10, pre=pre, return_dt_info=True
        )
        final[backend] = (df_out, phi, dt_info["dt_used"])
    assert np.allclose(final["cuda"][2], final["jax"][2], rtol=1e-12, atol=0.0)
    assert rel_l2(final["cuda"][0], final["jax"][0]) < 1e-10
    assert rel_l2(final["cuda"][1], final["jax"][1]) < 1e-10


@pytest.fixture
def bracket_v6():
    from gyaradax.backends.cuda import library

    library.register_ffi()
    if not library.has_bracket_v6:
        pytest.skip("v6 bracket not built")


def _bracket(monkeypatch, mode, df, phi, apar, geometry, pre, mixed_precision):
    monkeypatch.setenv("GYARADAX_BRACKET", mode)
    ops = create_ops(pre, GKParams(backend="cuda", mixed_precision=mixed_precision))
    return jax.jit(lambda d, p, a: ops.nonlinear_term_iii(d, p, geometry, apar=a))(df, phi, apar)


@pytest.mark.usefixtures("bracket_v6")
@pytest.mark.parametrize(
    "mixed_precision, tol", [(False, 1e-13), (True, 1e-5)], ids=["fp64", "mixed"]
)
@pytest.mark.parametrize("name", ["kinetic_es", "kinetic_apar_bpar"])
def test_bracket_v6_matches_v5(monkeypatch, name, mixed_precision, tol):
    df, geometry, params, _, pre = _setup(name, mixed_precision=mixed_precision)
    phi, apar, _ = _fields(df, geometry, params, pre)
    v5 = _bracket(monkeypatch, "v5", df, phi, apar, geometry, pre, mixed_precision)
    v6 = _bracket(monkeypatch, "auto", df, phi, apar, geometry, pre, mixed_precision)
    assert rel_l2(v6, v5) < tol
    if mixed_precision:
        # distinct FFT pipelines, so the env switch must really select v5
        assert not np.array_equal(np.asarray(v6), np.asarray(v5))


@pytest.mark.usefixtures("bracket_v6")
@pytest.mark.parametrize(
    "mixed_precision, tol", [(False, 1e-13), (True, 1e-5)], ids=["fp64", "mixed"]
)
def test_bracket_v6_pads_unbuilt_row_size(monkeypatch, mixed_precision, tol):
    from gyaradax.backends.cuda import library

    df, geometry, params, _, pre = _setup(
        "kinetic_apar", mixed_precision=mixed_precision, grid="nky23"
    )
    assert pre.spectral.mphi == 70 and 70 not in library.v6_build(not mixed_precision)[1]
    phi, apar, _ = _fields(df, geometry, params, pre)
    v5 = _bracket(monkeypatch, "v5", df, phi, apar, geometry, pre, mixed_precision)
    auto = _bracket(monkeypatch, "auto", df, phi, apar, geometry, pre, mixed_precision)
    assert rel_l2(auto, v5) < tol
    assert not np.array_equal(np.asarray(auto), np.asarray(v5))


@pytest.mark.usefixtures("bracket_v6")
def test_bracket_v6_warns_when_running_v5(monkeypatch, caplog):
    from gyaradax.backends import ops
    from gyaradax.backends.cuda import bracket, fft, library

    df, geometry, params, _, pre = _setup("kinetic_apar", mixed_precision=True)
    phi, apar, _ = _fields(df, geometry, params, pre)
    v5 = _bracket(monkeypatch, "v5", df, phi, apar, geometry, pre, True)
    # a build without row kernels for this GPU's sizes
    monkeypatch.setattr(library, "v6_build", lambda fp64, sm=None: ((sm,), ()))
    monkeypatch.setattr(ops, "_warned", set())
    bracket.v6_row_size.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger=fft.__name__):
            auto = _bracket(monkeypatch, "auto", df, phi, apar, geometry, pre, True)
    finally:
        bracket.v6_row_size.cache_clear()
    assert np.array_equal(np.asarray(auto), np.asarray(v5))
    assert "runs v5 instead of v6" in caplog.text and "BRACKET_V6_NKY_MAX" in caplog.text


@pytest.mark.usefixtures("bracket_v6")
@pytest.mark.parametrize("name", ["kinetic_es", "kinetic_apar"])
@pytest.mark.parametrize("fused", [False, True], ids=("unfused", "fused"))
def test_v6_96_point_rows(monkeypatch, name, fused):
    """Exercise the electrostatic specialization and the general kernel at the same FFT length."""
    from gyaradax.backends.cuda import library

    if 96 not in library.v6_build(False)[1]:
        pytest.skip("96-point rows not built")
    monkeypatch.setenv("GYARADAX_BRACKET", "auto")
    df, geometry, params, _, pre = _setup(name, mixed_precision=True, grid="nky32")
    assert pre.spectral.mphi == 96
    phi, apar, _ = _fields(df, geometry, params, pre)
    if name == "kinetic_es":
        apar = None

    def bracket(backend):
        ops = create_ops(
            pre, GKParams(backend=backend, mixed_precision=backend == "cuda", fused_bracket=fused)
        )
        return jax.jit(lambda d, p, a: ops.nonlinear_term_iii(d, p, geometry, apar=a))(
            df, phi, apar
        )

    assert rel_l2(bracket("cuda"), bracket("jax")) < 1e-5


@pytest.mark.parametrize("dynamic", [False, True], ids=("fixed", "dynamic"))
@pytest.mark.parametrize(
    "config,nkx,mrad,apar_on,bpar_on",
    [
        ("adiabatic/nonlinear/itg_high_shear.yaml", 85, 128, False, False),
        ("adiabatic/nonlinear/itg_high_shear.yaml", 85, 128, True, False),
        ("kinetic/nonlinear/benchmark.yaml", 191, 288, False, False),
        ("kinetic/nonlinear/benchmark.yaml", 191, 288, True, False),
        ("kinetic/nonlinear/benchmark.yaml", 191, 288, False, True),
        ("kinetic/nonlinear/benchmark.yaml", 191, 288, True, True),
    ],
    ids=[
        "adiabatic-es",
        "adiabatic-apar",
        "kinetic-es",
        "kinetic-apar",
        "kinetic-bpar",
        "kinetic-apar-bpar",
    ],
)
def test_bracket_plane_matches_jax(monkeypatch, dynamic, config, nkx, mrad, apar_on, bpar_on):
    """Keep the perpendicular production grid and reduce the velocity batch."""
    from gyaradax.backends.cuda import library

    library.register_ffi()
    if not library.plane_mrad(nkx):
        pytest.skip(f"{mrad} x 96 plane bracket unavailable on this GPU")
    assert library.plane_mrad(nkx) == mrad
    monkeypatch.setenv("GYARADAX_BRACKET", "plane")
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", "auto")
    opts = {"nlapar": apar_on, "nlbpar": bpar_on, "beta": 0.01 if apar_on or bpar_on else 0.0}
    df, geometry, params, _ = noisy_case(
        config, {"nvpar": 8, "nmu": 2}, opts, seed=3, mixed_precision=True
    )
    assert df.shape[-2:] == (nkx, 32)
    pre = linear_precompute(geometry, params)
    phi, apar, bpar = _fields(df, geometry, params, pre)

    def bracket(backend):
        ops = create_ops(pre, GKParams(backend=backend, mixed_precision=backend == "cuda"))

        @jax.jit
        def apply(d, p, a, b, scale):
            return ops.nonlinear_term_iii(
                d,
                p,
                geometry,
                apar=a,
                bpar=b,
                fft_prefactor=scale if dynamic else 1.0,
                exclude_zero_mode=not dynamic,
            )

        args = (df, phi, apar, bpar, 0.25 + 0.5j)
        if backend == "cuda":
            hlo = apply.lower(*args).as_text()
            call = next(line for line in hlo.splitlines() if "@bracket_plane_fp32_ffi" in line)
            results = call.split(" -> ")[-1]
            assert "xcomplex<f32>" in results.split(",")[0]
            # One gradient plane per (species, mu, s) and potential, shared by all velocities.
            nsp = df.shape[0] if df.ndim == 6 else 1
            planes = nsp * df.shape[-4] * df.shape[-3] * (1 + apar_on)
            assert f"tensor<{planes}x{mrad}x96xcomplex<f32>>" in results
        return apply(*args)

    actual = bracket("cuda")
    assert actual.dtype == jnp.complex128
    expected = bracket("jax")
    assert rel_l2(actual, expected) < 1e-5
    if not dynamic:
        assert np.all(np.asarray(actual[..., pre.grid.ixzero, pre.grid.iyzero]) == 0)
        if apar_on:
            ops = create_ops(pre, GKParams(backend="cuda", mixed_precision=True))
            zero = ops.nonlinear_term_iii(df, phi, geometry, apar=jnp.zeros_like(apar), bpar=bpar)
            single = ops.nonlinear_term_iii(df, phi, geometry, bpar=bpar)
            np.testing.assert_array_equal(zero, single)
            if bpar_on:
                # With a distinct potential per velocity, grid.x has just one block.
                chi = em_chi_correction(df.ndim, pre, apar, bpar)
                explicit = ops.nonlinear_term_iii(df, phi, geometry, chi_correction=chi)
                assert rel_l2(explicit, expected) < 1e-5


@pytest.mark.parametrize(
    "config,nkx,arith,physics,closure",
    [
        ("adiabatic/nonlinear/itg_high_shear.yaml", 85, "fp64", {}, "native"),
        (
            "kinetic/nonlinear/benchmark.yaml",
            191,
            "fp64",
            dict(collisions=True, coll_mom_conservation=True, **_ZERO_FLUX_COLLISIONS),
            "native",
        ),
        (
            "kinetic/nonlinear/benchmark.yaml",
            191,
            "fp64",
            dict(
                nlapar=True,
                nlbpar=True,
                beta=0.01,
                disp_par_conserve=2,
                collisions=True,
                **_ZERO_FLUX_COLLISIONS,
            ),
            "native",
        ),
        ("kinetic/nonlinear/benchmark.yaml", 191, "ds", {}, "native"),
        ("adiabatic/nonlinear/itg_high_shear.yaml", 85, "fp64", {}, "sbp_4_2"),
        ("kinetic/nonlinear/benchmark.yaml", 191, "fp64", {}, "sbp_4_2"),
        ("kinetic/nonlinear/benchmark.yaml", 191, "fp64", {}, "sbp_4_2_linked"),
    ],
    ids=[
        "adiabatic-native",
        "kinetic-conserving",
        "kinetic-em",
        "kinetic-ds",
        "adiabatic-sbp42",
        "kinetic-sbp42",
        "kinetic-linked",
    ],
)
def test_plane_rk_stage_matches_jax_update(
    monkeypatch, config, nkx, arith, physics, closure, record_property
):
    """Use the same field solve and stencil to isolate where the plane is scaled."""
    from gyaradax.backends.cuda import library

    library.register_ffi()
    if not library.plane_mrad(nkx):
        pytest.skip("Plane bracket unavailable on this GPU")
    monkeypatch.setenv("GYARADAX_BRACKET", "plane")
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", "auto")
    opts = {
        "parallel_closure": closure,
        "fused_linear": closure == "native",
        "linear_arith": arith,
        "non_linear": True,
        **physics,
    }
    if closure == "sbp_4_2_linked":
        opts.update(sbp_damping="upwind", nlapar=True, beta=0.01)
    df, geometry, params, state = noisy_case(
        config, {"nvpar": 8, "nmu": 2}, opts, seed=3, backend="cuda", mixed_precision=True
    )
    pre = stage_coefficients(geometry, params)
    ops = create_ops(pre, params)
    plan = ops.plan(df, params)
    record_property("requested_plan", {"bracket": "plane", **opts})
    record_property("resolved_plan", str(plan))
    assert plan.bracket.strategy is BracketStrategy.PLANE
    assert plan.rk is (RKStrategy.NATIVE if closure == "native" else RKStrategy.SBP)
    if physics.get("nlapar"):
        assert plan.linear is LinearStrategy.GENERAL
    elif closure == "native":
        assert plan.linear is (LinearStrategy.DS if arith == "ds" else LinearStrategy.ES)

    def step(d, backend):
        return gkstep_single(d, geometry, params, state, backend)[0]

    fused = jax.jit(step).lower(df, ops)
    if plan.linear is LinearStrategy.GENERAL:
        target = "gyaradax.stencil.linear_rhs_fused"
    elif closure == "native":
        precision = "ds" if arith == "ds" else "es"
        target = f"gyaradax.stencil.linear_rhs_{precision}_rk"
    else:
        target = "gyaradax.stencil.sbp_volume"
    stages = [line for line in fused.as_text().splitlines() if f"@{target}" in line]
    assert len(stages) == 4
    shape = "x".join(map(str, df.shape))
    assert all(f"tensor<{shape}xcomplex<f32>>" in line for line in stages)
    actual = fused.compile()(df, ops)
    monkeypatch.setattr(ops, "plan", lambda *args: replace(plan, rk=RKStrategy.EXPLICIT))
    reference = jax.jit(lambda d: step(d, ops))(df)
    assert rel_l2(actual, reference) < 1e-13


@pytest.mark.usefixtures("bracket_v6")
@pytest.mark.parametrize("mrad", ["auto", "294"])
def test_fused_bracket_matches_unfused(monkeypatch, mrad):
    monkeypatch.setenv("GYARADAX_BRACKET", "auto")
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", mrad)
    df, geometry, params, _, pre = _setup("kinetic_apar_bpar", mixed_precision=True)
    phi, apar, bpar = _fields(df, geometry, params, pre)
    out = []
    for fused in (False, True):
        ops = create_ops(pre, GKParams(backend="cuda", mixed_precision=True, fused_bracket=fused))
        leaves, tree = jax.tree_util.tree_flatten(ops)
        assert jax.tree_util.tree_unflatten(tree, leaves).fused_bracket is fused
        bracket = jax.jit(
            lambda d, p, a, b, ops=ops: ops.nonlinear_term_iii(d, p, geometry, apar=a, bpar=b)
        )
        out.append(bracket(df, phi, apar, bpar))
    assert rel_l2(out[1], out[0]) < (1e-6 if mrad == "auto" else 1e-5)


@pytest.mark.usefixtures("bracket_v6")
@pytest.mark.parametrize("mixed_precision", [False, True], ids=("fp64", "mixed"))
def test_term_iii_diagnostic_fusion(monkeypatch, mixed_precision):
    monkeypatch.setenv("GYARADAX_BRACKET", "auto")
    df, geometry, params, _, pre = _setup(
        "adiabatic_collisions", mixed_precision=mixed_precision, backend="cuda", fused_bracket=True
    )
    phi, _, _ = _fields(df, geometry, params, pre)
    ops = create_ops(pre, params)
    diagnostic = jax.jit(lambda d, p: ops.nonlinear_term_iii(d, p, geometry))
    hlo = diagnostic.lower(df, phi).as_text()
    precision = "fp32" if mixed_precision else "fp64"
    assert f"@cufft_bracket_v6_{precision}_ffi" in hlo
    assert f"fused = {int(mixed_precision)} : i32" in hlo
    reference = create_ops(pre, replace(params, backend="jax", mixed_precision=False))
    ref = reference.nonlinear_term_iii(df, phi, geometry)
    assert rel_l2(diagnostic(df, phi), ref) < (1e-5 if mixed_precision else 1e-12)


@pytest.mark.parametrize(
    "mode, mixed_precision",
    [("auto", True), ("auto", False), ("v5", True)],
    ids=["auto-mixed", "auto-fp64", "v5-mixed"],
)
def test_bracket_dynamic_scale(monkeypatch, mode, mixed_precision):
    monkeypatch.setenv("GYARADAX_BRACKET", mode)
    df, geometry, params, _, pre = _setup("kinetic_apar_bpar", mixed_precision=mixed_precision)
    phi, apar, bpar = _fields(df, geometry, params, pre)
    ops = create_ops(
        pre, GKParams(backend="cuda", mixed_precision=mixed_precision, fused_bracket=True)
    )

    @jax.jit
    def bracket(d, sign, prefactor):
        return ops.nonlinear_term_iii(
            d, phi, geometry, apar=apar, bpar=bpar, efun_sign=sign, fft_prefactor=prefactor
        )

    ref = ops.nonlinear_term_iii(df, phi, geometry, apar=apar, bpar=bpar)
    for sign, scale in ((-1.0, 0.25 + 0.5j), (1.0, 2.0 + 0j)):
        assert rel_l2(bracket(df, sign, scale), sign * scale * ref) < 1e-12


@pytest.mark.parametrize(
    "name,grid,projection,collide,conserve",
    [
        ("kinetic_apar_bpar", "odd", 2, True, False),
        ("kinetic_apar", "small", 1, False, False),
        ("kinetic_bpar", "small", 3, True, False),
        ("kinetic_apar_bpar", "small", 0, True, True),
        ("kinetic_es", "tall", 2, False, False),
        ("adiabatic_apar", "small", 2, True, False),
    ],
)
def test_native_projected_rk_matches_jax(name, grid, projection, collide, conserve):
    """Check all four stage updates, including the final accumulator without a stage."""
    from gyaradax.backends.planning import CollisionStrategy

    df, geometry, params, state, pre = _setup(
        name,
        grid=grid,
        backend="cuda",
        fused_linear=True,
        disp_par_conserve=projection,
        non_linear=False,
        collisions=collide,
        coll_mom_conservation=conserve,
        **_ZERO_FLUX_COLLISIONS,
    )
    ops = create_ops(pre, params)
    plan = ops.plan(df, params)
    assert plan.linear is LinearStrategy.GENERAL and plan.rk is RKStrategy.NATIVE
    if collide:
        assert plan.collisions is (CollisionStrategy.CUDA if conserve else CollisionStrategy.FUSED)

    def advance(d, backend):
        return gkstep_single(d, geometry, params, state, backend, dt_override=1e-5)[0]

    step = jax.jit(advance)
    actual = step(df, ops)
    reference = step(df, create_ops(pre, replace(params, backend="jax", fused_linear=False)))
    assert rel_l2(actual - df, reference - df) < 1e-11
