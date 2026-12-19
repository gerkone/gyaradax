"""CUDA backend parity against the JAX backend for electromagnetic (A_par / B_par) runs.

Cases are built from the repo YAML configs on a reduced grid with analytic geometry,
so no GKW reference data is needed.
"""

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
NKY23_GRID = dict(SMALL_GRID, nky=23, ns=19)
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


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_bracket_odd_planes_and_padded_rows(mixed, fused):
    """The last unmatched plane must survive the paired real forward transform."""
    df, geometry, params, _, pre = _setup(
        "adiabatic_collisions", mixed_precision=mixed, grid="nky23"
    )
    phi, _, _ = _fields(df, geometry, params, pre)
    df = df[:3, :1]
    bessel = pre.species.bessel[..., :1, :, :, :]
    assert df.ndim == 5 and np.prod(df.shape[:-2]) == 57

    def apply(backend):
        ops = create_ops(
            pre,
            GKParams(
                backend=backend, mixed_precision=mixed and backend == "cuda", fused_bracket=fused
            ),
        )
        return jax.jit(lambda d, p: ops.nonlinear_term_iii(d, p, geometry, bessel=bessel))(df, phi)

    assert rel_l2(apply("cuda"), apply("jax")) < (1e-5 if mixed else 1e-12)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize(
    "vp, mu",
    [
        (1, 1),
        pytest.param(2, 1, marks=pytest.mark.multi_device),
        pytest.param(1, 2, marks=pytest.mark.multi_device),
    ],
)
def test_bracket_odd_em_planes(mixed, vp, mu):
    """Each local A_parallel batch ends with an unmatched velocity-dependent plane."""
    df, geometry, params, _, pre = _setup("adiabatic_apar", grid="nky23")
    phi, apar, _ = _fields(df, geometry, params, pre)
    assert apar is not None and pre.fields.apar_chi_vfac is not None
    nv = 3 * vp
    df = df[:nv, :mu]
    bessel = pre.species.bessel[:, :mu]
    fields = replace(
        pre.fields,
        apar_chi_vfac=pre.fields.apar_chi_vfac[:nv],
        apar_chi_factor=pre.fields.apar_chi_factor[:nv, :mu],
    )
    pre = replace(pre, fields=fields)
    cuda = create_ops(
        pre, GKParams(backend="cuda", mixed_precision=mixed, n_gpus_vp=vp, n_gpus_mu=mu)
    )
    reference = create_ops(pre, GKParams(backend="jax", mixed_precision=False))

    def apply(ops, d):
        return ops.nonlinear_term_iii(d, phi, geometry, bessel=bessel, apar=apar)

    actual = jax.jit(apply)(cuda, df)
    expected = jax.jit(apply)(reference, df)
    assert len(actual.addressable_shards) == vp * mu
    assert all(shard.data.shape[:3] == (3, 1, 19) for shard in actual.addressable_shards)
    assert rel_l2(actual, expected) < (1e-5 if mixed else 1e-12)


@pytest.mark.parametrize("mixed,fused", [(False, False), (True, True), (True, False)])
def test_bracket_partial_velocity_tile(mixed, fused):
    """Check a full tile and one remaining velocity across species and magnetic moments."""
    df, geometry, params, _, pre = _setup("kinetic_apar_bpar", grid="nky23")
    phi, apar, bpar = _fields(df, geometry, params, pre)
    df = df[:, :9]
    fields = replace(
        pre.fields,
        apar_chi_vfac=pre.fields.apar_chi_vfac[:, :9],
        apar_chi_factor=pre.fields.apar_chi_factor[:, :9],
    )
    pre = replace(pre, fields=fields)
    chi = em_chi_correction(df.ndim, pre, apar, bpar)
    cuda = create_ops(pre, GKParams(backend="cuda", mixed_precision=mixed, fused_bracket=fused))
    reference = create_ops(pre, GKParams(backend="jax", mixed_precision=False))

    def apply(ops, d):
        return ops.nonlinear_term_iii(d, phi, geometry, apar=apar, bpar=bpar)

    expected = jax.jit(apply)(reference, df)
    actual = jax.jit(apply)(cuda, df)
    explicit = jax.jit(lambda d, c: cuda.nonlinear_term_iii(d, phi, geometry, chi_correction=c))(
        df, chi
    )
    for result in (actual, explicit):
        assert rel_l2(result, expected) < (1e-5 if mixed else 1e-12)
        assert rel_l2(result[:, -1], expected[:, -1]) < (1e-5 if mixed else 1e-12)


@pytest.mark.parametrize("name", ["kinetic_es", "kinetic_apar"])
@pytest.mark.parametrize("fused", [False, True], ids=("unfused", "fused"))
def test_cufftdx_96_point_rows(name, fused):
    """Exercise the electrostatic specialization and the general kernel at the same FFT length."""
    from gyaradax.backends.cuda import library

    if 96 not in library.cufftdx_build(False)[1]:
        pytest.skip("96-point rows not built")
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


@pytest.mark.parametrize("mixed", [False, True], ids=("fp64", "mixed"))
@pytest.mark.parametrize("dynamic", [False, True], ids=("fixed", "dynamic"))
@pytest.mark.parametrize(
    "config,nkx,nky,apar_on,bpar_on",
    [
        ("adiabatic/nonlinear/itg_high_shear.yaml", 85, 32, False, False),
        ("kinetic/nonlinear/benchmark.yaml", 191, 24, True, True),
        ("kinetic/nonlinear/benchmark.yaml", 123, 22, False, True),
        ("kinetic/nonlinear/benchmark.yaml", 191, 48, True, False),
        ("kinetic/nonlinear/benchmark.yaml", 257, 65, True, True),
    ],
    ids=["adiabatic-es", "tem-em", "bpar", "apar", "wide-em"],
)
def test_cufftdx_matches_jax(monkeypatch, dynamic, mixed, config, nkx, nky, apar_on, bpar_on):
    """Compare both public FFT precisions with full FP64 JAX."""
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", "auto")
    opts = {"nlapar": apar_on, "nlbpar": bpar_on, "beta": 0.01 if apar_on or bpar_on else 0.0}
    df, geometry, params, _ = noisy_case(
        config, {"nvpar": 8, "nmu": 2, "nkx": nkx, "nky": nky}, opts, seed=3, mixed_precision=mixed
    )
    assert df.shape[-2:] == (nkx, nky)
    pre = linear_precompute(geometry, params)
    phi, apar, bpar = _fields(df, geometry, params, pre)

    def bracket(backend):
        ops = create_ops(
            pre,
            GKParams(
                backend=backend, mixed_precision=mixed and backend == "cuda", fused_bracket=True
            ),
        )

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
            precision = "mixed" if mixed else "fp64"
            call = next(line for line in hlo.splitlines() if f"@bracket_{precision}_ffi" in line)
            assert "xcomplex<f64>" in call.split(" -> ")[-1]
        return apply(*args)

    actual = bracket("cuda")
    assert actual.dtype == jnp.complex128
    expected = bracket("jax")
    assert rel_l2(actual, expected) < (1e-5 if mixed else 1e-12)
    if not dynamic:
        assert np.all(np.asarray(actual[..., pre.grid.ixzero, pre.grid.iyzero]) == 0)
        if apar_on:
            ops = create_ops(pre, GKParams(backend="cuda", mixed_precision=mixed))
            zero = ops.nonlinear_term_iii(df, phi, geometry, apar=jnp.zeros_like(apar), bpar=bpar)
            single = ops.nonlinear_term_iii(df, phi, geometry, bpar=bpar)
            np.testing.assert_array_equal(zero, single)
            if bpar_on:
                chi = em_chi_correction(df.ndim, pre, apar, bpar)
                explicit = ops.nonlinear_term_iii(df, phi, geometry, chi_correction=chi)
                assert rel_l2(explicit, expected) < (1e-5 if mixed else 1e-12)


@pytest.mark.parametrize(
    "config,grid,arith,physics,closure",
    [
        ("adiabatic/nonlinear/itg_high_shear.yaml", {}, "fp64", {}, "native"),
        (
            "kinetic/nonlinear/benchmark.yaml",
            {},
            "fp64",
            dict(collisions=True, coll_mom_conservation=True, **_ZERO_FLUX_COLLISIONS),
            "native",
        ),
        (
            "kinetic/nonlinear/benchmark.yaml",
            {},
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
        (
            "kinetic/nonlinear/benchmark.yaml",
            {"nkx": 257, "nky": 65},
            "fp64",
            dict(nlapar=True, nlbpar=True, beta=0.01, collisions=True, **_ZERO_FLUX_COLLISIONS),
            "native",
        ),
        ("kinetic/nonlinear/benchmark.yaml", {}, "ds", {}, "native"),
        ("adiabatic/nonlinear/itg_high_shear.yaml", {}, "fp64", {}, "sbp_4_2"),
        ("kinetic/nonlinear/benchmark.yaml", {}, "fp64", {}, "sbp_4_2"),
        ("kinetic/nonlinear/benchmark.yaml", {}, "fp64", {}, "sbp_4_2_linked"),
    ],
    ids=[
        "adiabatic-native",
        "kinetic-conserving",
        "kinetic-em",
        "kinetic-wide-em",
        "kinetic-ds",
        "adiabatic-sbp42",
        "kinetic-sbp42",
        "kinetic-linked",
    ],
)
@pytest.mark.parametrize("mixed", [False, True], ids=("fp64", "mixed"))
def test_bracket_rk_stage_matches_jax_update(
    monkeypatch, config, grid, arith, physics, closure, mixed, record_property
):
    """Compare in-place fused stages with explicit RK updates."""
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", "auto")
    opts = {
        "parallel_closure": closure,
        "fused_linear": closure == "native",
        "fused_bracket": physics.get("nlapar", False) or closure == "sbp_4_2_linked",
        "linear_arith": arith,
        "non_linear": True,
        **physics,
    }
    if closure == "sbp_4_2_linked":
        opts.update(sbp_damping="upwind", nlapar=True, beta=0.01)
    df, geometry, params, state = noisy_case(
        config, {"nvpar": 8, "nmu": 2, **grid}, opts, seed=3, backend="cuda", mixed_precision=mixed
    )
    pre = stage_coefficients(geometry, params)
    ops = create_ops(pre, params)
    plan = ops.plan(df, params)
    record_property("requested_plan", {"bracket": "cufftdx", **opts})
    record_property("resolved_plan", str(plan))
    assert plan.bracket.strategy is BracketStrategy.CUFFTDX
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
    precision = "mixed" if mixed else "fp64"
    assert fused.as_text().count(f"@bracket_{precision}_ffi") == 4
    stages = [line for line in fused.as_text().splitlines() if f"@{target}" in line]
    assert len(stages) == 4
    shape = "x".join(map(str, df.shape))
    assert all(f"tensor<{shape}xcomplex<f32>>" not in line for line in stages)
    assert all("output_operand_aliases" in line for line in stages)
    actual = fused.compile()(df, ops)
    linked = closure == "sbp_4_2_linked"
    monkeypatch.setattr(ops, "plan", lambda *args: replace(plan, rk=RKStrategy.EXPLICIT))
    reference = jax.jit(lambda d: step(d, ops))(df)
    assert rel_l2(actual, reference) < (1e-10 if linked and mixed else 1e-13)


@pytest.mark.parametrize("mrad", ["auto", "294"])
def test_fused_bracket_matches_unfused(monkeypatch, mrad):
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


@pytest.mark.parametrize("mixed_precision", [False, True], ids=("fp64", "mixed"))
def test_term_iii_diagnostic_fusion(mixed_precision):
    df, geometry, params, _, pre = _setup(
        "adiabatic_collisions", mixed_precision=mixed_precision, backend="cuda", fused_bracket=True
    )
    phi, _, _ = _fields(df, geometry, params, pre)
    ops = create_ops(pre, params)
    diagnostic = jax.jit(lambda d, p: ops.nonlinear_term_iii(d, p, geometry))
    hlo = diagnostic.lower(df, phi).as_text()
    precision = "mixed" if mixed_precision else "fp64"
    assert f"@bracket_{precision}_ffi" in hlo
    assert f"fused = {int(mixed_precision)} : i32" in hlo
    reference = create_ops(pre, replace(params, backend="jax", mixed_precision=False))
    ref = reference.nonlinear_term_iii(df, phi, geometry)
    assert rel_l2(diagnostic(df, phi), ref) < (1e-5 if mixed_precision else 1e-12)


@pytest.mark.parametrize("mixed_precision", [False, True], ids=("fp64", "mixed"))
def test_bracket_dynamic_scale(mixed_precision):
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
