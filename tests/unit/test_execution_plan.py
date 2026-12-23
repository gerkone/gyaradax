"""Static CUDA selection and FFI tracing on a CPU-only host."""

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from gyaradax import backends
from gyaradax.backends._cuda import CUDAOps
from gyaradax.backends._jax import JAXOps
from gyaradax.backends.cuda import bracket, library
from gyaradax.backends.planning import (
    BracketStrategy,
    CollisionStrategy,
    FieldStrategy,
    LinearStrategy,
    RKStrategy,
)
from gyaradax.core.params import GKParams
from gyaradax.core.state import FieldCoefficients, StreamingTables
from gyaradax.operators.precompute import stage_coefficients
from tests.support.cases import noisy_case
from tests.support.matrix import pairwise_cases


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch, fft_strides):
    monkeypatch.setattr(library, "register_ffi", lambda: None)
    monkeypatch.setattr(library, "sweep_rows", lambda: 600)
    monkeypatch.setattr(library, "sbp_partials", lambda nk, stage: (5, {1: 3, 3: 8, 4: 1}[stage]))
    monkeypatch.setattr(library, "moment_chunks", lambda rows, spatial: 1)
    monkeypatch.setattr(library, "device_sm", lambda: 900)
    monkeypatch.setattr(library, "cufftdx_build", lambda fp64, sm: ((900,), (16, 80, 96, 196)))


def _plan(
    params,
    shape=(8, 2, 8, 7, 4),
    mesh=None,
    *,
    ds=None,
    projection=None,
    collisions=None,
    phi_weight=None,
    sbp=None,
    grid=None,
    spectral=None,
    backend=CUDAOps,
):
    pre = SimpleNamespace(
        grid=grid,
        spectral=spectral,
        fields=FieldCoefficients(phi_weight=phi_weight),
        native=SimpleNamespace(streaming=StreamingTables(None, None, projection)),
        sbp=sbp,
        collisions=collisions,
        ds=ds,
    )
    ops = backend(pre, mesh=mesh)
    return ops.plan(jax.ShapeDtypeStruct(shape, jnp.complex128), params)


@pytest.mark.parametrize("arith", ["fp64", "ds"])
def test_stencil_limits_are_local_and_shared(arith):
    params = GKParams(parallel_closure="native", fused_linear=True, linear_arith=arith)
    features = {"ds": True}
    strategy = LinearStrategy.DS if arith == "ds" else LinearStrategy.ES
    shape = (128, 16, 512, 64, 32)
    plan = _plan(params, shape, **features)
    assert plan.linear is LinearStrategy.GENERAL and plan.rk is RKStrategy.EXPLICIT
    assert "32-bit indexing" in plan.diagnostics[0]
    mesh = SimpleNamespace(shape={"vp": 2, "mu": 1})
    local = _plan(params, shape, mesh, **features)
    assert local.linear is strategy and local.rk is RKStrategy.NATIVE
    assert _plan(params, (8, 2, 600, 7, 4), **features).linear is strategy
    for blocked in (
        _plan(params, (8, 2, 601, 7, 4), **features),
        _plan(
            params, mesh=mesh, projection=SimpleNamespace(s_disp_par_tab=jnp.zeros(9)), **features
        ),
        _plan(replace(params, nlapar=True), mesh=mesh, **features),
        _plan(replace(params, nlbpar=True), mesh=mesh, **features),
    ):
        assert blocked.linear is LinearStrategy.GENERAL
        assert blocked.rk is RKStrategy.EXPLICIT
        assert blocked.diagnostics
    for supported in (
        _plan(params, projection=SimpleNamespace(s_disp_par_tab=jnp.zeros(9)), **features),
        _plan(replace(params, nlapar=True), **features),
        _plan(replace(params, nlbpar=True), **features),
    ):
        assert supported.linear is LinearStrategy.GENERAL
        assert supported.rk is RKStrategy.NATIVE
        assert bool(supported.diagnostics) == (arith == "ds")


def test_ds_missing_tables_and_explicit_ds(record_property):
    params = GKParams(parallel_closure="native", linear_arith="ds", fused_linear=True)
    missing = _plan(params)
    record_property("requested_plan", "cuda-native-ds-fused-missing-tables")
    record_property("resolved_plan", str(missing))
    assert missing.linear is LinearStrategy.ES and missing.rk is RKStrategy.EXPLICIT
    assert "falls back to fp64" in missing.diagnostics[0]
    assert missing.execution.linear_arith.value == "ds" and missing.precision.value == "fp64"
    explicit = _plan(replace(params, fused_linear=False), ds=True)
    assert explicit.linear is LinearStrategy.DS and explicit.rk is RKStrategy.EXPLICIT
    assert explicit.bracket.strategy is BracketStrategy.OFF
    with pytest.raises(FrozenInstanceError):
        explicit.rk = RKStrategy.NATIVE


def test_collision_and_field_selection(caplog):
    caplog.set_level("DEBUG", logger="gyaradax.backends._cuda")
    params = GKParams(adiabatic_electrons=False, fused_linear=True, collisions=True)
    features = dict(
        shape=(2, 8, 2, 8, 7, 4), collisions=SimpleNamespace(self_stencil=None), phi_weight=True
    )
    plan = _plan(params, **features)
    assert plan.fields is FieldStrategy.MOMENTS
    assert plan.collisions is CollisionStrategy.FUSED
    assert "collision RHS" not in caplog.text
    conservative = _plan(replace(params, coll_mom_conservation=True), **features)
    assert conservative.collisions is CollisionStrategy.CUDA
    assert "collision RHS" in caplog.text and "114,688 bytes" in caplog.text
    plain = _plan(replace(params, fused_linear=False), **features)
    assert plain.collisions is CollisionStrategy.JAX and plain.fields is FieldStrategy.JAX
    default_sbp = _plan(replace(params, fused_linear=False), sbp=object(), **features)
    assert default_sbp.collisions is CollisionStrategy.JAX
    sbp = _plan(params, sbp=object(), **features)
    assert sbp.fields is FieldStrategy.SBP and sbp.linear is LinearStrategy.SBP
    assert sbp.rk is RKStrategy.SBP and sbp.collisions is CollisionStrategy.FUSED
    conservative = _plan(replace(params, coll_ene_conservation=True), sbp=object(), **features)
    assert conservative.collisions is CollisionStrategy.JAX


@pytest.mark.parametrize("sp,mu", [(2, 1), (1, 2), (2, 2)])
def test_cuda_sbp_collision_halos(sp, mu):
    params = GKParams(
        backend="cuda",
        parallel_closure="sbp_4_2_linked",
        adiabatic_electrons=False,
        collisions=True,
        fused_linear=True,
        n_gpus_sp=sp,
        n_gpus_mu=mu,
    )
    mesh = SimpleNamespace(shape={"sp": sp, "vp": 1, "mu": mu})
    plan = _plan(
        params,
        (2, 8, 4, 9, 7, 4),
        mesh,
        sbp=SimpleNamespace(mu_basis=jax.ShapeDtypeStruct((4, 2, 4, 2), jnp.float64)),
        collisions=SimpleNamespace(self_stencil=None),
    )
    assert plan.rk is RKStrategy.SBP
    assert plan.collisions is (CollisionStrategy.CUDA if mu > 1 else CollisionStrategy.FUSED)


@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize(
    "nkx,nky,mrad,mphi,expected",
    [(191, 24, 294, 70, (288, 80)), (257, 65, 392, 196, (392, 196))],
)
def test_bracket_dealiasing(fp64, nkx, nky, mrad, mphi, expected):
    pre = SimpleNamespace(
        grid=SimpleNamespace(ixzero=nkx // 2), spectral=SimpleNamespace(mrad=mrad, mphi=mphi)
    )
    plan = bracket.resolve(
        (3, 1, 5, nkx, nky),
        pre,
        fp64=fp64,
        vp_devices=1,
        apar_batch=False,
    )
    assert (plan.mrad, plan.mphi) == expected
    assert plan.strategy is BracketStrategy.CUFFTDX


@pytest.mark.parametrize(
    "options, target, fused",
    [
        pytest.param({}, "bracket_mixed_ffi", 0, id="default-explicit-packing"),
        pytest.param({"fused_bracket": True}, "bracket_mixed_ffi", 1, id="mixed-callbacks"),
        pytest.param({"mixed_precision": False}, "bracket_fp64_ffi", 0, id="fp64"),
    ],
)
def test_cuda_solver_bracket_plan(monkeypatch, options, target, fused):
    monkeypatch.setattr(backends, "devices", lambda: [SimpleNamespace(platform="gpu")])
    monkeypatch.setattr(library, "is_available", lambda: True)
    df, geometry, params, _ = noisy_case(
        "adiabatic/nonlinear/itg_high_shear.yaml",
        dict(nvpar=8, nmu=4, ns=16, nkx=7, nky=4),
        **options,
    )
    pre = stage_coefficients(geometry, params)
    ops = backends.create_ops(pre, params)
    plan = ops.plan(df, params)
    assert isinstance(ops, CUDAOps)
    assert params.parallel_closure == "sbp_4_2_linked"
    assert params.sbp_damping == "curvature"
    assert plan.linear is LinearStrategy.SBP and plan.rk is RKStrategy.SBP
    assert plan.bracket.strategy is BracketStrategy.CUFFTDX

    def bracket_call(g, phi):
        return ops.nonlinear_term_iii(g, phi, plan=plan.bracket)

    graph = jax.make_jaxpr(bracket_call)(df, df[0, 0])
    call, = (eq for eq in graph.jaxpr.eqns if eq.primitive.name == "ffi_call")
    assert call.params["target_name"] == target
    assert dict(call.params["attributes"])["fused"] == fused


def test_bracket_build_limits(monkeypatch):
    with pytest.raises(ValueError, match="CUFFTDX_NKY_MAX=67"):
        bracket.row_size(False, 200, 67)
    monkeypatch.setattr(library, "device_sm", lambda: 1030)
    with pytest.raises(ValueError, match="SM 103 in GPU_ARCHITECTURES"):
        bracket.row_size(True, 96, 32)


def test_bracket_summary_and_local_strides(monkeypatch, fft_strides):
    params = GKParams(non_linear=True)
    shape = (8, 2, 8, 85, 32)
    pre = dict(grid=SimpleNamespace(ixzero=42), spectral=SimpleNamespace(mphi=96, mrad=144))
    mesh = SimpleNamespace(shape={"vp": 2, "mu": 1})
    plan = _plan(params, shape, mesh, **pre).bracket
    assert str(plan) == "cufftdx (128 x 96)"
    assert fft_strides == [(504, 504), (2016, 2016), (2016, 1024)]
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", "native")
    assert _plan(params, shape, **pre).bracket.mrad == 144
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", "126")
    with pytest.raises(ValueError, match="aliases"):
        _plan(params, shape, **pre)


def test_bracket_rejects_mismatched_spatial_grid():
    pre = SimpleNamespace(
        grid=SimpleNamespace(kx_b=jnp.zeros(9), ky_b=jnp.zeros(4)),
        spectral=SimpleNamespace(dum_s=jnp.ones(8)),
    )
    df = jnp.zeros((4, 2, 8, 11, 4))
    with pytest.raises(ValueError, match="spatial grid"):
        CUDAOps(pre).nonlinear_term_iii(df, df[0, 0])


@pytest.mark.parametrize("choice", ["auto", "native"])
def test_bracket_rejects_short_padding_on_offset_grid(monkeypatch, choice):
    monkeypatch.setenv("GYARADAX_BRACKET_MRAD", choice)
    pre = dict(grid=SimpleNamespace(ixzero=30), spectral=SimpleNamespace(mphi=96, mrad=128))
    with pytest.raises(ValueError, match=rf"mrad=128 .*GYARADAX_BRACKET_MRAD={choice}.*needs 139"):
        _plan(GKParams(non_linear=True), (8, 2, 8, 85, 32), **pre)


@pytest.mark.parametrize("apar_batch", [True, False])
def test_bracket_sharded_em_strides(fft_strides, apar_batch):
    pre = SimpleNamespace(
        grid=SimpleNamespace(ixzero=42), spectral=SimpleNamespace(mphi=96, mrad=144)
    )
    # two species, three local velocities, one local magnetic moment and eight rows
    bracket.resolve(
        (2, 6, 2, 8, 85, 32),
        pre,
        fp64=False,
        vp_devices=2,
        apar_batch=apar_batch,
    )
    pitch = 1008 if apar_batch else 504
    expected = [(pitch, pitch), (1512, 1512), (1512, 768)]
    assert fft_strides == expected


@pytest.mark.parametrize("nv,nmu,nsp", [(8, 1, 1), (48, 8, 2), (97, 16, 3)])
def test_bracket_workspace_stops_growing_at_eight_velocities(fft_strides, nv, nmu, nsp):
    pre = SimpleNamespace(
        grid=SimpleNamespace(ixzero=128), spectral=SimpleNamespace(mphi=196, mrad=392)
    )
    bracket.resolve(
        (nsp, nv, nmu, 48, 257, 65), pre, fp64=False, vp_devices=1, apar_batch=True
    )
    assert fft_strides == [(12384, 12384), (49536, 49536), (49536, 24960)]


@pytest.mark.parametrize("arith,target", [("fp64", "es"), ("ds", "ds")])
def test_native_ffi_trace(arith, target):
    df, geometry, params, _ = noisy_case(
        "kinetic/nonlinear/benchmark.yaml",
        dict(nvpar=8, nmu=4, ns=8, nkx=7, nky=4),
        dict(
            backend="cuda",
            parallel_closure="native",
            fused_linear=True,
            linear_arith=arith,
            non_linear=False,
        ),
    )
    pre = stage_coefficients(geometry, params)
    ops = CUDAOps(pre)
    plan = ops.plan(df, params)

    def trace(g):
        fields = ops.compute_fields(g, geometry, params)
        slope = ops.linear_rhs(g, fields[0], params)
        acc, stage, _, _ = ops.rk_stage(g, fields, params, g, g, 0.1, 0.2, None, plan=plan)
        return slope, acc, stage

    graph = jax.make_jaxpr(trace)(df)
    assert all(out.shape == df.shape for out in graph.out_avals)
    calls = [eq for eq in graph.jaxpr.eqns if eq.primitive.name == "ffi_call"]
    assert [eq.params["target_name"] for eq in calls] == [
        "gyaradax.stencil.field_moments",
        f"gyaradax.stencil.linear_rhs_{target}",
        f"gyaradax.stencil.linear_rhs_{target}_rk",
    ]
    rhs, rk = calls[-2:]
    assert (len(rhs.invars), len(rk.invars)) == (18, 23)
    assert [v.aval for v in rhs.invars[:16]] == [v.aval for v in rk.invars[:16]]
    assert rhs.invars[2].aval.dtype == (jnp.float32 if arith == "ds" else jnp.float64)


@pytest.mark.parametrize("arith, em", [("fp64", False), ("ds", False), ("fp64", True)])
@pytest.mark.parametrize("mixed", [False, True])
def test_native_stage_reuses_bracket(arith, em, mixed):
    from gyaradax.solver.stages import run_stages

    df, geometry, params, _ = noisy_case(
        "kinetic/nonlinear/benchmark.yaml",
        dict(nvpar=8, nmu=4, ns=8, nkx=7, nky=4),
        dict(
            backend="cuda",
            parallel_closure="native",
            fused_linear=True,
            linear_arith=arith,
            non_linear=True,
            nlapar=em,
            nlbpar=em,
            beta=0.01,
            disp_par_conserve=2 if em else 0,
            collisions=True,
            coll_freq=1e-3,
            coll_mom_conservation=not em,
        ),
    )
    ops = CUDAOps(stage_coefficients(geometry, params), mixed_precision=mixed)
    plan = ops.plan(df, params)
    assert plan.rk is RKStrategy.NATIVE

    def advance(g):
        return run_stages(g, geometry, params, ops, 0.01, None, plan).df

    graph = jax.make_jaxpr(advance)(df)
    calls = [e for e in graph.jaxpr.eqns if e.primitive.name == "ffi_call"]
    brackets = [e for e in calls if e.params["target_name"].startswith("bracket_")]
    stages = [e for e in calls if "linear_rhs" in e.params["target_name"]]
    assert len(brackets) == len(stages) == 4
    for i, (bracket_call, stage) in enumerate(zip(brackets, stages, strict=True)):
        index = stage.invars.index(bracket_call.outvars[0])
        aliases = {index: 0 if i == 3 else 1}
        if i in (1, 2):
            aliases[index - 1] = 0
        assert dict(stage.params["input_output_aliases"]) == aliases
        assert stage.invars[index].aval.dtype == jnp.complex128
        if em:
            assert stage.invars[0] is bracket_call.invars[0]
    for call in calls:
        if call.params["target_name"].endswith("field_moments"):
            assert len(call.outvars) == 1


@pytest.mark.parametrize(
    "damping,reuse", [("curvature", True), ("upwind", True), ("upwind", False)]
)
@pytest.mark.parametrize("collisions", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("measured", [False, True])
def test_sbp_stage_aliases(monkeypatch, caplog, damping, reuse, collisions, mixed, measured):
    from gyaradax.solver.stability import free_energy_metric
    from gyaradax.solver.stages import run_stages, stage_carry

    caplog.set_level("DEBUG", logger="gyaradax.backends._sbp")
    monkeypatch.setattr(library, "upwind_in_place", lambda *args: reuse)

    df, geometry, params, _ = noisy_case(
        "adiabatic/nonlinear/itg_high_shear.yaml",
        {"nvpar": 8, "nmu": 4, "ns": 16, "nkx": 7, "nky": 4},
        {
            "backend": "cuda",
            "parallel_closure": "sbp_4_2_linked",
            "sbp_damping": damping,
            "fused_linear": True,
            "collisions": collisions,
            "coll_freq": 1e-3,
        },
    )
    pre = stage_coefficients(geometry, params)
    ops = CUDAOps(pre, mixed_precision=mixed)

    def advance(g):
        carry = stage_carry(g, params, pre)
        metric = free_energy_metric(geometry, params, pre) if measured else None
        return run_stages(g, geometry, params, ops, 0.01, carry, ops.plan(g, params), metric)

    graph = jax.make_jaxpr(advance)(df)
    calls = [
        e for e in graph.jaxpr.eqns if e.params.get("target_name") == "gyaradax.stencil.sbp_volume"
    ]
    solves = [
        e
        for e in graph.jaxpr.eqns
        if e.params.get("target_name") == "gyaradax.stencil.sbp_upwind_zolotarev"
    ]
    assert len(solves) == (4 if damping == "upwind" else 0)
    expected = {0: 0, 1: 1} if reuse else {}
    assert all(dict(e.params["input_output_aliases"]) == expected for e in solves)
    if reuse:
        assert "separate correction buffers" not in caplog.text
    else:
        assert "separate correction buffers" in caplog.text
    assert [len(e.invars) for e in calls] == [40] * 4
    partials = [(4, 16, 5, 3), (0,), (4, 16, 5, 8), (4, 16, 5, 1)]
    assert [e.outvars[-1].aval.shape for e in calls] == (partials if measured else [(0,)] * 4)
    for call in calls:
        collision = call.invars[7].aval
        assert collision.shape == ((1, 9, 8, 4, 16) if collisions else (0,))
        assert collision.dtype == (jnp.float64 if collisions else jnp.complex128)
    assert [dict(e.params["input_output_aliases"]) for e in calls] == [
        {10: 1},
        {10: 1},
        {9: 0, 10: 1},
        {10: 0},
    ]


# Expected (linear, RK) by supported request. A fallback is never an acceptable
# alternative for these rows, even if it gives the same numerical answer.
_CUDA_NATIVE = {
    ("fp64", "plain"): (LinearStrategy.GENERAL, RKStrategy.EXPLICIT),
    ("fp64", "fused"): (LinearStrategy.ES, RKStrategy.NATIVE),
    ("ds", "plain"): (LinearStrategy.DS, RKStrategy.EXPLICIT),
    ("ds", "fused"): (LinearStrategy.DS, RKStrategy.NATIVE),
}


@pytest.mark.parametrize("case", pairwise_cases(), ids=lambda case: case.id)
def test_supported_plan(case, record_property):
    params = GKParams(**case.options)
    kinetic = case.electrons == "kinetic"
    sbp = case.closure != "native"
    cuda = case.backend == "cuda"
    shape = (8, 2, 16, 7, 4)
    if kinetic:
        shape = (2, *shape)
    mesh = SimpleNamespace(shape={"sp": 1, "vp": 2, "mu": 1}) if case.mesh == "vp2" else None
    plan = _plan(
        params,
        shape,
        mesh,
        backend=CUDAOps if cuda else JAXOps,
        grid=SimpleNamespace(ixzero=3),
        spectral=SimpleNamespace(mrad=16, mphi=16),
        phi_weight=True if kinetic else None,
        sbp=True if sbp else None,
        collisions=SimpleNamespace(self_stencil=None) if params.collisions else None,
        ds=True if case.arithmetic == "ds" else None,
    )
    record_property("requested_plan", case.id)
    record_property("resolved_plan", str(plan))
    assert plan.backend.value == case.backend
    assert plan.precision.value == case.arithmetic
    assert plan.parallel.closure.value == case.closure
    assert plan.mesh == (1, 2 if mesh else 1, 1)
    assert not plan.diagnostics
    if not cuda:
        expected = LinearStrategy.JAX, RKStrategy.EXPLICIT
    elif sbp:
        expected = LinearStrategy.SBP, RKStrategy.SBP
    elif case.fusion == "fused" and case.fields != "es":
        expected = LinearStrategy.GENERAL, RKStrategy.NATIVE
    else:
        expected = _CUDA_NATIVE[case.arithmetic, case.fusion]
    assert (plan.linear, plan.rk) == expected

    fields = FieldStrategy.JAX
    if sbp:
        fields = FieldStrategy.SBP
    elif cuda and kinetic and (case.fields != "es" or case.fusion == "fused"):
        fields = FieldStrategy.MOMENTS
    assert plan.fields is fields
    collision = CollisionStrategy.OFF
    if case.collision != "collisionless":
        collision = CollisionStrategy.JAX
        if case.fusion == "fused":
            collision = (
                CollisionStrategy.CUDA if case.collision == "momentum" else CollisionStrategy.FUSED
            )
    assert plan.collisions is collision
    bracket_strategy = BracketStrategy.OFF
    if case.evolution == "nonlinear":
        bracket_strategy = BracketStrategy.CUFFTDX if cuda else BracketStrategy.JAX
    assert plan.bracket.strategy is bracket_strategy
