"""gyaradax.transport: the ql-gyx / nl-gyx TORAX transport models."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("torax")

import jax
import jax.numpy as jnp
import torax
from torax._src.test_utils import core_profile_helpers, default_configs

from gyaradax.quasilinear import calibration, point_eval
from gyaradax.transport import GyaradaxNLConfig, GyaradaxQLConfig, GyaradaxQLTransportModel, GyaradaxTransportState
from gyaradax.geometry import build_topology
from gyaradax.transport import base
from gyaradax.transport.base import ikxspace_for_shat, local_inputs, quasilinear_inputs

GRID = dict(nvpar=32, nmu=8, ns=16, nkx=85, nky=32, ikxspace=5, krhomax=1.4)
# ql-gyx with sat0 and an explicit amplitude: the bundled records are kinetic only
QLG = dict(GRID, rule="sat0", cn=1.0)


def torax_config(transport):
    config = default_configs.get_default_config_dict()
    config["transport"] = {"core_transport_models": {"gyaradax": transport}}
    return torax.ToraxConfig.from_dict(config)


def transport_call(transport):
    tc = torax_config(transport)
    cp, rp, geo = core_profile_helpers.make_initial_inputs(tc)
    model = tc.transport.core_transport_models["gyaradax"].build_transport_model()
    coeffs, _ = model.call_implementation(
        rp.transport.core_transport_model_params["gyaradax"],
        rp,
        geo,
        cp,
        np.zeros_like(geo.rho_face_norm, dtype=bool),
        model.initial_state(rp),
    )
    return model, coeffs, geo, cp


def stub(flux):
    """A `_per_radius` that returns ``flux(params)`` and hands a warm start back unchanged."""

    def per_radius(self, params, geom, df_prev=None, warm=None):
        out = (*flux(params), {})
        return out if df_prev is None else (*out, df_prev)

    return per_radius


constant_flux = stub(lambda params: (jnp.asarray(1.0), jnp.asarray(0.5), jnp.asarray(0.0)))


def build(**fields):
    return GyaradaxQLConfig.from_dict({"model_name": "ql-gyx", **fields}).build_transport_model()


def test_fluxes_reach_torax_in_its_units(monkeypatch):
    monkeypatch.setattr(GyaradaxQLTransportModel, "_per_radius", constant_flux)
    _, coeffs, geo, cp = transport_call({"model_name": "ql-gyx", **QLG})
    qli = quasilinear_inputs(cp, geo)
    # 1 GKW gyroBohm -> chi = 2 sqrt(2) chiGB(L_ref = R) / (R/L_T); the axis has R/L_T -> 0
    gkw = 2.0 * math.sqrt(2.0) * np.asarray(qli.chiGB) * float(geo.a_minor / geo.R_major)
    np.testing.assert_allclose(
        np.asarray(coeffs.chi_face_ion)[1:], (gkw / np.asarray(qli.lref_over_lti))[1:], rtol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(coeffs.chi_face_el)[1:],
        (0.5 * gkw / np.asarray(qli.lref_over_lte))[1:],
        rtol=1e-6,
    )


def test_transport_run_with_cheap_flux(monkeypatch):
    def stiff(params):
        q_i = 0.5 * jnp.maximum(params.rlt - 4.0, 0.0) ** 1.5
        return q_i, q_i, jnp.asarray(0.0)

    stiff_flux = stub(stiff)

    monkeypatch.setattr(GyaradaxQLTransportModel, "_per_radius", stiff_flux)
    tc = torax_config({"model_name": "ql-gyx", "rho_match": (0.3, 0.6, 0.85), **QLG})
    history = torax.run_simulation(tc, progress_bar=False, max_steps=3)
    t_i = np.asarray(history.simulation_output_to_xr().profiles.T_i)
    assert history.times.shape[0] == 4 and np.all(np.isfinite(t_i)) and np.all(t_i > 0)


def test_config_and_grid():
    tc = torax_config({"model_name": "nl-gyx", "rho_match": (0.3, 0.6)})
    assert type(
        tc.transport.core_transport_models["gyaradax"].build_transport_model()
    ).__name__ == ("GyaradaxNLTransportModel")
    model = build(grid_preset="kinetic", nky=48, vpar_max=3.5, rule="sat0", cn=2.0)
    assert (model.nkx, model.nmu, model.nky, model.vpar_max) == (191, 12, 48, 3.5)
    assert model.cn == 2.0 and model._rule_args() == dict(rule_options={}, cn=2.0)
    with pytest.raises(ValueError, match="must be odd"):
        build(nkx=192, rule="sat0", cn=1.0)
    nonlinear = GyaradaxNLConfig.from_dict({"model_name": "nl-gyx", "kinetic": True}).build_transport_model()
    assert nonlinear.kinetic and nonlinear.nkx == 191 and nonlinear.ikxspace_choices


@pytest.mark.parametrize("preset, nkx", [("kinetic_linear", 31), ("kinetic", 191)])
def test_bundled_weight_sets(preset, nkx, tmp_path):
    path = calibration.bundled(preset)
    cal = calibration.load("sat2", path)
    model = build(kinetic=True, grid_preset=preset)
    args = model._rule_args()
    assert model.rule == "sat2" and model.calibration == str(path) and args["cn"] == 1.0 and model.nkx == nkx
    assert args["rule_options"] == {**calibration.parameters(cal, "kinetic"), "dky": model.krhomax / (model.nky - 1)}
    canonical = build(kinetic=True, grid_preset=preset, rule="canonical")
    assert canonical._rule_args() == dict(rule_options={}, cn=calibration.load("canonical", path)["parameters"]["cn"])
    assert build(kinetic=True, grid_preset=preset, rule="canonical", cn=2.0).cn == 2.0
    mine = tmp_path / "mine.json"
    calibration.save({"sat2": {**cal, "parameters": {**cal["parameters"], "b0": 0.5}}}, mine)
    assert build(kinetic=True, grid_preset=preset, calibration=str(mine))._rule_args()["rule_options"]["b0"] == 0.5
    with pytest.raises(ValueError, match="no 'canonical'"):
        build(kinetic=True, grid_preset=preset, rule="canonical", calibration=str(mine))


def test_adiabatic_has_no_bundled_weights():
    # the default kinetic grid is the low-resolution one
    assert build(kinetic=True).nkx == 31
    for rule in ("sat2", "canonical", "sat0"):
        with pytest.raises(ValueError, match="no bundled weight set for the grid preset 'adiabatic'"):
            build(rule=rule)
    with pytest.raises(ValueError, match="fitted on kinetic"):
        build(grid_preset="kinetic_linear")
    with pytest.raises(ValueError, match="no 'sat0'"):
        build(kinetic=True, rule="sat0")
    assert build(rule="canonical", cn=3.0).cn == 3.0


def test_diagnostics_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(GyaradaxQLTransportModel, "_per_radius", constant_flux)
    path = str(tmp_path / "diag.jsonl")
    transport_call(
        {"model_name": "ql-gyx", "rho_match": (0.3, 0.6), "diagnostics_path": path, **QLG}
    )
    rows = [json.loads(line) for line in open(path)]
    assert {r["radius"] for r in rows if r["call"] == rows[-1]["call"]} == {0, 1}
    assert len({r["rho_face"] for r in rows}) == 2
    assert all(r["qi_gb"] == 1.0 and isinstance(r["shat"], float) and r["t"] == 0.0 and r["wall_s"] > 0 for r in rows)


@pytest.mark.slow
@pytest.mark.parametrize("kinetic", [False, True])
def test_nl_solve(kinetic):
    fields = {"model_name": "nl-gyx", "rho_match": (0.5,), "kinetic": kinetic, "n_steps_nl": 60, "nl_block": 20, "nl_tail_blocks": 2}
    _, coeffs, _, _ = transport_call({**fields, **GRID, "nvpar": 16, "nmu": 4, "ns": 8})
    for chi in (coeffs.chi_face_ion, coeffs.chi_face_el):
        assert np.all(np.isfinite(np.asarray(chi)))


@pytest.mark.slow
def test_ql_linear_solve():
    _, coeffs, _, _ = transport_call(
        {"model_name": "ql-gyx", "rho_match": (0.5, 0.7), "n_steps_linear": 300, **QLG}
    )
    chi = np.asarray(coeffs.chi_face_ion)
    assert np.all(np.isfinite(chi)) and np.all(chi >= 0.0) and chi.max() > 0.0


def test_ikxspace_follows_shat():
    choices = (1, 2, 3, 4, 6, 8, 12, 16)
    for shat, want in ((0.05, 1), (0.4, 2), (0.8, 4), (1.0, 6), (2.0, 12), (5.0, 16), (-1.0, 6)):
        assert ikxspace_for_shat(shat, choices) == want


def test_radius_params_carry_collisions_and_shat_ikxspace(monkeypatch):
    seen = []

    def record(self, params, geom, df_prev=None, warm=None):
        seen.append((params, geom))
        out = (jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(0.0), {})
        return out if df_prev is None else (*out, df_prev)

    monkeypatch.setattr(GyaradaxQLTransportModel, "_per_radius", record)
    fields = {"model_name": "ql-gyx", "rho_match": (0.3, 0.7), **QLG, "ikxspace_choices": (1, 2, 4, 8)}
    model, _, geo, cp = transport_call(fields)
    loc = local_inputs(cp, geo, quasilinear_inputs(cp, geo), (0.5,))
    loc = {k: v[0] for k, v in loc.items()}
    params = model.gkparams(loc)
    i = int(np.argmin(np.abs(np.asarray(geo.rho_face_norm) - 0.5)))
    assert params.collisions
    np.testing.assert_allclose(float(params.coll_nref), float(cp.kinetic.n_e.face_value()[i]) / 1e19)
    np.testing.assert_allclose(float(params.coll_tref), float(cp.kinetic.T_i.face_value()[i]))
    np.testing.assert_allclose(float(params.coll_rref), float(geo.R_major))
    want = (1, 2, 4, 8)[int(np.searchsorted((1, 2, 4, 8), np.floor(6.53 * abs(float(params.shat))), "right")) - 1]
    assert model.ikxspace_at(float(params.shat)) == max(want, 1)
    geom = model.geometry(params, model.ikxspace_at(float(params.shat)))
    ref = build_topology(nkx=GRID["nkx"], nky=GRID["nky"], ikxspace=max(want, 1), ns=GRID["ns"])
    np.testing.assert_array_equal(np.asarray(geom["mode_label"]), np.asarray(ref["mode_label"]))
    assert not build(**{**fields, "collisions": False}).gkparams(loc).collisions


def test_runs_a_simulation(monkeypatch):
    def stiff(params):
        q_i = 0.5 * jnp.maximum(params.rlt - 4.0, 0.0) ** 1.5
        return q_i, q_i, jnp.asarray(0.0)

    stiff_flux = stub(stiff)

    monkeypatch.setattr(GyaradaxQLTransportModel, "_per_radius", stiff_flux)
    tc = torax_config({"model_name": "ql-gyx", "rho_match": (0.3, 0.6, 0.85), **QLG})
    history = torax.run_simulation(tc, progress_bar=False, max_steps=2)
    assert np.all(np.isfinite(np.asarray(history.simulation_output_to_xr().profiles.T_i)))


def test_warm_start_carries_the_distribution(monkeypatch, caplog):
    base._compiled.cache_clear()

    calls = []

    def per_radius(self, params, geom, df_prev=None, warm=None):
        calls.append(1)
        q_i = 0.5 * jnp.maximum(params.rlt - 4.0, 0.0) ** 1.5
        return q_i, q_i, jnp.asarray(0.0), {}, df_prev + 1.0

    monkeypatch.setattr(GyaradaxQLTransportModel, "_per_radius", per_radius)
    base._WARM.clear()
    # 0.75 and 0.875 share a face on the 4-cell grid; each tube still keeps its own state
    tc = torax_config({"model_name": "ql-gyx", "rho_match": (0.3, 0.75, 0.875), **QLG})
    history = torax.run_simulation(tc, progress_bar=False, max_steps=3)
    assert np.all(np.isfinite(np.asarray(history.simulation_output_to_xr().profiles.T_i)))
    # every call inside TORAX's loop added one to the stored distribution of each radius
    assert len(base._WARM) == 3
    counts = {float(np.asarray(df).real.flat[0]) for df, _ in base._WARM.values()}
    assert len(counts) == 1 and counts.pop() >= 3
    assert all(i == GRID["ikxspace"] for _, i in base._WARM.values())
    assert not build(warm_start=False, **QLG)._warm_df_shape()

    monkeypatch.setattr(
        GyaradaxQLTransportModel, "_per_radius",
        lambda self, params, geom, df_prev=None, warm=None: (*(jnp.asarray(jnp.nan),) * 3, {}, df_prev * jnp.nan),
    )
    base._compiled.cache_clear()
    cp, rp, geo = core_profile_helpers.make_initial_inputs(tc)
    model = tc.transport.core_transport_models["gyaradax"].build_transport_model()
    args = (rp.transport.core_transport_model_params["gyaradax"], rp, geo, cp, np.zeros_like(geo.rho_face_norm, dtype=bool))
    with caplog.at_level("ERROR", logger="gyaradax.transport"):
        coeffs, _ = model.call_implementation(*args, model.initial_state(rp))
        jax.effects_barrier()
    assert np.isnan(np.asarray(coeffs.chi_face_ion)).any()
    reported = {r.getMessage().split(" is not finite")[0] for r in caplog.records if "is not finite" in r.getMessage()}
    assert len(reported) == 2
    base._WARM.clear()


def test_only_cold_calls_spin_up(monkeypatch):
    seen = []

    def solve(params, geom, grid, **kw):
        seen.append((kw["linear_time"], kw["spinup_time"]))
        return jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(0.0), {}, kw["df0"]

    monkeypatch.setattr(point_eval, "ql_at_point", solve)
    df = jnp.zeros((4, 2, 4, 3, 2), jnp.complex64)
    grid = dict(nvpar=4, nmu=2, ns=4, nkx=3, nky=2, ikxspace=1)
    grid.update(rule="sat0", cn=1.0)
    for model in (build(**grid), build(linear_time=30.0, spinup_time=200.0, **grid)):
        for warm in (False, True):
            model._per_radius(None, None, df, jnp.asarray(warm))
    assert seen == [(None, None), (None, None), (30.0, 200.0), (30.0, 0.0)]
    with pytest.raises(ValueError, match="spinup_time"):
        build(linear_time=30.0, **grid)


def test_diverged_solve_hands_torax_nan(monkeypatch):
    def per_radius(self, params, geom, df_prev=None, warm=None):
        return jnp.asarray(1.0), jnp.asarray(0.5), jnp.asarray(0.0), {}, df_prev * jnp.nan

    monkeypatch.setattr(GyaradaxQLTransportModel, "_per_radius", per_radius)
    base._WARM.clear()
    _, coeffs, _, _ = transport_call({"model_name": "ql-gyx", "rho_match": (0.5,), **QLG})
    base._WARM.clear()
    assert np.isnan(np.asarray(coeffs.chi_face_ion)).any()


def test_iterhybrid_case_builds_its_model():
    from gyaradax.transport.cases import iterhybrid

    config = torax.ToraxConfig.from_dict(iterhybrid.CONFIG)
    model = config.transport.core_transport_models["turbulent"].build_transport_model()
    assert (model.rule, model.kinetic, model.nkx, model.linear_time, model.spinup_time) == ("sat2", True, 31, 30.0, 500.0)


def test_import_does_not_mutate_default_device():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import jax; before = jax.config.jax_default_device; "
            "import gyaradax.transport; "
            "assert jax.config.jax_default_device == before",
        ],
        check=True,
    )


def test_host_dispatch_device_guard(monkeypatch):
    fake_gpu = object()
    cpu = jax.devices("cpu")[0]
    monkeypatch.setattr(jax, "devices", lambda backend=None: [fake_gpu] if backend == "cuda" else [fake_gpu])
    assert jax.config.jax_default_device is None
    with pytest.raises(RuntimeError, match="dispatch='host'"):
        base._check_host_dispatch_device()
    with jax.default_device(cpu):
        base._check_host_dispatch_device()


def test_jax_dispatch_validation():
    tiny = dict(nvpar=4, nmu=2, ns=4, nkx=3, nky=4, ikxspace=1, rule="sat0", cn=1.0, early_stop=False)
    m = build(dispatch="jax", **tiny)
    assert m.dispatch == "jax"
    with pytest.raises(ValueError, match="backend='jax'"):
        build(dispatch="jax", backend="cuda", **tiny)
    with pytest.raises(ValueError, match="fixed ikxspace"):
        build(dispatch="jax", ikxspace_choices=(1, 2), **tiny)
    with pytest.raises(ValueError, match="diagnostics_path"):
        build(dispatch="jax", diagnostics_path="out.jsonl", **tiny)
    with pytest.raises(ValueError, match="early_stop=False"):
        build(dispatch="jax", **{**tiny, "early_stop": True})
    # linear_time bypasses early_stop so dispatch="jax" accepts it
    assert build(dispatch="jax", linear_time=1.0, spinup_time=0.0, **{**tiny, "early_stop": True}).dispatch == "jax"


def test_jax_dispatch_warm_state_and_jvp_through_torax():
    from torax._src.orchestration import run_simulation as torax_run
    from torax.experimental import TimeVaryingScalarUpdate

    config = default_configs.get_default_config_dict()
    config["numerics"] = {"evolve_ion_heat": True, "evolve_electron_heat": True, "evolve_current": False, "evolve_density": False}
    config["sources"] = {
        "generic_heat": {"P_total": 50.0e6, "electron_heat_fraction": 0.5, "gaussian_location": 0.0, "gaussian_width": 0.25}
    }
    config["solver"] = {"solver_type": "linear", "use_fixed_point": False}
    config["time_step_calculator"] = {"calculator_type": "fixed", "dt": 0.05, "t_final": 0.10}
    config["transport"] = {
        "core_transport_models": {
            "gyaradax": {
                "model_name": "ql-gyx",
                "dispatch": "jax",
                "rho_match": (0.4, 0.7),
                "kinetic": True,
                "collisions": True,
                "rule": "sat2",
                "nvpar": 6,
                "nmu": 3,
                "ns": 6,
                "nkx": 3,
                "nky": 4,
                "ikxspace": 1,
                "ikxspace_choices": (),
                "linear_time": 0.05,
                "spinup_time": 0.05,
                "gkparams_dt": 0.005,
                "warm_start": True,
                "early_stop": False,
            }
        }
    }
    tc = torax.ToraxConfig.from_dict(config)
    model = tc.transport.core_transport_models["gyaradax"].build_transport_model()
    cold = model.initial_state(None)
    assert isinstance(cold, GyaradaxTransportState)
    assert cold.df.shape == (2, 2, 6, 3, 6, 3, 4) and not np.any(np.asarray(cold.warm))

    init_state, init_ppo, step_fn = torax_run.prepare_simulation(tc)
    st0 = init_state.model_state.transport.core_transport_states["gyaradax"]
    assert isinstance(st0, GyaradaxTransportState)
    # prepare_simulation evaluates t=0 once, warming the state before time stepping begins
    assert st0.df.shape == (2, 2, 6, 3, 6, 3, 4) and np.all(np.asarray(st0.warm))

    base_provider = step_fn.runtime_params_provider

    def rollout(p_mw):
        prov = base_provider.update_provider_from_mapping(
            {"sources.generic_heat.P_total": TimeVaryingScalarUpdate(value=jnp.atleast_1d(p_mw * 1e6))}
        )

        def one_step(carry, _):
            st, ppo = carry
            return step_fn(st, ppo, runtime_params_overrides=prov), None

        (st_f, _), _ = jax.lax.scan(one_step, (init_state, init_ppo), None, length=2)
        return st_f.core_profiles.kinetic.T_i.value[0], st_f.model_state.transport.core_transport_states["gyaradax"]

    p0 = jnp.asarray(50.0, dtype=jnp.float64)
    (ti_val, st_f), (dti_dp, _) = jax.jvp(rollout, (p0,), (jnp.asarray(1.0, dtype=jnp.float64),))
    assert np.all(np.asarray(st_f.warm)) and np.all(np.isfinite(np.asarray(st_f.df)))
    h = 1e-3
    fd = (float(rollout(p0 + h)[0]) - float(rollout(p0 - h)[0])) / (2.0 * h)
    assert np.isfinite(float(dti_dp)) and abs(float(dti_dp)) > 0
    np.testing.assert_allclose(float(dti_dp), fd, rtol=1e-5)

    # xarray serialization ignores the non-serialized transport state cleanly
    history = torax.run_simulation(tc, progress_bar=False, max_steps=1)
    assert np.all(np.isfinite(np.asarray(history.simulation_output_to_xr().profiles.T_i)))
