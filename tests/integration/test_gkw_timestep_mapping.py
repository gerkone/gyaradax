from pathlib import Path

from omegaconf import OmegaConf

from gyaradax.core.params import gkparams_from_config, gkparams_from_runtime
from gyaradax.io.gkw import parse_input_dat, run_inputs, runtime_params


def _write_input(tmp_path: Path, control_body: str) -> Path:
    path = tmp_path / "input.dat"
    path.write_text(
        f"&CONTROL\n{control_body}\n/\n&GRIDSIZE\nadiabatic_electrons = .true.\n/\n",
        encoding="utf-8",
    )
    return path


def test_gkw_timestep_uses_overridden_linearity():
    directory = Path(__file__).parents[1] / "data/gkw_cases/geometry_parity/miller"
    _, params, _ = run_inputs(directory, non_linear=True)
    assert params.adaptive_dt is True
    assert not gkparams_from_runtime({"non_linear": True}, non_linear=False).adaptive_dt
    assert not gkparams_from_runtime({"nl_dtim_est": False}, non_linear=True).adaptive_dt
    assert not gkparams_from_runtime({}, non_linear=True, adaptive_dt=False).adaptive_dt


def test_gkw_runtime_nonlinear_absent_nl_dtim_est_defaults_adaptive_true() -> None:
    params = gkparams_from_runtime({"non_linear": True})
    assert params.adaptive_dt is True
    assert params.fac_dtim_est == 0.95
    assert params.fac_dtim_nl == 1.0


def test_gkw_runtime_nonlinear_false_nl_dtim_est_disables_adaptive() -> None:
    params = gkparams_from_runtime({"non_linear": True, "nl_dtim_est": False})
    assert params.adaptive_dt is False


def test_gkw_runtime_linear_true_nl_dtim_est_still_disables_adaptive() -> None:
    params = gkparams_from_runtime({"non_linear": False, "nl_dtim_est": True})
    assert params.adaptive_dt is False


def test_gkw_runtime_fac_dtim_est_and_fac_dtim_nl_parse_separately(tmp_path: Path) -> None:
    input_path = _write_input(
        tmp_path,
        "NON_LINEAR = .true.\nNL_DTIM_EST = .true.\nFAC_DTIM_EST = 0.77\nFAC_DTIM_NL = 0.33\n",
    )
    runtime = runtime_params(parse_input_dat(str(input_path)))
    params = gkparams_from_runtime(runtime)

    assert params.adaptive_dt is True
    assert params.fac_dtim_est == 0.77
    assert params.fac_dtim_nl == 0.33


def test_yaml_adaptive_dt_default_remains_false() -> None:
    cfg = OmegaConf.create(
        {
            "solver": {},
            "physics": {},
            "geometry": {},
            "grid": {"adiabatic_electrons": True},
        }
    )
    params = gkparams_from_config(cfg)
    assert params.adaptive_dt is False
    assert params.fac_dtim_est == 0.95
    assert params.fac_dtim_nl == 0.95


def test_yaml_adaptive_dt_true_without_safety_uses_default_nonlinear_safety() -> None:
    cfg = OmegaConf.create(
        {
            "solver": {"adaptive_dt": True, "non_linear": True},
            "physics": {},
            "geometry": {},
            "grid": {"adiabatic_electrons": True},
        }
    )
    params = gkparams_from_config(cfg)
    assert params.adaptive_dt is True
    assert params.fac_dtim_nl == 0.95


def test_disabled_normalization_keeps_the_growth_window():
    import numpy as np

    from gyaradax import prepare_solver
    from gyaradax.core.params import gkparams_from_input_and_geometry
    from gyaradax.geometry import compute_geometry
    from tests.support.em import TEMPLATES

    deck = parse_input_dat(TEMPLATES / "linear_apar.input.dat")
    geom = compute_geometry(q=2.0, shat=1.0, eps=0.166, ns=8, nkx=5, nky=3, nvpar=8, nmu=4)
    params = gkparams_from_input_and_geometry(deck, geom, backend="jax")
    solver = prepare_solver(geom, params)
    state = solver.initialize()
    result = solver.run(state, steps=params.naverage).state.time_state
    assert int(result.step) == 20
    assert float(result.window_elapsed) == 0.0
    np.testing.assert_array_equal(result.accumulated_norm_factor, 1.0)
    rates = np.asarray(result.last_growth_rate)
    assert np.isfinite(rates).all() and np.any(rates != 0.0)
