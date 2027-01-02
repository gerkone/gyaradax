import numpy as np
import pytest

from gyaradax.diagnostics.fluxes import calculate_fluxes_kinetic, get_integrals
from gyaradax.operators.poisson import calculate_phi
from tests.support.cases import noisy_case


@pytest.mark.parametrize("closure", ["native", "sbp_4_2_linked"])
def test_adiabatic_integrals_reuse_poisson(closure, monkeypatch):
    from dataclasses import replace

    import jax

    from gyaradax.operators import poisson
    from gyaradax.operators.precompute import stage_coefficients
    from tests.support.sbp import _case, _state

    geom, p, _, _ = _case("adiabatic", compute=stage_coefficients)
    if closure == "native":
        p = replace(p, parallel_closure=closure, sbp_disp=None, sbp_origin=None)
    pre = stage_coefficients(geom, p)
    df = _state(pre)
    reference = calculate_phi(geom, df, p)

    def unexpected(*args):
        pytest.fail("diagnostics rebuilt the adiabatic field weights")

    monkeypatch.setattr(poisson, "precompute_phi_adiabatic", unexpected)
    with jax.disable_jit():
        phi, _ = get_integrals(df, geom, p, pre)
    np.testing.assert_allclose(phi, reference, rtol=2e-13, atol=1e-14)


def test_kinetic_fluxes_reuse_gyroaverages(monkeypatch):
    from gyaradax.diagnostics.fluxes import calculate_em_fluxes
    from gyaradax.operators import poisson
    from gyaradax.operators.fields import _compute_fields
    from gyaradax.operators.precompute import linear_precompute

    df, geom, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml", dict(nvpar=8, nmu=4, ns=16, nkx=5, nky=3),
        backend="jax", mixed_precision=False,
    )
    pre = linear_precompute(geom, params)
    _, apar, _ = _compute_fields(df, geom, params, pre)
    phi = calculate_phi(geom, df, params=params, pre=pre)
    es = calculate_fluxes_kinetic(geom, df, phi)
    em = calculate_em_fluxes(geom, df, apar, params=params)

    def unexpected_call(*args):
        pytest.fail("flux diagnostics rebuilt the gyroaverage after precompute")

    monkeypatch.setattr(poisson, "j0", unexpected_call)
    _, cached_es = get_integrals(df, geom, params=params, pre=pre)
    cached_em = calculate_em_fluxes(geom, df, apar, params=params, pre=pre)
    np.testing.assert_allclose(cached_es, es, rtol=2e-13, atol=1e-16)
    np.testing.assert_allclose(cached_em, em, rtol=2e-13, atol=1e-16)


@pytest.mark.parametrize("apar_on,bpar_on", [(True, False), (False, True), (True, True)], ids=["apar", "bpar", "both"])
def test_kinetic_ql_harvest_keeps_each_species_flutter_flux(apar_on, bpar_on):
    from dataclasses import replace

    import jax

    from gyaradax.operators.fields import _compute_fields, g_to_f
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.diagnostics.fluxes import calculate_em_fluxes
    from gyaradax.operators.prepare.species import species_geometry
    from gyaradax.quasilinear.point_eval import _linear_harvest

    df, geom, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml", dict(nvpar=8, nmu=4, ns=16, nkx=5, nky=3),
        backend="jax", mixed_precision=False,
    )
    params = replace(params, non_linear=False, nlapar=apar_on, nlbpar=bpar_on, sbp_origin="frozen")

    pre = linear_precompute(geom, params)

    @jax.jit
    def harvest(initial):
        spec, _, _, fluxes, g = _linear_harvest(
            params,
            geom,
            initial.shape[-5:],
            n_steps_linear=1,
            early_stop=False,
            early_stop_opts=None,
            df0=initial,
            pre=pre,
        )
        return spec["flux_kxy"], fluxes, g

    ion_heat, fluxes, g = harvest(df)
    phi, apar, bpar = _compute_fields(g, geom, params, pre)
    f = g_to_f(g, apar, params, pre)
    es = calculate_fluxes_kinetic(species_geometry(geom, params), f, phi, reduce=False, pre=pre)
    em = calculate_em_fluxes(geom, f, apar, params, bpar, pre, reduce=False)
    np.testing.assert_allclose(fluxes, es + em, rtol=2e-13, atol=1e-16)
    np.testing.assert_array_equal(ion_heat, fluxes[0, 1])


def test_ql_point_accepts_prepared_sbp_under_jit_and_vmap():
    import jax

    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.quasilinear import ql_at_point

    df, geom, params, _ = noisy_case(
        "adiabatic/nonlinear/itg_high_shear.yaml",
        dict(nvpar=8, nmu=2, ns=8, nkx=5, nky=3),
        backend="jax", non_linear=False,
    )

    def evaluate(initial, pre=None):
        return ql_at_point(
            params, geom, initial.shape, df0=initial, pre=pre, n_steps_linear=1, early_stop=False
        )

    with pytest.raises(ValueError, match="linear_precompute outside jit"):
        jax.eval_shape(evaluate, df)
    pre = linear_precompute(geom, params)
    batched = jax.jit(jax.vmap(evaluate, in_axes=(0, None)))
    fluxes = batched(df[None], pre)
    assert all(f.shape == (1,) and np.isfinite(f).all() for f in fluxes)


def test_rollout_channels_match_physical_distribution():
    from gyaradax import prepare_solver
    from gyaradax.diagnostics.fluxes import calculate_em_fluxes
    from gyaradax.operators.fields import _compute_fields, g_to_f
    from gyaradax.solver.prepare import SolverState
    from workflows.em_validation.rollouts import flux_channels

    df, geom, params, history = noisy_case(
        "em/nl_em_waltz_b01.yaml", dict(nvpar=8, nmu=4, ns=16, nkx=5, nky=3),
        overrides={"nlbpar": True}, backend="jax", mixed_precision=False,
    )
    solver = prepare_solver(geom, params)
    result = solver.run(SolverState(df, history), steps=1)
    g = result.state.df
    channels = flux_channels(solver, g, result.fluxes)
    assert set(channels) == {"es", "em", "bpar"}
    phi, a, b = _compute_fields(g, geom, params, solver.pre)
    f = g_to_f(g, a, params, solver.pre)
    expected = {
        "es": calculate_fluxes_kinetic(geom, f, phi, pre=solver.pre),
        "em": calculate_em_fluxes(geom, f, a, params, pre=solver.pre),
        "bpar": calculate_em_fluxes(geom, f, None, params, b, solver.pre),
    }
    for key, flux in expected.items():
        np.testing.assert_allclose(channels[key], np.ravel(flux), rtol=2e-13, atol=1e-16)


@pytest.mark.parametrize("kinetic", [False, True])
def test_cli_reference_uses_flux_times_without_growth(tmp_path, capsys, kinetic):
    from gyaradax.cli import _report

    fluxes = np.array([[0, 3, 0], [0, 6, 0]])
    if kinetic:
        fluxes = np.stack((fluxes, 2 * fluxes), axis=1)
    np.savez(tmp_path / "fluxes.npz", time=[1.0, 3.0], fluxes=fluxes)
    np.savetxt(tmp_path / "time.dat", [1.0, 2.0, 3.0])
    np.savetxt(tmp_path / "fluxes.dat", [[0, x, 0, 0, 2 * x, 0] for x in (3, 100, 6)])

    _report(str(tmp_path), str(tmp_path), "example", kinetic)
    output = capsys.readouterr().out
    if kinetic:
        assert output.count("rel_err=0.00e+00") == 2
    else:
        assert "abs_err=0.00e+00" in output


@pytest.mark.parametrize("kinetic", [False, True])
def test_nonlinear_tail_can_span_the_entire_run(kinetic):
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.quasilinear.point_eval import initial_df, nl_at_point
    from gyaradax.solver.rk4 import default_state, gksolve

    config = "kinetic/nonlinear/benchmark.yaml" if kinetic else "adiabatic/nonlinear/itg_high_shear.yaml"
    grid = dict(nvpar=8, nmu=4, ns=16, nkx=5, nky=3)
    _, geom, params, _ = noisy_case(config, grid, backend="jax", adaptive_dt=True)
    shape = tuple(grid.values())
    df = initial_df(*shape, nsp=2 if kinetic else 0)
    pre = linear_precompute(geom, params)
    state = default_state(nky=grid["nky"])
    final, (_, flux), _ = gksolve(
        df, geom, params, state, n_steps=2, pre=pre
    )
    expected = [flux[0, 1], flux[1, 1], flux[1, 0]] if kinetic else [flux[1], flux[1], 0.0]
    *actual, warm = nl_at_point(params, geom, shape, n_steps=2, tail_blocks=1, block=2, return_df=True)
    np.testing.assert_allclose(warm, final, rtol=1e-11, atol=1e-19)
    np.testing.assert_allclose(actual, np.clip(expected, [0.0, 0.0, -1e5], 1e5), rtol=1e-11, atol=1e-19)
    burned, _, history = gksolve(final, geom, params, state, n_steps=1, pre=pre)
    expected_df, _, _ = gksolve(burned, geom, params, history, n_steps=2, pre=pre)
    *_, resumed = nl_at_point(
        params, geom, shape, n_steps=3, tail_blocks=1, block=2, df_init=warm, return_df=True
    )
    np.testing.assert_allclose(resumed, expected_df, rtol=1e-11, atol=1e-19)
    with pytest.raises(ValueError, match="df_init shape"):
        nl_at_point(params, geom, shape, df_init=warm[0])
    with pytest.raises(ValueError, match="averaging window"):
        nl_at_point(params, geom, shape, n_steps=1, tail_blocks=1, block=2)
