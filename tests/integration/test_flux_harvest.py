import numpy as np
import pytest

from gyaradax.diagnostics.fluxes import calculate_fluxes_kinetic, get_integrals
from gyaradax.operators.poisson import calculate_phi
from tests.support.cases import noisy_case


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
    from gyaradax.quasilinear.linear_pipeline import _harvest
    from gyaradax.quasilinear.point_eval import _linear_harvest

    df, geom, params, _ = noisy_case(
        "em/nl_em_waltz_b01.yaml", dict(nvpar=8, nmu=4, ns=16, nkx=5, nky=3),
        backend="jax", mixed_precision=False,
    )
    params = replace(params, non_linear=False, nlapar=apar_on, nlbpar=bpar_on)

    @jax.jit
    def harvest(initial):
        spec, _, _, gamma, fluxes, final = _linear_harvest(
            params,
            geom,
            initial.shape[-5:],
            n_steps_linear=1,
            early_stop=False,
            early_stop_opts=None,
            df0=initial,
        )
        g, phi, _, _, _ = final
        return spec["flux_kxy"], fluxes, g, phi, gamma

    ion_heat, fluxes, g, phi, gamma = harvest(df)
    pre = linear_precompute(geom, params)
    _, apar, bpar = _compute_fields(g, geom, params, pre)
    f = g_to_f(g, apar, params, pre)
    reference = _harvest(geom, f, phi, gamma, params=params, apar=apar, bpar=bpar, pre=pre)
    np.testing.assert_allclose(fluxes, reference["fluxes_kxy_sp"], rtol=2e-13, atol=1e-16)
    np.testing.assert_array_equal(ion_heat, fluxes[0, 1])


def test_rollout_channels_match_physical_distribution():
    from gyaradax import prepare_solver
    from gyaradax.diagnostics.fluxes import calculate_em_fluxes
    from gyaradax.operators.fields import _compute_fields, g_to_f
    from gyaradax.solver.prepare import SolverState
    from workflows.comparisons.rollouts import flux_channels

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
