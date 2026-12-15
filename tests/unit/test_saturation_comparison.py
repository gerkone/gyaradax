"""Separate statistical decision boundaries from the optional stationarity backend."""

import numpy as np
import pytest

from workflows.comparisons import saturation


@pytest.mark.parametrize(
    "shift,expected", [(0, "equivalent"), (1, "inconclusive"), (2, "different")]
)
def test_interval_must_resolve_absolute_margin(monkeypatch, shift, expected):
    monkeypatch.setattr(saturation, "stationarity_test", lambda x: {"is_stationary": True})
    series = np.tile([1.0, -1.0], 50)
    result = saturation.heat_score(series + shift, -series, 1)
    assert result["status"] == expected
    # t(.975, 98) = 1.984467, independent means each have variance 2/99.
    half = 1.984467 * np.sqrt(4 / 99)
    np.testing.assert_allclose(result["ci95"], [shift - half, shift + half], rtol=1e-6)


def test_both_windows_must_be_stationary(monkeypatch):
    x = np.arange(100.0)
    monkeypatch.setattr(saturation, "stationarity_test", lambda y: {"is_stationary": y is x})
    assert saturation.heat_score(x, x.copy(), 100)["status"] == "inconclusive"
    assert saturation.heat_score(x.copy(), x, 100)["status"] == "inconclusive"


@pytest.mark.parametrize("margin", [0, -1, np.nan, np.inf])
def test_margin_must_be_positive_finite(margin):
    with pytest.raises(ValueError):
        saturation.heat_score([1], [1], margin)


def test_every_species_must_resolve_the_margin(monkeypatch):
    monkeypatch.setattr(saturation, "stationarity_test", lambda x: {"is_stationary": True})
    series = np.tile([1.0, -1.0], 50)
    times = np.arange(len(series))
    spec = np.tile([1.0, 2.0, 4.0], (100, 1))
    species = ["ion", "electron"]
    ref = dict(
        time=times,
        species=species,
        average={"window": [0, 99]},
        fluxes={s: {"heat": series} for s in species},
        kx_spectrum=spec,
        ky_spectrum=spec,
    )
    flux = np.zeros((100, 2, 3))
    flux[:, :, 1] = -series[:, None]
    run = dict(time=times, fluxes=flux, kx_spec=spec, ky_spec=spec)
    assert saturation.compare_saturation(run, ref, 1)["status"] == "equivalent"
    del run["ky_spec"]
    result = saturation.compare_saturation(run, ref, 1)
    assert result["status"] == "equivalent"
    assert result["spectra"]["ky"]["status"] == "incomplete"
    flux[:, 1, 1] += 1
    assert saturation.compare_saturation(run, ref, 1)["status"] == "inconclusive"
    flux[:, 1, 1] += 1
    assert saturation.compare_saturation(run, ref, 1)["status"] == "different"
    flux[0, 0, 1] = np.nan
    assert saturation.compare_saturation(run, ref, 1)["status"] == "inconclusive"
