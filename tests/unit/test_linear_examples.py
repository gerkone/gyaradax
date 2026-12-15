"""Known analytic signals isolate estimation from the linear GK solver."""

import json

import numpy as np
import pytest

from workflows import linear
from workflows.__main__ import main


def test_planned_coordinates_and_cadences(capsys):
    points = list(linear.plan())
    assert len({p.name for p in points}) == len(points) == 39
    assert [(p.coordinate, p.windows, p.steps) for p in points if p.scan == "waltz"] == [
        (b, 600, 20) for b in (0.001, 0.003, 0.005, 0.007, 0.009, 0.010)
    ]
    assert [(p.coordinate, p.windows, p.steps) for p in points if p.scan == "eigenmode"] == [
        (b, 200, 50) for b in (0.001, 0.005, 0.009)
    ]
    for scan in ("cbc-adiabatic", "cbc-kinetic"):
        assert [p.coordinate for p in points if p.scan == scan] == [
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
        ]
    main(["plan", "linear", "--group", "tem"])
    assert [row["name"] for row in json.loads(capsys.readouterr().out)] == [
        f"tem-k0.{i}0" for i in range(1, 9)
    ]


@pytest.mark.parametrize("scan, start, slope", [("drift", 4, -2.0), ("waltz", 6, 2.0)])
def test_strict_elapsed_time_fit_excludes_transient(scan, start, slope):
    t = np.array([1, 2, 3, 4, 4.1, 4.2, 4.3, 4.4, 5, 6, 6.5, 7.5, 8])
    z = np.exp(1j * np.where(t > start, slope * t, 0.2))
    point = linear.Point("signal", scan, 0.007 if scan == "waltz" else 0.2, len(t))
    values = linear.score(point, {"t": t, "midplane": z, "growth": -t})
    assert values["omega"] == pytest.approx(slope)
    assert values["gamma"] == -8
    if scan == "waltz":
        assert values["gamma_absolute_error"] == pytest.approx(8.5284)
        assert values["omega_absolute_error"] == pytest.approx(0.0766)
    else:
        assert values["omega_minus_guide"] == pytest.approx(-2.2)


def test_underresolved_trace_is_incomplete():
    point = linear.Point("short", "tem", 0.1, 3)
    with pytest.raises(ValueError, match="Unresolved"):
        linear.score(point, {"t": [1, 2, 4], "midplane": [1, 1, 1], "growth": [0, 0, 0]})
    with pytest.raises(ValueError, match="Incomplete"):
        linear.score(point, {"t": [1, 2, 3], "midplane": [1, 1, 1], "growth": [0, 0, np.nan]})


def test_common_complex_eigenmode_normalization():
    scale = 2 - 3j
    phi = np.array([1j, 0.5, 1, -1j])
    apar = np.array([-1, 1j, 0, 1])
    data = {"s": np.arange(4), "phi": phi * scale, "apar": apar * scale}
    _, potential, magnetic = linear.eigenmode(data)
    np.testing.assert_allclose(potential, phi)
    np.testing.assert_allclose(magnetic, apar)
    data["phi"][2] = 0
    with pytest.raises(ValueError, match="midplane"):
        linear.eigenmode(data)


def test_cbc_ratio_requires_matched_unstable_baseline():
    adiabatic = {"coordinate": [0.1, 0.2, 0.3], "gamma": np.array([0.0, -1.0, 0.5])}
    kinetic = {"coordinate": [0.1, 0.2, 0.3], "gamma": np.array([1.0, 2.0, 0.75])}
    np.testing.assert_equal(linear.cbc_growth_ratio(adiabatic, kinetic), [np.nan, np.nan, 1.5])
    kinetic["coordinate"].reverse()
    with pytest.raises(ValueError, match="Mismatched"):
        linear.cbc_growth_ratio(adiabatic, kinetic)
