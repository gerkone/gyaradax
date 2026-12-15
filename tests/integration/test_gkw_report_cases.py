"""Archived standard-case input selection, independent of solver evolution."""

import pytest

from workflows.comparisons.gkw_cases import WINDOWS, build_case


@pytest.mark.parametrize(
    "name,kind,windows,dt,naverage,adiabatic",
    [
        ("eiv_simple", "s-alpha", 1000, 0.01, 1, True),
        ("slab_itg", "slab_periodic", 50, 0.01, 200, True),
        ("geom_circ", "circ", 10, 0.0015, 10, False),
        ("sourcetime", "circ", None, 0.02, 4, True),
    ],
)
def test_archived_gkw_controls(name, kind, windows, dt, naverage, adiabatic):
    _, params, actual = build_case(name)
    assert actual == kind
    assert WINDOWS.get(name) == windows
    assert params.dt == dt
    assert params.naverage == naverage
    assert params.adiabatic_electrons == adiabatic
