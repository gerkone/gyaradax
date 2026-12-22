"""Archived standard-case input selection, independent of solver evolution."""

import pytest

from tests.support.em import TEMPLATES
from workflows.comparisons.gkw_cases import WINDOWS, build_case
from workflows.linear import Point
from workflows.linear_run import _kinetic, _waltz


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
    assert params.backend == "jax"
    assert params.parallel_closure == "native"
    assert actual == kind
    assert WINDOWS.get(name) == windows
    assert params.dt == dt
    assert params.naverage == naverage
    assert params.adiabatic_electrons == adiabatic


def test_linear_scans_use_native_jax(tmp_path):
    _, kinetic = _kinetic(Point("tem", "tem", 0.3))
    template = (TEMPLATES / "waltz_bpar_linear.input.dat").read_text()
    path = tmp_path / "input.dat"
    path.write_text(template.replace("nlbpar = .true.", "nlbpar = .false."))
    _, waltz = _waltz(Point("waltz", "waltz", 0.003), path)
    for params in (kinetic, waltz):
        assert params.backend == "jax"
        assert params.parallel_closure == "native"
