"""Production geometry and RK4 against independent verification references."""

import numpy as np
import pytest

from verification import orbit_theory as ot
from verification.cases import evaluate, regressions, run
from verification.operators import Collocated
from verification.orbit_run import configuration, setup
from verification.report import passed, report
from verification.suite import ACCURACY, CASES

pytestmark = pytest.mark.verification


@pytest.mark.parametrize("model", ["circ", "miller"])
def test_torus(model):
    m = configuration("T1", geometry=model)
    g, _, _ = setup(m)
    b, f, db, drift = ot.torus(model)(np.asarray(g["sgrid"]))
    np.testing.assert_allclose(g["bn"], b, atol=1e-7)
    np.testing.assert_allclose(g["ffun"], f, atol=1e-7)
    np.testing.assert_allclose(g["gfun"], f * db / b, atol=4e-7)
    np.testing.assert_allclose(g["dfun"][:, 1] * g["krho"][1], drift, atol=5e-7)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["D1", "M1"])
def test_rk4(name):
    case = next(c for c in regressions() if c.name == name)
    report = evaluate(case, run(case))
    assert report["status"] == "pass", report["checks"]


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,axis,grids",
    [
        ("P1", "ns", (32, 64)),
        ("P2", "ns", (32, 64)),
        ("P3", "ns", (32, 64)),
        ("P4", "ns", (32, 64)),
        ("P4-slow", "ns", (32, 64)),
        ("K4", "nmu", (8, 16)),
    ],
)
def test_refinement(name, axis, grids):
    result = report(CASES[name], Collocated(), axes=(axis,), values=grids)
    assert passed(result), result
    orders = {
        row["observable"]: row["order"][0]
        for row in result["series"][0]["observables"]
        if row["kind"] == ACCURACY and row["order"][0] is not None
    }
    if name == "P1":
        # limited by the velocity grid
        assert abs(orders.pop("phase_mixing_error")) < 0.1
    assert orders and min(orders.values()) > 0, orders
