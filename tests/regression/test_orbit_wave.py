"""Production geometry and RK4 against independent verification references."""

import numpy as np
import pytest

from verification import orbit_theory as ot
from verification.cases import evaluate, regressions, run
from verification.orbit_run import configuration, setup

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
@pytest.mark.parametrize("name", ["P1", "P4", "D1", "M1", "K4"])
def test_rk4(name):
    case = next(c for c in regressions() if c.name == name)
    report = evaluate(case, run(case))
    assert report["status"] == "pass", report["checks"]
