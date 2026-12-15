"""Cross-check the independent collision references and exercise the real operators."""

from dataclasses import replace

import numpy as np
import pytest

from verification import landau
from verification import landau_reference as ref

pytestmark = pytest.mark.verification


@pytest.mark.parametrize("me", [0.25, 0.04, 0.00027245])
def test_landau_flow_and_temperature_exchange(me):
    """Check both physical rates in the actual 32 x 12 slab operator."""
    grid = (32, 12, 3)
    k = landau.slab_matrix(grid, landau.params(me))
    w = landau.velocity(grid)[2]
    h = landau.sample_basis(4, grid) @ ref.exchange_modes(4, me)
    perturbation = h / np.sqrt(np.tile(w.ravel(), 2))[:, None]
    rates = (perturbation * (k @ perturbation)).sum(0) / (h * h).sum(0)
    np.testing.assert_allclose(rates, ref.rates(me), rtol=0.01, atol=0)


@pytest.mark.parametrize("me", [1.0, 0.00027245])
def test_landau_species_order(me):
    """The quadrature assignment must follow physical cell size, including ties."""
    grid = (12, 6, 3)
    w = landau.velocity(grid)[2]
    p = landau.params(me)
    swapped = replace(p, mas=p.mas[::-1], signz=p.signz[::-1], vthrat=p.vthrat[::-1])
    k = landau.slab_matrix(grid, swapped)
    idx = np.arange(2 * w.size).reshape(2, -1)[::-1].ravel()
    expected = landau.slab_matrix(grid, landau.params(me))
    np.testing.assert_allclose(
        k[np.ix_(idx, idx)], expected, atol=1e-13 * abs(expected).max(), rtol=0
    )
