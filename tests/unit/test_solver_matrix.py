"""Audit the covering array by projecting each pair of named axes independently."""

from dataclasses import fields
from itertools import combinations
from operator import attrgetter

from tests.support.matrix import FFT_CASES, PlanCase, feasible_cases, pairwise_cases


def test_feasible_pair_coverage():
    domain = set(feasible_cases())
    selected = pairwise_cases()
    assert len(domain) == 312
    assert set(selected) <= domain
    assert len(selected) < len(domain)
    missing = {}
    count = 0
    for a, b in combinations(fields(PlanCase), 2):
        project = attrgetter(a.name, b.name)
        feasible = set(map(project, domain))
        count += len(feasible)
        uncovered = feasible - set(map(project, selected))
        if uncovered:
            missing[a.name, b.name] = uncovered
    assert count == 184
    assert not missing


def test_stable_ids_and_required_interactions():
    ids = [row.id for row in pairwise_cases()]
    assert ids == [row.id for row in pairwise_cases()]
    assert len(ids) == len(set(ids))
    assert {row.electrons for row in FFT_CASES} == {"adiabatic", "kinetic"}
    assert {row.id for row in FFT_CASES} <= set(ids)
    assert "cuda-kinetic-native-fp64-es-momentum-fused-single-linear" in ids
    assert "cuda-kinetic-native-ds-es-collisional-fused-vp2-nonlinear" in ids
