"""Work and launch counts of the native closure on prepared operators."""

import json
from dataclasses import replace

import numpy as np
import pytest

from gyaradax.backends.cuda.native import _links
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.performance.model import PEAKS
from gyaradax.performance.profile import summarize
from gyaradax.performance.report import render
from gyaradax.performance.study import analyze
from tests.support.cases import noisy_case


def _case(name, grid, **overrides):
    g, geometry, params, _ = noisy_case(
        name,
        grid,
        {"non_linear": False, "fused_linear": True, **overrides},
        parallel_closure="native",
        mixed_precision=False,
    )
    return g, params, stage_coefficients(geometry, params)


def _kinetic(**overrides):
    grid = {"nvpar": 8, "nmu": 4, "ns": 8, "nkx": 7, "nky": 3}
    return _case("kinetic/nonlinear/benchmark.yaml", grid, **overrides)


def _electromagnetic(**overrides):
    fields = dict(nlapar=True, nlbpar=True, beta=0.01, disp_par_conserve=2)
    return _kinetic(**fields | overrides)


def test_open_and_linked_halo_addresses():
    g, params, pre = _kinetic(disp_par_conserve=0)
    volume = analyze(g.shape, params, pre, PEAKS["h100"])["manifest"]["volume"]
    linked = int(np.sum(np.asarray(_links(pre.native)) >= 0))
    ends = 2 * 7 * 3
    assert 0 < linked < ends
    assert volume["linked_halo_loads"] == 2 * linked
    assert volume["open_halo_slots"] == 2 * (ends - linked)
    assert volume["interior_loads"] == 8 * 7 * 3
    assert not volume["peer_samples"] and not volume["closure_samples"]


def test_adiabatic_stage():
    g, params, pre = _case(
        "adiabatic/linear/itg_high_q.yaml",
        {"nvpar": 8, "nmu": 4, "ns": 8, "nkx": 1, "nky": 1},
        disp_par_conserve=0,
    )
    result = analyze(g.shape, params, pre, PEAKS["h100"])
    assert result["scheme"] == "native"
    for number, stage in enumerate(result["stages"]):
        (sweep,) = stage["kernels"]
        assert sweep["name"] == "sbp_volume"
        assert sweep["writes"]["moments_out"] == 16 * g.size // 8
        assert ("acc_out" in sweep["writes"]) == (number > 0)
        assert ("stage_out" in sweep["writes"]) == (number < 3)


@pytest.mark.parametrize("conserve", [False, True])
def test_electromagnetic_stage_and_update_candidates(conserve):
    g, params, pre = _electromagnetic(
        collisions=True,
        coll_freq=0.001,
        coll_freq_override=True,
        coll_mom_conservation=conserve,
        coll_ene_conservation=conserve,
    )
    study = analyze(g.shape, params, pre, PEAKS["h200"])
    summarize(study)
    assert "Stage 4" in render(study, json.loads(json.dumps(study)))
    plan = study["manifest"]
    assert plan["native"] and plan["projected"] and plan["collisions"] == "fused"
    # charge, its moment with the speed, the current and the conserved pair
    assert plan["moments"] == 3 + 2 * conserve
    sweep = study["stages"][0]["kernels"][-1]
    assert sweep["reads"]["g"] == g.nbytes
    assert sweep["reads"]["damped"] == 4 * g.nbytes // 8
    assert ("conserved" in sweep["reads"]) == conserve
    assert not {"adjoint", "active", "peer", "curvature_lift"} & sweep["reads"].keys()
    search = study["composition"]
    assert search["face_fusion"] is None and search["fixed_ns"] == 0
    assert search["current_ns"] == pytest.approx(study["rk4"]["schedule_ns"])
    assert len(search["candidates"]) == 16
    for row in search["candidates"]:
        if row["groups"][-1] != ["moments"] or "stages" not in row:
            continue
        reduction = row["stages"][0]["launches"][-1]
        # a separate collision pass owns the conserved pair
        moments = 3 + 2 * (conserve and row["groups"][0] != ["collision"])
        assert reduction["writes"] == {"moments_out": 16 * moments * g.size // 8}
        assert "adjoint_weight" not in reduction["reads"]
        # both launches weigh by the speed, the sweep for its projected damping
        volume = next(x for x in row["stages"][0]["launches"] if "damped" in x["reads"])
        assert volume["reads"]["speed"] == reduction["reads"]["speed"]


def test_unsupported_runs_are_rejected():
    g, params, pre = _electromagnetic()
    for change in ({"non_linear": True}, {"linear_arith": "ds"}, {"n_gpus_vp": 2}):
        with pytest.raises(ValueError, match="Analysis requires"):
            analyze(g.shape, replace(params, **change), pre, PEAKS["h100"])
