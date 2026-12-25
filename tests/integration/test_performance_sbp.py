"""Real SBP factors with irregular spatial extents and velocity quadratures."""

import json
from dataclasses import replace

import numpy as np
import pytest

from gyaradax.operators import sbp_parallel
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.performance.model import PEAKS
from gyaradax.performance.profile import summarize
from gyaradax.performance.report import render
from gyaradax.performance.study import analyze
from tests.support.sbp import _grid_case, _state


@pytest.mark.parametrize(
    "model,scheme,nv,rule,conserve",
    [
        ("adiabatic", "curvature", 8, None, False),
        ("em", "curvature", 8, None, True),
        ("compressive", "upwind", 32, None, True),
        ("bpar_only", "upwind", 9, "balanced", False),
        ("em", "upwind", 9, None, False),
    ],
)
def test_sbp_work_from_real_solver(model, scheme, nv, rule, conserve):
    geometry, params, _, _ = _grid_case(model, nv, rule, ns=19, nmu=3, damping=scheme)
    params = replace(
        params, non_linear=False, fused_linear=True, collisions=True, coll_freq=0.001,
        coll_freq_override=True, coll_mom_conservation=conserve, coll_ene_conservation=conserve,
    )
    pre = stage_coefficients(geometry, params)
    g = _state(pre)
    separate = analyze(g.shape, replace(params, fused_linear=False), pre, PEAKS["h200"])
    assert separate["manifest"]["collisions"] == "separate"
    assert "collisions → volume" in separate["composition"]["boundaries"]
    result = analyze(g.shape, params, pre, PEAKS["h200"])
    assert result["manifest"]["collisions"] == "fused"
    summarize(result)
    html = render(result, json.loads(json.dumps(result)))
    assert "Stage 4" in html and "Fusion and residency" in html
    search = result["composition"]
    rows = search["candidates"]
    assert len(rows) == 16
    (current,) = [r for r in rows if r["current"]]
    assert search["fixed_ns"] + current["schedule_ns"] == pytest.approx(
        result["rk4"]["schedule_ns"]
    )
    assert search["best_rk4_ns"] <= result["rk4"]["schedule_ns"] + 1e-6
    assert "trace → characteristics" in search["boundaries"]
    if scheme == "upwind":
        assert "projection → poles" in search["boundaries"]
    if result["manifest"]["dense_face_slots"]:
        face = search["face_fusion"]
        assert face["extra_block_barriers"] == 4 * result["manifest"]["topology"]["synthesis_faces"]
        assert face["shared_traffic_added"] > 0
        assert "trace_x" not in face["stage"]["launches"][0]["writes"]
    for row in rows:
        if "resources" not in row:
            assert row["rejected"]
            continue
        assert len(row["groups"]) == len(row["resources"])
        for i, stage in enumerate(row["stages"]):
            launches = stage["launches"]
            assert len(launches) == len(row["groups"])
            outputs = {key for launch in launches for key in launch["writes"]}
            assert "moments_out" in outputs
            assert ("acc_out" in outputs) == (i > 0)
            assert ("stage_out" in outputs) == (i < 3)
            for name in ("slope", "collision_rhs"):
                assert sum(k["reads"].get(name, 0) for k in launches) == sum(
                    k["writes"].get(name, 0) for k in launches
                )
            if row["groups"][-1] == ["moments"]:
                assert launches[-1]["reads"]["stage_out" if i < 3 else "acc_out"] == g.nbytes
            if row["groups"][0] == ["collision"]:
                assert launches[0]["writes"]["collision_rhs"] == g.nbytes
                assert launches[1]["reads"]["collision_rhs"] == g.nbytes
                assert not {"collision_stencil", "conserved"} & launches[1]["reads"].keys()
            owners = [k for k in launches if "conservation" in k["reads"]]
            assert owners == [k for k in launches if conserve and "collision_stencil" in k["reads"]]
            if row["groups"][-1] == ["RK", "moments"]:
                assert "stage_out" not in launches[-1]["reads"]
                if i == 1:
                    assert launches[-1]["reads"]["g"] == g.nbytes
    # wide sweeps keep the moments in registers, so splitting them saves no shared traffic
    for collisions in (False, True):
        shared = {
            launch["shared_bytes"]
            for row in rows
            if "stages" in row and row["name"].endswith("wide")
            for group, launch in zip(row["groups"], row["stages"][1]["launches"])
            if "volume" in group and ("collision" in group) == collisions
        }
        assert len(shared) == 1
    plan = result["manifest"]
    data = pre.sbp
    assert plan["topology"]["synthesis_faces"] == int(np.sum(np.asarray(data.face_slot) >= 0))
    trace = next(k for k in result["stages"][0]["kernels"] if k["name"] == "sbp_trace")
    if params.nlapar:
        loads = trace["reads"]["g"] + trace["extra_reads"]["g repeated ranks"]
        assert trace["reads"]["apar"] + trace["extra_reads"]["apar"] == loads
    else:
        assert "apar" not in trace["extra_reads"]
    sweeps = [s["kernels"][-1] for s in result["stages"]]
    assert ["acc_out" in w["writes"] for w in sweeps] == [False, True, True, True]
    assert ["stage_out" in w["writes"] for w in sweeps] == [True, True, True, False]
    assert ["acc" in w["reads"] for w in sweeps] == [False, False, True, True]
    assert ["mixed half step" in w["extra_reads"] for w in sweeps] == [
        False,
        params.nlapar,
        False,
        False,
    ]
    assert sweeps[0]["extra_reads"]["mu_neighbours"] == g.nbytes * 4 // 3
    assert sweeps[0]["extra_flops"]["collision zeros"] > 0
    if scheme == "upwind":
        valid = int(np.sum(np.asarray(sbp_parallel._complete_windows(19, data))))
        assert plan["topology"]["complete_windows"] == valid
        projection, solve = result["stages"][0]["kernels"][:2]
        species = 1 if g.ndim == 5 else g.shape[0]
        assert projection["flops"]["third difference"] == 8 * valid * species * nv * 3
        assert solve["tensor_flops"] > 0 and solve["extra_tensor_flops"] >= 0
        assert solve["writes"]["ol"] == projection["writes"]["hl"]
        assert solve["reads"]["hl"] <= projection["writes"]["hl"]
        assert (plan["solve"]["variant"] == "dmma_split") == (nv == 32)
        assert "ol" not in result["stages"][0]["fused_inputs"]
        if nv == 32:
            device = replace(PEAKS["h200"], sm=86, shared_sm=100 * 1024, shared_block=48 * 1024)
            uncached = analyze(g.shape, params, pre, device)
            assert uncached["manifest"]["solve"]["variant"] == "scalar"
            scalar = uncached["stages"][0]["kernels"][1]
            partial = 2 * solve["reads"]["hl"] * ((plan["poles"] - 1) // 16)
            assert scalar["extra_reads"]["partial_sums"] == partial
            assert scalar["extra_writes"]["partial_sums"] == partial
    else:
        assert "project" not in plan
        assert "curvature lift" in sweeps[0]["flops"]
