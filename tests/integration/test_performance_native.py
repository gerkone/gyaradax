"""Offline checks for the native RK kernel schedules and logical access counts."""

import json
from dataclasses import replace
from math import prod
from types import SimpleNamespace as NS

import numpy as np
import pytest

from gyaradax.geometry.topology import _build_parallel_shift_maps, _build_pos_par_grid_classes
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.performance.model import PEAKS, stage
from gyaradax.performance.native import native_plan
from gyaradax.performance.study import analyze
from tests.support.cases import noisy_case


def _case(shape, *, general=False, conserve=False, linked=True):
    ns, nx, ny = shape[-3:]
    plus = np.full((nx, ny), -1)
    minus = plus.copy()
    plus[:, 0] = minus[:, 0] = np.arange(nx)
    if linked:
        plus[:-1, 1:] = np.arange(1, nx)[:, None]
        minus[1:, 1:] = np.arange(nx - 1)[:, None]
    s, kx, valid = _build_parallel_shift_maps(plus, minus, 0, ns)
    classes = _build_pos_par_grid_classes(plus, minus, ns) + 2
    native = NS(
        valid_shift=valid,
        s_shift=s,
        kx_shift=kx,
        par_stencil_class=classes,
        streaming=NS(s_upar_tab=np.empty((5, 9)), projection=1 if general else None),
    )
    params = NS(
        physics=NS(
            adiabatic_electrons=False,
            non_linear=False,
            collisions=True,
            coll_mom_conservation=conserve,
            coll_ene_conservation=False,
            nlapar=general,
            nlbpar=general,
        ),
        execution=NS(fused_linear=True, linear_arith="fp64", n_gpus_sp=1, n_gpus_vp=1, n_gpus_mu=1),
    )
    pre = NS(
        native=native,
        sbp=None,
        fields=NS(phi_weight=1, bpar_weight=1),
        collisions=NS(mom_factor=1, self_stencil=1, self_groups=1),
    )
    return native_plan(shape, params, pre, PEAKS["h100"])


@pytest.mark.parametrize("general", [True, False])
def test_open_and_linked_parallel_addresses(general):
    shape = (2, 9, 3, 8, 3, 2)
    sp, nv, mu, ns, nx, ny = shape
    x = ns * nx * ny
    manifest, work, _ = _case(shape, general=general)
    boundary = manifest["topology"]
    assert boundary["open"] == 6
    assert boundary["cross_kx"] == 12
    assert boundary["wrapped_same_kx"] == 18
    assert boundary["same_kx"] + boundary["cross_kx"] == 5 * x - 6
    rhs = work[-1]
    assert rhs.reads["packed_maps"] == 8 * (6 * nx * ny if general else 5 * x)
    assert rhs.flops["streaming"] == 4 * (5 * x - 6) * sp * nv * mu
    assert rhs.writes == {"acc_out": 16 * prod(shape), "stage_out": 16 * prod(shape)}
    assert rhs.flops["RK updates"] == 8 * prod(shape)
    opened, other, _ = _case(shape, general=general, linked=False)
    assert opened["topology"]["open"] == 18
    assert opened["cross_kx_loads"] == 0
    assert rhs.extra_reads["g"] - other[-1].extra_reads["g"] == 16 * 12 * sp * nv * mu
    assert rhs.shared_bytes == other[-1].shared_bytes
    result = stage(work, PEAKS["h100"])
    json.dumps([manifest, result])
    assert result["fused_outputs"] == rhs.writes
    if general:
        assert work[0].name == "field_moments_kernel (apar)"
        assert work[2].reads["apar"] == 16 * x
        assert "f" not in work[4].writes
        assert rhs.reads["g"] == 16 * prod(shape)
        assert work[5].writes["dproj_m0"] == rhs.reads["dproj_m0"] == 16 * sp * x
        assert rhs.extra_reads["dproj_e0"] == 8 * manifest["cross_kx_loads"]


@pytest.mark.parametrize("nv,mu", [(1, 1), (2, 3), (9, 2), (17, 4), (32, 1)])
@pytest.mark.parametrize("general", [True, False])
def test_velocity_collision_windows(nv, mu, general):
    shape = (1, nv, mu, 4, 1, 1)
    manifest, work, _ = _case(shape, general=general)
    rhs = work[-1]
    chunk = manifest["schedule"]["velocity_chunk"]
    planes = sum(
        0 <= v < nv
        for start in range(0, nv, chunk)
        for v in range(start - 2, min(start + chunk, nv) + 2)
    )
    sides = sum(
        0 <= v + dv < nv and 0 <= m + dm < mu
        for v in range(nv)
        for m in range(mu)
        for dv in (-1, 0, 1)
        for dm in (-1, 1)
    )
    assert manifest["velocity_samples_per_column"] == planes
    assert manifest["collision_side_loads"] == 4 * sides
    assert rhs.reads["g"] + rhs.extra_reads.get("g", 0) == 16 * 4 * (mu * planes + sides)
    assert rhs.reads["collision_stencil"] == 8 * 4 * (
        9 * nv * mu if general else 3 * nv * mu + sides
    )
    assert rhs.flops["collisions"] == 16 * (3 * nv - 2) * (3 * mu - 2) + 2 * prod(shape) * general


def test_padded_ky_and_separate_conserving_collisions():
    shape = (2, 9, 3, 16, 2, 33)
    manifest, work, _ = _case(shape, conserve=True)
    schedule = manifest["schedule"]
    assert schedule["ky_tiles"] == 2 and schedule["ky_width"] == 17
    assert schedule["velocity_chunk"] == 8 and schedule["final_chunk"] == 1
    assert schedule["shared_bytes"] == 6 * 16 * 17 * 16
    assert manifest["topology"]["padded_ky"] == 1
    assert manifest["collisions"] == "separate"
    assert [w.name for w in work[2:4]] == [
        "collision_rhs_kernel (collision)",
        "collision_rhs_kernel (self_collision)",
    ]
    assert work[2].reads["g"] + work[2].extra_reads["g"] == 16 * 2 * 13 * 7 * 16 * 2 * 33
    assert work[-1].reads["corrected_collision"] == 16 * prod(shape)
    assert work[-1].extra_flops["padded_local"] > 0
    assert "collision_stencil" not in work[-1].reads


def test_adiabatic_stage_from_solver():
    g, geometry, params, _ = noisy_case(
        "adiabatic/linear/itg_high_q.yaml",
        {"nvpar": 8, "nmu": 4, "ns": 8, "nkx": 1, "nky": 1},
        {"fused_linear": True, "disp_par_conserve": 0},
        parallel_closure="native",
    )
    pre = stage_coefficients(geometry, params)
    manifest, work, _ = native_plan(g.shape, params, pre, PEAKS["h100"])
    assert manifest["fields"] == "adiabatic"
    assert work[0].writes["phi"] == work[-1].reads["phi"] == 8 * 16
    assert work[-1].name == "linear_rhs_es_kernel"


def test_electromagnetic_solver_stage_and_scope():
    g, geometry, params, _ = noisy_case(
        "kinetic/nonlinear/benchmark.yaml",
        {"nvpar": 8, "nmu": 4, "ns": 8, "nkx": 7, "nky": 3},
        {
            "non_linear": False,
            "fused_linear": True,
            "nlapar": True,
            "nlbpar": True,
            "beta": 0.01,
            "disp_par_conserve": 2,
        },
        backend="cuda",
        parallel_closure="native",
        mixed_precision=False,
    )
    pre = stage_coefficients(geometry, params)
    manifest, work, _ = native_plan(g.shape, params, pre, PEAKS["h100"])
    assert manifest["schedule"]["projection_launches"] == g.shape[0]
    assert manifest["projection"] and manifest["apar"] and manifest["bpar"]
    assert work[-1].reads["g"] == g.nbytes
    assert all("f" not in item.writes for item in work)
    assert work[-1].name == "linear_rhs_fused_kernel"
    study = analyze(g.shape, params, pre, PEAKS["h100"])
    json.dumps(study)
    search = study["composition"]
    assert search["face_fusion"] is None
    assert search["fixed_ns"] + search["current_ns"] == pytest.approx(study["rk4"]["schedule_ns"])
    for row in search["candidates"]:
        if row["groups"][-1] == ["RK"]:
            first = row["stages"][0]["launches"]
            assert first[-1]["reads"]["g"] == g.nbytes
            assert first[-2]["reads"]["g"] == g.nbytes
            assert first[-1]["reads"]["slope"] == first[-2]["writes"]["slope"] == g.nbytes
            assert "prev" not in row["stages"][-1]["launches"][-1]["reads"]
    stages = [row["kernels"][-1] for row in study["stages"]]
    assert "prev" not in stages[0]["reads"]
    assert stages[1]["reads"]["prev"] == g.nbytes
    assert stages[-1]["writes"] == {"acc_out": g.nbytes}
    for change in ({"non_linear": True}, {"fused_linear": False}, {"n_gpus_vp": 2}):
        with pytest.raises(ValueError, match="Native analysis requires"):
            native_plan(g.shape, replace(params, **change), pre, PEAKS["h100"])
