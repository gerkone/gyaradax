"""Cross-check CUDA host plans with direct enumeration of stencil support."""

import json
from math import ceil

import numpy as np
import pytest

from gyaradax.performance.schedule import sbp_manifest


def inputs(ns=47, nk=35, **changes):
    links = np.full((2, nk), -1)
    links[0, 3:-1] = np.arange(nk - 4)
    links[1, :-4] = np.arange(3, nk - 1)
    active = np.arange(nk) != nk - 1
    slots = np.full_like(links, -1)
    mask = (links < 0) & active
    slots[mask] = np.arange(mask.sum())
    correction_row = np.arange(ns)
    correction_row[[0, -1]] = [3, ns - 4]
    args = {
        "ns": ns,
        "na": 2,
        "nv": 32,
        "nm": 5,
        "links": links.ravel(),
        "face_slot": slots.ravel(),
        "correction_row": correction_row,
        "active": active,
        "rank": 2,
        "nf": 6,
        "face_rank": 2,
        "face_paired": True,
        "upwind": True,
        "collisions": True,
        "apar": True,
        "conserve": False,
        "paired": True,
        "ke": 2,
        "ko": 1,
        "poles": 7,
        "sm": 90,
        "shared_sm": 228 * 1024,
        "shared_block": 227 * 1024,
        "reserved": 1024,
        "native": False,
        "projected": False,
        "mode_taps": False,
    }
    return args | changes


def check_sweep(sweep, ns, links, internal, exterior):
    nk = links.shape[1]
    strips, rows = sweep["strips"], sweep["rows"]
    assert rows == ceil(ns / strips)
    counts = {
        "interior_loads": 0,
        "internal_halo_loads": 0,
        "linked_halo_loads": 0,
        "open_halo_slots": 0,
        "partial_tiles": 0,
    }
    for i in range(strips):
        start, stop = ceil(i * ns / strips), ceil((i + 1) * ns / strips)
        for k0 in range(0, nk, 16):
            width = min(nk - k0, 16)
            counts["partial_tiles"] += width * (stop - start) < 16 * rows
            counts["interior_loads"] += width * (stop - start)
            for k in range(k0, k0 + width):
                for side, boundary in enumerate((start == 0, stop == ns)):
                    if boundary:
                        key = "linked_halo_loads" if links[side, k] >= 0 else "open_halo_slots"
                        counts[key] += exterior[side]
                    else:
                        counts["internal_halo_loads"] += internal[side]
    assert {key: sweep[key] for key in counts} == counts


@pytest.mark.parametrize(
    "ns,nk,up", [(47, 35, True), (39, 32, True), (8, 17, False), (73, 21, False)]
)
def test_spatial_census(ns, nk, up):
    trace = 4
    args = inputs(ns, nk, upwind=up, apar=up, rank=2 if up else 0)
    result = sbp_manifest(**args)
    assert json.loads(json.dumps(result)) == result
    links = args["links"].reshape(2, nk)
    left, right = set(), set()
    for s in range(ns):
        for k in range(nk):
            if all(0 <= j < ns or links[int(j >= ns), k] >= 0 for j in range(s - 1, s + 3)):
                left.add(s * nk + k)
                right.add((s + 1) * nk + k if s + 1 < ns else links[1, k])
    complete = len(left)
    blocks = sum(len({j // 4 for j in direction}) for direction in (left, right))
    assert result["topology"] == {
        "open_faces": 8,
        "linked_faces": 2 * nk - 8,
        "synthesis_faces": 6,
        "complete_windows": complete,
        "incident_cells": len(left | right),
        "active_dmma_blocks": blocks if up else 0,
    }
    vol = result["volume"]
    check_sweep(vol, ns, links, (3, 3) if up else (2, 2), (trace, trace))
    assert vol["block"] == [16 * vol["rows"], 1, 1]
    assert vol["grid"] == [ceil(nk / 16) * 5, vol["strips"], 2]
    assert vol["active_samples"] == (nk - 1) * ns
    assert vol["correction_samples"] == 2 * nk
    assert vol["closure_samples"] == 2 * nk * trace
    assert vol["peer_samples"] == (2 * nk - 8) * trace
    assert vol["peer_taps"] == vol["peer_samples"] * trace
    assert vol["synthesis_samples"] == 6 * trace
    # ring, held fields and moments, then two staged records per row
    cells = 5 + 4 + (0 if vol["wide"] else 3)
    # the next samples of both magnetic moment neighbours, their fields and weights
    cells += 2 + 2 * up
    row = 256 * cells + 16 * (12 + 2 * (10 if up else 8) + trace + 6 + 2 * up) + 16
    skin = 256 + 2 * 16 if up else 0
    shared = vol["rows"] * row + 2 * trace * (2 * 256 + 128 + skin) + 32 + 16 * 32 + 2 * 64
    if not up:
        assert set(result) == {
            "topology",
            "volume",
            "volume_choices",
            "fields",
            "trace",
            "characteristics",
        }
        assert vol["correction_loads"] == 0
        assert vol["shared_bytes"] == shared
        return
    assert vol["shared_bytes"] == shared + 2 * (vol["rows"] + 3) * 256
    assert vol["correction_loads"] == ns * nk + 3 * (vol["strips"] * nk - 4)
    proj = result["project"]
    check_sweep(proj, ns, links, (1, 2), (1, 2))
    assert proj["complete_windows"] == complete
    assert proj["grid"] == [32, ceil(nk / 16), 2 * proj["strips"]]
    assert proj["block"] == [16, proj["rows"], 1]
    assert proj["shared_bytes"] == 2 * (proj["rows"] + 3) * 16 * 16


@pytest.mark.parametrize(
    "changes,variant,shared",
    [
        ({}, "dmma_split", 15872),
        ({"rank": 1, "ke": 1, "ko": 0}, "dmma_register", 13824),
        ({"nv": 33}, "dmma", 47616),
        ({"sm": 80}, "scalar_cached", 90112),
        ({"sm": 80, "shared_block": 65536}, "scalar", 24576),
        ({"nv": 129, "paired": False}, "scalar", 24576),
    ],
)
def test_solve_selection(changes, variant, shared):
    plan = sbp_manifest(**inputs(**changes))["solve"]
    assert plan["variant"] == variant
    assert plan["shared_bytes"] == shared
    dmma = variant.startswith("dmma")
    assert plan["block"] == ([32, 1, 1] if dmma else [8, 16, 1])
    assert plan["grid"] == [
        ceil(47 * 35 / (4 if dmma else 8)),
        2 if variant == "dmma_split" else 1,
        1,
    ]


def test_invalid_inputs():
    with pytest.raises(ValueError, match="active mask"):
        sbp_manifest(**inputs(active=[-1] * 35))
    with pytest.raises(ValueError, match="topology"):
        sbp_manifest(**inputs(links=[35] * 70))
    with pytest.raises(ValueError, match="budget"):
        sbp_manifest(**inputs(shared_sm=1024))
    with pytest.raises(ValueError, match="basis"):
        sbp_manifest(**inputs(rank=2, ke=1))


def test_wide_schedule_keeps_moments_in_registers():
    choices = sbp_manifest(**inputs(ns=12, collisions=False))["volume_choices"]
    compact, wide = (tile for tile in choices if tile["moments"])
    assert wide["wide"] and not compact["wide"]
    assert wide["rows"] == compact["rows"] == 12
    assert wide["shared_bytes"] == compact["shared_bytes"] - 3 * 12 * 256


def test_face_launches():
    plan = sbp_manifest(**inputs())
    assert plan["trace"]["grid"] == [32, 1, 4]
    assert plan["trace"]["passes"] == 1
    assert plan["characteristics"]["grid"] == [6, 1, 1]
    assert plan["characteristics"]["block"] == [64, 1, 1]
    plan = sbp_manifest(**inputs(face_rank=3, face_paired=False))
    assert plan["trace"]["passes"] == 3
    assert plan["trace"]["grid"] == [1, 6, 64]
    assert plan["characteristics"]["chunks"] == 2
    assert "trace" not in sbp_manifest(**inputs(nf=0, face_rank=0))


@pytest.mark.parametrize("ns,shared_sm", [(18, 228 * 1024), (12, 100 * 1024)])
def test_volume_choices_use_runtime_moment_storage(ns, shared_sm):
    """The small device holds one wide block of this field line."""
    plan = sbp_manifest(**inputs(ns=ns, shared_sm=shared_sm, shared_block=shared_sm - 1024))
    assert len(plan["volume_choices"]) == 8
    for tile in plan["volume_choices"]:
        assert tile["moments"] in (0, 3)
        # the planner falls back to one resident wide block, so every wide choice is valid
        assert "rejected" not in tile or not tile["wide"]
        assert "rejected" in tile or tile["rows"] <= tile["capacity"]


def test_stored_moments_select_schedule():
    for conserve in (False, True):
        plan = sbp_manifest(**inputs(ns=16, upwind=False, rank=0, apar=False, conserve=conserve))
        assert plan["volume"]["wide"] == conserve


def test_wide_schedule_saves_strips():
    plan = sbp_manifest(**inputs(ns=18, rank=1, ke=1, collisions=False))
    assert plan["volume"]["wide"] and plan["volume"]["strips"] == 1
    compact, wide = (tile for tile in plan["volume_choices"] if tile["moments"])
    assert compact["strips"] == 2
    assert (compact["register_floor"], compact["launch_bound_blocks"]) == (72, 3)
    assert (wide["register_floor"], wide["launch_bound_blocks"]) == (96, 2)
    short = sbp_manifest(**inputs(ns=16, rank=1, ke=1, collisions=False))
    assert not short["volume"]["wide"]


def test_sm103_launch_bounds_share_tile_capacity():
    hopper = sbp_manifest(**inputs(sm=90))["volume_choices"]
    blackwell = sbp_manifest(**inputs(sm=103))["volume_choices"]
    for h, b in zip(hopper, blackwell, strict=True):
        assert b["launch_bound_blocks"] == h["launch_bound_blocks"] - int(h["collisions"])
        assert b["capacity"] == h["capacity"]


@pytest.mark.parametrize("mode_taps", [False, True])
def test_projected_sweep_schedules(mode_taps):
    args = inputs(upwind=False, rank=0, projected=True, mode_taps=mode_taps, conserve=True)
    plan = sbp_manifest(**args)
    for tile in plan["volume_choices"]:
        assert tile["moments"] in (0, 5 if tile["collisions"] else 3)
        blocks = tile["schedule_blocks"]
        assert blocks == (2 if tile["wide"] else 3)
        expected = 1 if tile["collisions"] else blocks - 1
        assert tile["launch_bound_blocks"] == (expected if mode_taps else blocks)
