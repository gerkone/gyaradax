"""Composition constraints with known register cliffs and exact compiler records."""

import pytest

from gyaradax.performance.composition import Operator, partitions, select
from gyaradax.performance.model import PEAKS
from gyaradax.performance.resources import (
    Allocation,
    live_peak,
    occupancy,
    read_ptxas,
    specialization,
)


def test_reuse_disjoint_scratch_and_keep_loop_carried_values_live():
    values = [
        Allocation("ring", 0, 3, 10, 1024),
        Allocation("temporary", 0, 1, 16, 512),
        Allocation("output", 2, 3, 20, 256),
    ]
    assert live_peak(values) == {"registers": 30, "shared": 1536}
    with pytest.raises(ValueError):
        live_peak([Allocation("invalid", 2, 1, 1)])


def test_hopper_residency_cliff_and_rounding():
    rows = occupancy(PEAKS["h200"], [(288, r, 57856, 0) for r in (96, 97, 72)])
    assert [r["resident_blocks"] for r in rows] == [2, 1, 3]
    assert rows[0]["occupancy"] == 0.28125
    assert rows[0]["block_limits"]["shared"] == 3
    assert rows[0]["register_headroom"] == 0
    assert rows[0]["next_block_register_cap"] == 72
    assert rows[1]["allocated_registers"] == 288 * 104
    assert rows[2]["limiting"] == ["registers", "shared"]
    (small,) = occupancy(PEAKS["h100"], [(33, 64, 130000, 16)])
    assert small["resident_warps"] == 2
    assert small["limiting"] == ["shared"]
    with pytest.raises(ValueError):
        occupancy(PEAKS["h100"], [(1056, 32, 0, 0)])


def test_chain_checks():
    ops = [
        Operator("volume", "strip", "g", "slope", "halo"),
        Operator("RK", "point", "slope", "next", "pointwise"),
    ]
    assert list(partitions(ops)) == [[["volume", "RK"]], [["volume"], ["RK"]]]
    with pytest.raises(ValueError, match="Disconnected"):
        list(partitions(ops[::-1]))


def test_ptxas_arch_and_template_match(tmp_path):
    path = tmp_path / "build.log"
    symbol = "_ZN3sbp10sbp_volumeIXtlN7stencil11VolumeTermsELi2ELb1ELb1ELb1ELb0ELb0ELb0ELb0ELb0EEENS1_8ScheduleINS_10VolumeTileIXtlS2_Li2ELb1ELb1ELb1ELb0ELb0ELb0ELb0ELb0EEELb1EEELi104ELi2ENS1_11SmResourcesEEEEEvNS_6VolumeIXT_EEE"
    path.write_text(
        "".join(
            f"ptxas info : Compiling entry function '{symbol}' for 'sm_{sm}'\n"
            f"ptxas info : Function properties for {symbol}\n"
            f"   32 bytes stack frame, 4 bytes spill stores, 8 bytes spill loads\n"
            f"ptxas info : Used {regs} registers, used 1 barriers, 16 bytes smem\n"
            for sm, regs in [(86, 92), (90, 96)]
        )
    )
    records = read_ptxas(path, 90)
    prefix, suffix = specialization(
        {"rank": 2, "conserve": False, "native": False, "projected": False, "mode_taps": False},
        {"schedule_blocks": 2, "register_floor": 104},
        True,
        True,
        True,
    )
    (name,) = records
    assert name.startswith(prefix) and name.endswith(suffix)
    assert records[name]["registers"] == 96
    assert records[name]["static_bytes"] == 16
    assert records[name]["spill_load_bytes"] == 8
    with pytest.raises(ValueError, match="SM80"):
        read_ptxas(path, 80)
    launch = {"compiler": records[name], "operators": ["volume"], "resident_blocks": 2}
    row = {"resources": [launch], "schedule_ns": 5, "name": "current"}
    result = {"candidates": [row], "exclude_spills": True, "min_blocks": 1, "fixed_ns": 3}
    select(result)
    assert result["best_rk4_ns"] is None
    assert "spill" in row["rejected"][0]
    result["exclude_spills"] = False
    select(result)
    assert result["best_rk4_ns"] == 8


def test_refilter_face_fusion_and_update_residency():
    launch = {"compiler": None, "operators": ["volume"], "resident_blocks": 2}
    result = {
        "candidates": [{"resources": [launch], "schedule_ns": 5, "name": "current"}],
        "fixed_ns": 3,
        "face_fusion": {
            "resources": {"resident_blocks": 1},
            "separate_ns": 2,
            "combined_ns": 1,
        },
    }
    for blocks, expected in [(1, 7), (2, 8), (3, None), (1, 7)]:
        result["min_blocks"] = blocks
        select(result)
        assert result["best_rk4_ns"] == expected
        assert result["fuse_faces"] is (blocks == 1)
