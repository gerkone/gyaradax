"""Accounting and profile matching on synthetic scopes with known costs."""

import json
from dataclasses import asdict, replace

import pytest

from gyaradax.performance.model import PEAKS, Work, estimate, stage
from gyaradax.performance.profile import read_trace, summarize
from gyaradax.performance.report import render


def _composition():
    sweep = {
        "operators": ["volume"],
        "threads": 128,
        "registers": 64,
        "dynamic_bytes": 0,
        "resident_blocks": 8,
        "occupancy": 0.5,
        "allocated_shared_bytes": 1024,
        "block_limits": {"registers": 8, "shared": 32},
        "register_headroom": 0,
        "next_block_register_cap": 56,
        "source": "schedule floor",
        "compiler": None,
    }
    candidate = {
        "name": "volume",
        "current": True,
        "resources": [sweep],
        "strips": 1,
        "requested_bytes": 4800,
        "schedule_ns": 10,
        "uncached_ns": 12,
    }
    return {
        "candidates": [candidate],
        "min_blocks": 1,
        "fixed_ns": 0,
        "exclude_spills": False,
        "face_fusion": None,
        "boundaries": {},
        "operators": [],
    }


def test_roof_units_reuse_and_reloads():
    device = replace(PEAKS["h200"], shared_gbs=200, l2_gbs=100)
    kernel = Work(
        "test",
        {"FMA": 34_000},
        {"x": 4000},
        {"y": 800},
        {"halo": 4800},
        shared_bytes=10_000,
        tensor_flops=67_000,
        extra_tensor_flops=67_000,
    )
    row = estimate(kernel, device)
    assert row["reuse"]["components_ns"] == {"fp64": 1, "tensor": 1, "hbm": 1}
    assert row["schedule"]["components_ns"] == {
        "fp64": 1,
        "tensor": 2,
        "hbm": 1,
        "l2": 96,
        "shared": 50,
    }
    assert row["uncached"]["components_ns"]["hbm"] == 2
    assert row["requested_bytes"] == 9600
    assert estimate(kernel, replace(device, tensor_tflops=None))["tensor_ceiling_missing"]
    with pytest.raises(ValueError):
        replace(kernel, extra_reads={"halo": -1})
    with pytest.raises(ValueError):
        replace(device, fp64_tflops=float("nan"))


def test_fusion_retains_live_inputs_and_final_outputs():
    launches = [
        Work("trace", {}, {"g": 12}, {"x": 5}),
        Work("lift", {}, {"x": 5, "g": 40}, {"a": 8}),
        Work("solve", {}, {"x": 5}, {"b": 12}),
    ]
    result = stage(launches, PEAKS["h200"])
    assert result["fused_inputs"] == {"g": 40}
    assert result["fused_outputs"] == {"a": 8, "b": 12}
    assert result["fused_ns"] == 60 / 4800


def test_traces_do_not_count_host_dispatch_or_replay(tmp_path):
    path = tmp_path / "trace.json"
    meta = {"pid": 7, "name": "process_name", "args": {"name": "/device:GPU:0"}}
    event = {
        "pid": 7,
        "name": "void sbp::sbp_volume<true>()",
        "dur": 4,
        "args": {
            "kernel_details": "regs:96 static_shared:16 dynamic_shared:512 grid:12,1,2 block:128,1,1 occ_pct:28.125"
        },
    }
    path.write_text(json.dumps({"traceEvents": [meta, {**event, "pid": 99}] + [event] * 4}))
    records = read_trace(path)
    device = PEAKS["h200"]
    model = stage([Work("sbp_volume", {"d": 20}, {"x": 4800}, {})], device)
    result = {
        "manifest": {"collisions": "fused"},
        "composition": _composition(),
        "stages": [model] * 4,
        "scheme": "upwind",
        "shape": [4, 8],
        "device": asdict(replace(device, name="<a>")),
        "apar": True,
        "bpar": True,
        "limitations": ["<script>"],
        "rk4": {k: 4 * model[k] for k in ("fused_ns", "reuse_ns", "schedule_ns", "uncached_ns")},
    }
    replay = {**records[0], "timing_source": "ncu_replay", "dram_bytes": 9600, "fp64_flops": 20}
    summarize(result, records, [replay] * 4)
    row = result["families"][0]
    (launch,) = row["observed_launches"]
    assert launch == {
        "grid": [12, 1, 2],
        "block": [128, 1, 1],
        "registers": 96,
        "static_shared_bytes": 16,
        "dynamic_shared_bytes": 512,
        "theoretical_occupancy": 0.28125,
    }
    assert row["activity_ns"] == 16000
    assert row["reuse_fraction"] == 4 / 16000
    assert row["dram_bytes_amplification"] == 2
    assert row["fp64_flops_amplification"] == 1
    assert "<script>" not in render(result)
    with pytest.raises(ValueError, match="whole RK4"):
        summarize(result, records[:-1])
    with pytest.raises(ValueError, match="Replay"):
        summarize(result, [replay] * 4)
    summarize(result, counters=[replay])
    assert "activity_ns" not in result["families"][0]
    assert "dram_bytes_amplification" not in result["families"][0]
    result["manifest"]["volume"] = {"grid": [12, 1, 2], "shared_bytes": 1024}
    with pytest.raises(ValueError, match="dynamic_shared_bytes mismatch"):
        summarize(result, records)
    with pytest.raises(ValueError, match="grid mismatch"):
        summarize(result, counters=[{**replay, "grid": "(12, 2, 1)"}])


@pytest.mark.parametrize("trials", [1, 4])
def test_sbp_profile_counts_measured_and_ordinary_sweeps(trials):
    device = PEAKS["h100"]
    model = stage([Work("sbp_volume", {"d": 20}, {"x": 4800}, {})], device)
    result = {
        "manifest": {"volume": {"block": [128, 1, 1], "shared_bytes": 512}},
        "composition": _composition(),
        "stages": [model] * 4,
        "device": asdict(device),
    }
    ordinary = {
        "name": "void sbp::sbp_volume<...>()",
        "block": [128, 1, 1],
        "dynamic_shared_bytes": 512,
        "duration_ns": 10,
        "path": "trace",
        "timing_source": "jax_activity",
    }
    measured = {
        **ordinary,
        "name": "void sbp::sbp_volume_measured<...>()",
        "block": [256, 1, 1],
        "dynamic_shared_bytes": 2048,
        "duration_ns": 30,
    }
    trial = [ordinary, ordinary, measured, ordinary]
    counters = [{**r, "timing_source": "ncu_replay"} for r in trial]
    summarize(result, trial * trials, counters)
    assert result["evidence"]["steps"] == trials
    (volume,) = result["families"]
    assert volume["activity_ns"] == 60
    assert volume["counter_samples"] == 4
    assert len(volume["observed_launches"]) == 2
    with pytest.raises(ValueError, match="whole RK4"):
        summarize(result, trial[1:] + trial[:1])
    # a rejected trial has no fourth stage
    summarize(result, trial[:3] + trial)
    assert result["evidence"]["steps"] == 2
    assert result["families"][0]["activity_ns"] == 55
    with pytest.raises(ValueError, match="block mismatch"):
        summarize(result, [{**ordinary, "block": [64, 1, 1]}, *trial[1:]])


def test_final_field_solve_separated_only_for_complete_native_steps():
    fields = Work("field_moments_kernel (phi)", {"F": 3}, {"g": 8}, {"p": 8})
    sweep = Work("linear_rhs_es_kernel", {"F": 1}, {"p": 8}, {"g_out": 8})
    result = {
        "composition": _composition(),
        "device": asdict(PEAKS["h100"]),
        "manifest": {"kernel": sweep.name, "fields": "moments"},
        "apar": False,
        "stages": [stage([fields, sweep], PEAKS["h100"])] * 4,
    }
    field = {
        "name": "field_moments_kernel",
        "duration_ns": 7,
        "path": "trace",
        "timing_source": "jax_activity",
    }
    records = [field, {**field, "name": sweep.name}] * 4
    final = {**field, "duration_ns": 50}
    summarize(result, (records + [final]) * 2)
    assert result["evidence"]["output_field_launches"] == [final, final]
    assert result["families"][0]["activity_ns"] == 28
    summarize(result, [final, *records])
    assert result["evidence"]["warnings"]
    assert not result["evidence"]["output_field_launches"]
