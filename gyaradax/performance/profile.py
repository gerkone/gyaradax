"""Match profiler evidence to entire RK4 steps at CUDA kernel-family granularity."""

import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .composition import attach_observations
from .model import Device


def read_trace(path):
    """Read GPU events from a JAX Chrome trace, excluding host-side dispatch events."""
    with (gzip.open if Path(path).suffix == ".gz" else open)(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    devices = {
        e["pid"]
        for e in events
        if e.get("name") == "process_name" and e["args"]["name"].startswith("/device:GPU:")
    }
    if len(devices) != 1:
        raise ValueError("Expected a single GPU process in the JAX trace")
    records = []
    for event in events:
        if event.get("pid") not in devices or "dur" not in event:
            continue
        row = {
            "name": event["name"],
            "duration_ns": 1000 * event["dur"],
            "start_ns": 1000 * event.get("ts", 0),
            "source": "jax",
            "timing_source": "jax_activity",
            "path": str(path),
        }
        details = dict(
            re.findall(r"(\w+):([\d.,]+)", event.get("args", {}).get("kernel_details", ""))
        )
        for key in ("grid", "block"):
            if key in details:
                row[key] = list(map(int, details[key].split(",")))
        for key, label in (
            ("regs", "registers"),
            ("static_shared", "static_shared_bytes"),
            ("dynamic_shared", "dynamic_shared_bytes"),
        ):
            if key in details:
                row[label] = int(details[key])
        if "occ_pct" in details:
            row["theoretical_occupancy"] = float(details["occ_pct"]) / 100
        records.append(row)
    return sorted(records, key=lambda row: row["start_ns"])


_SBP_PLANS = {
    "sbp_fields": "fields",
    "sbp_trace": "trace",
    "sbp_characteristics": "characteristics",
    "sbp_volume": "volume",
    "sbp_upwind_project": "project",
    "sbp_upwind_zolotarev": "solve",
    "sbp_upwind_zolotarev_dmma": "solve",
}

_MEASURED_VOLUME = re.compile(r"\bsbp_volume_measured\b")
# the third sweep is measured, and a rejected trial ends there
_MEASURED_TRIALS = re.compile(r"(?:ssms?)+")


def _resources(records):
    variants = []
    for record in records:
        values = {
            key: record[key]
            for key in (
                "grid",
                "block",
                "registers",
                "static_shared_bytes",
                "dynamic_shared_bytes",
                "theoretical_occupancy",
            )
            if record.get(key) is not None
        }
        if values and values not in variants:
            variants.append(values)
    return variants


def _check_geometry(name, manifest, variants):
    key = "schedule" if name == manifest.get("kernel") else _SBP_PLANS.get(name)
    plan = manifest.get(key, {})
    for launch in variants:
        for attr in ("grid", "block", "dynamic_shared_bytes"):
            expected = plan.get("shared_bytes" if attr == "dynamic_shared_bytes" else attr)
            actual = launch.get(attr)
            if actual is None or expected is None:
                continue
            if isinstance(actual, str):
                actual = [int(value) for value in re.findall(r"\d+", actual)]
                if len(actual) != 3:
                    continue
            if isinstance(actual, list) and None in actual:
                continue
            if expected != actual:
                raise ValueError(f"{name} {attr} mismatch, expected {expected}, observed {actual}")


def _plan_resources(name, manifest, records):
    """Only ordinary sweeps use the volume geometry in the fixed-step model."""
    if name == "sbp_volume":
        records = [r for r in records if not _MEASURED_VOLUME.search(r["name"])]
    variants = _resources(records)
    _check_geometry(name, manifest, variants)
    return variants


def _family(name):
    return name.split(" (")[0] if not name.startswith("JAX ") else name


def _final_moments(launches, activity, anchor, steps, stage_calls, final_calls):
    """Recognize _rk_step's output solve after every fourth native sweep.

    Scans may eliminate this solve. A partial capture or a different interleaving
    must still trigger the usual count warning instead of trimming blindly.
    """
    moments = activity["field_moments_kernel"]
    if len(moments) != (4 * stage_calls + final_calls) * steps:
        return []
    roles = {id(record): "sweep" for record in activity[anchor]}
    roles.update({id(record): "field" for record in moments})
    order = [roles[id(record)] for record in launches if id(record) in roles]
    sequence = (["field"] * stage_calls + ["sweep"]) * 4 + ["field"] * final_calls
    if order != sequence * steps:
        return []
    width = 4 * stage_calls + final_calls
    activity["field_moments_kernel"] = [
        r for i, r in enumerate(moments) if i % width < 4 * stage_calls
    ]
    return [r for i, r in enumerate(moments) if i % width >= 4 * stage_calls]


def summarize(result, launches=(), counters=()):
    """Combine only complete activity captures. Counter means remain per launch."""
    groups = defaultdict(list)
    for s in result["stages"]:
        for k in s["kernels"]:
            groups[_family(k["name"])].append(k)
    patterns = {
        name: re.compile(r"\b" + re.escape(name) + r"\b")
        for name in groups
        if not name.startswith("JAX ")
    }
    warnings = []

    def match(records):
        devices = {r["device"] for r in records if r.get("device") is not None}
        if len(devices) > 1:
            raise ValueError("Filter the profile to one GPU before analysis")
        matches = defaultdict(list)
        for record in records:
            symbol = record.get("name") or ""
            if "sbp_volume" in patterns and _MEASURED_VOLUME.search(symbol):
                matches["sbp_volume"].append(record)
                continue
            for name, pattern in patterns.items():
                if pattern.search(symbol):
                    matches[name].append(record)
                    break
        if records and not matches:
            raise ValueError("Profile contains no matching CUDA kernels")
        return matches

    activity, evidence = match(launches), match(counters)
    anchor = result["manifest"].get("kernel", "sbp_volume")
    count = len(activity[anchor])
    sweeps = "".join("m" if _MEASURED_VOLUME.search(r["name"]) else "s" for r in activity[anchor])
    adaptive = _MEASURED_TRIALS.fullmatch(sweeps) is not None
    if launches and not adaptive and (not count or count % 4 or "m" in sweeps):
        raise ValueError(f"Expected whole RK4 steps with four {anchor} launches each")
    if any(r["timing_source"] == "ncu_replay" for r in launches):
        raise ValueError("Replay timings cannot be used as activity durations")
    steps = sweeps.count("m") if adaptive else count // 4
    if adaptive:
        warnings.append(
            "Each RK4 trial counts as one step, including retries. "
            "The fixed-step model excludes fused measurement work."
        )
    final = []
    if steps and "field_moments_kernel" in groups and result["manifest"].get("fields") == "moments":
        calls = sum(k["launches"] for k in groups["field_moments_kernel"]) // 4
        final = _final_moments(launches, activity, anchor, steps, calls, 1 + result["apar"])
    rows = []
    observed = {}
    for name, kernels in groups.items():
        row = {
            "name": name,
            "reuse_ns": sum(k["reuse"]["ns"] for k in kernels),
            "schedule_ns": sum(k["schedule"]["ns"] for k in kernels),
            "useful_flops": sum(k["useful_flops"] for k in kernels),
            "unique_bytes": sum(k["unique_bytes"] for k in kernels),
            "requested_bytes": sum(k["requested_bytes"] for k in kernels),
        }
        calls = sum(k["launches"] for k in kernels)
        # every stage launches the same kernels, and a rejected trial has three stages
        expected = count * calls // 4
        if name in patterns:
            row["launches_per_step"] = calls
            variants = _resources(activity[name])
            if variants:
                row["observed_launches"] = variants
            observed[name] = _plan_resources(name, result["manifest"], activity[name])
        if name in patterns and launches:
            records = activity[name]
            if len(records) != expected or any(r["duration_ns"] is None for r in records):
                warnings.append(
                    f"{name} expected {expected} complete activity records, got {len(records)}"
                )
            else:
                ns = sum(r["duration_ns"] for r in records) / steps
                if ns > 0:
                    row.update(
                        activity_ns=ns,
                        reuse_fraction=row["reuse_ns"] / ns,
                        gap_ns=ns - row["reuse_ns"],
                    )
        if name in evidence:
            records = evidence[name]
            sampled = _plan_resources(name, result["manifest"], records)
            if not observed[name]:
                observed[name] = sampled
            row["counter_samples"] = len(records)
            for metric in ("dram_bytes", "l2_bytes", "fp64_flops", "registers", "occupancy"):
                values = [r[metric] for r in records if r.get(metric) is not None]
                if values:
                    row["mean_" + metric] = mean(values)
            if len(records) % calls == 0:
                for key, reference in (
                    ("dram_bytes", row["unique_bytes"]),
                    ("fp64_flops", sum(sum(k["flops"].values()) for k in kernels)),
                ):
                    if reference and all(r.get(key) is not None for r in records):
                        row[key + "_amplification"] = row["mean_" + key] * calls / reference
            else:
                warnings.append(f"{name} has a partial set of counters. Amplification omitted.")
        rows.append(row)
    attach_observations(result, observed, Device.from_dict(result["device"]), warnings)
    result["families"] = sorted(rows, key=lambda x: x.get("gap_ns", -float("inf")), reverse=True)
    result["evidence"] = {
        "steps": steps,
        "warnings": warnings,
        "activity_source": launches[0]["path"] if launches else None,
        "counters": list(counters),
        "output_field_launches": final,
    }
