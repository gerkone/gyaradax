"""Read profiler exports without importing CUDA or starting a device.

NCU durations describe profiled launches (possibly replayed). Never substitute
them for baseline timings. Occupancy is a fraction. Missing counters are None.
"""

import csv
import math
import sqlite3
from contextlib import closing
from pathlib import Path

_TIME_NS = {
    "ns": 1,
    "nsecond": 1,
    "us": 1e3,
    "usecond": 1e3,
    "ms": 1e6,
    "msecond": 1e6,
    "s": 1e9,
    "second": 1e9,
}
_PREFIX = {"": 1, "k": 1e3, "m": 1e6, "g": 1e9, "t": 1e12}


def _scale(unit, kind):
    unit = unit.lower().replace("μ", "u").replace("µ", "u").replace(" ", "")
    if not unit:
        return 0.01 if kind == "percent" else 1
    if kind == "time":
        return _TIME_NS.get(unit if unit in _TIME_NS else unit.removesuffix("s"))
    if kind == "percent":
        return 0.01 if unit in ("%", "percent") else None
    if kind == "register":
        return 1 if unit in ("register/thread", "registers/thread", "register") else None
    if kind == "byte":
        unit = unit.removesuffix("/block")
    unit = unit.removesuffix("s")
    if kind == "byte" and unit.endswith("b"):
        if unit in ("kib", "mib", "gib"):
            return {"kib": 1024, "mib": 1024**2, "gib": 1024**3}[unit]
        kind = "b"
    return _PREFIX.get(unit.removesuffix(kind)) if unit.endswith(kind) else None


def _launch(fields, units, path, line):
    sources = {}

    def counter(key, kind):
        unit = units.get(key, "")
        raw = fields.get(key, "")
        if not raw:
            return None
        sources[key] = {"value": raw, "unit": unit}
        scale = _scale(unit, kind)
        if scale is None:
            return None
        try:
            value = float(raw.replace(",", "")) * scale
        except ValueError:
            return None
        return value if math.isfinite(value) and value >= 0 else None

    def traffic(prefix):
        for kind, size in (("byte", 1), ("sector", 32)):
            base = f"{prefix}{kind}s"
            total = counter(f"{base}.sum", kind)
            if total is not None:
                return total * size
            op = "_op" if prefix == "lts__t_" else ""
            read = counter(f"{base}{op}_read.sum", kind)
            write = counter(f"{base}{op}_write.sum", kind)
            if read is not None and write is not None:
                return (read + write) * size
        return None

    flops = None
    for scope in ("smsp", "sm"):
        add, mul, fma = (
            counter(f"{scope}__sass_thread_inst_executed_op_d{op}_pred_on.sum", "inst")
            for op in ("add", "mul", "fma")
        )
        if None not in (add, mul, fma):
            flops = add + mul + 2 * fma
            break

    return {
        "source": "ncu",
        "path": str(path),
        "line": line,
        "launch_id": fields.get("ID"),
        "process_id": fields.get("Process ID"),
        "device": fields.get("Device"),
        "device_name": fields.get("device__attribute_display_name"),
        "context": fields.get("Context"),
        "stream": fields.get("Stream"),
        "name": fields["Kernel Name"],
        "block": fields.get("Block Size"),
        "grid": fields.get("Grid Size"),
        "duration_ns": counter("gpu__time_duration.sum", "time"),
        "timing_source": "ncu_replay",
        "dram_bytes": traffic("dram__"),
        "l2_bytes": traffic("lts__t_"),
        "fp64_flops": flops,
        "registers": counter("launch__registers_per_thread", "register"),
        "static_shared_bytes": counter("launch__shared_mem_per_block_static", "byte"),
        "dynamic_shared_bytes": counter("launch__shared_mem_per_block_dynamic", "byte"),
        "occupancy": counter("sm__warps_active.avg.pct_of_peak_sustained_active", "percent"),
        "metrics": sources,
    }


def read_ncu(path):
    """Read wide ncu --page raw --csv exports, including concatenated reports."""
    launches = []
    header = None
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        for row in reader:
            if not row or row[0].startswith("=="):
                continue
            row = [value.strip() for value in row]
            if "Kernel Name" in row:
                if "Metric Name" in row:
                    raise ValueError(f"{path}: export NCU with --page raw --csv")
                header = row
                units = {}
                continue
            if header is None:
                continue
            fields = dict(zip(header, row))
            if not fields.get("Kernel Name"):
                if not fields.get("ID"):
                    units = fields
                continue
            launches.append(_launch(fields, units, path, reader.line_num))
    if header is None:
        raise ValueError(f"{path}: no NCU raw CSV header")
    return launches


def read_nsys(path):
    """Read individual CUDA kernel activities in start order from an NSYS export."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL"):
            if table in tables:
                break
        else:
            raise ValueError(f"{path}: no NSYS CUDA kernel activity table")
        columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        names = [
            col for col in ("demangledName", "shortName", "mangledName", "name") if col in columns
        ]
        if not names or not {"start", "end"} <= columns:
            raise ValueError(f"{path}: incomplete NSYS kernel schema")
        strings = {}
        if "StringIds" in tables:
            strings = dict(db.execute("SELECT id, value FROM StringIds"))
        launches = []
        for record in db.execute(f"SELECT * FROM {table} ORDER BY start"):
            row = dict(record)
            for key in names:
                value = row[key]
                name = value if isinstance(value, str) else strings.get(value)
                if name:
                    break
            start, end = row["start"], row["end"]
            duration = end - start if None not in (start, end) and end >= start else None
            launches.append(
                {
                    "source": "nsys",
                    "path": str(path),
                    "table": table,
                    "name": name,
                    "start_ns": start,
                    "duration_ns": duration,
                    "timing_source": "nsys_activity",
                    "correlation_id": row.get("correlationId"),
                    "global_pid": row.get("globalPid"),
                    "device": row.get("deviceId"),
                    "context": row.get("contextId"),
                    "stream": row.get("streamId"),
                    "registers": row.get("registersPerThread"),
                    "static_shared_bytes": row.get("staticSharedMemory"),
                    "dynamic_shared_bytes": row.get("dynamicSharedMemory"),
                    "block": [row.get("block" + axis) for axis in "XYZ"],
                    "grid": [row.get("grid" + axis) for axis in "XYZ"],
                }
            )
    return launches
