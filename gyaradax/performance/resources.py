"""Per-SM residency from CUDA's host calculator and specialization-specific ptxas data."""

import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .schedule import executable


@dataclass(frozen=True)
class Allocation:
    """A live range in a repeating loop, including both endpoints.

    Registers are 32-bit words per thread. Shared storage is bytes per block.
    Ranges spanning a back edge must cover the entire loop.
    """

    name: str
    first: int
    last: int
    registers: int = 0
    shared: int = 0


def live_peak(ranges):
    """Peak simultaneous storage, assuming reuse between disjoint ranges."""
    if any(v.first > v.last or min(v.registers, v.shared) < 0 for v in ranges):
        raise ValueError("Invalid live range")
    peaks = {}
    for key in ("registers", "shared"):
        points = {v.first for v in ranges}
        peaks[key] = max(
            (
                sum(getattr(v, key) for v in ranges if v.first <= point <= v.last)
                for point in points
            ),
            default=0,
        )
    return peaks


def occupancy(device, launches):
    """Evaluate (threads, registers/thread, dynamic bytes, static bytes) in one host call."""
    if not launches:
        return []
    max_threads = device.threads_sm or (1536 if device.sm in (86, 87, 89, 120, 121) else 2048)
    rows = [(device.sm, device.shared_sm, device.shared_block, device.reserved, max_threads)]
    for threads, regs, dynamic, static in launches:
        if not (1 <= threads <= 1024 and 0 <= regs <= 255 and min(dynamic, static) >= 0):
            raise ValueError("Invalid block size, register count or shared storage")
        rows.append((threads, regs, dynamic, static))
    result = subprocess.run(
        [executable("occupancy")],
        text=True,
        check=False,
        capture_output=True,
        input="\n".join(" ".join(map(str, row)) for row in rows),
    )
    if result.returncode:
        raise ValueError(result.stderr or "Could not evaluate occupancy")
    reports = []
    for line, (threads, regs, dynamic, static) in zip(
        result.stdout.splitlines(), launches, strict=True
    ):
        n, reg, shared, warps, blocks, alloc_reg, alloc_smem, cap, next_cap = map(int, line.split())
        limits = {"registers": reg, "shared": shared, "warps": warps, "blocks": blocks}
        reports.append(
            {
                "threads": threads,
                "registers": regs,
                "dynamic_bytes": dynamic,
                "static_bytes": static,
                "resident_blocks": n,
                "resident_warps": n * math.ceil(threads / 32),
                "occupancy": n * math.ceil(threads / 32) * 32 / max_threads,
                "thread_fraction": n * threads / max_threads,
                "block_limits": limits,
                "limiting": [k for k, v in limits.items() if v == n],
                "allocated_registers": alloc_reg,
                "allocated_shared_bytes": alloc_smem,
                "register_cap": cap,
                "next_block_register_cap": next_cap,
                "register_headroom": cap - regs,
            }
        )
    return reports


def read_ptxas(path, sm):
    """Index complete verbose ptxas records for one architecture, ignoring interleaved fragments."""
    text = Path(path).read_text(errors="replace")
    matches = re.findall(
        r"Compiling entry function '([^']+)' for 'sm_" + str(sm) + r"'\s*\n"
        r"[^\n]*Function properties for \1\s*\n"
        r"\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s*\n"
        r"[^\n]*Used (\d+) registers([^\n]*)",
        text,
    )
    if not matches:
        raise ValueError(f"No complete verbose ptxas entries for SM{sm} in {path}")
    names = subprocess.check_output(
        ["c++filt", "-p"], text=True, input="".join(row[0] + "\n" for row in matches)
    ).splitlines()
    records = {}
    for name, (_, stack, stores, loads, regs, tail) in zip(names, matches, strict=True):
        static = re.search(r"(\d+) bytes smem", tail)
        record = {
            "symbol": name,
            "registers": int(regs),
            "static_bytes": int(static[1]) if static else 0,
            "stack_bytes": int(stack),
            "spill_store_bytes": int(stores),
            "spill_load_bytes": int(loads),
        }
        if name in records and records[name] != record:
            raise ValueError(f"Conflicting ptxas records for {name}")
        records[name] = record
    return records


def specialization(manifest, tile, apar, bpar, rk, collisions):
    """Match the complete template axes relevant to each production sweep."""

    def fields(*args):
        return ", ".join(str(a).lower() for a in args)

    if "volume" in manifest:
        conserve = collisions and manifest["conserve"]
        terms = fields(manifest["rank"], apar, rk, collisions, conserve, False)
        prefix = f"sbp::sbp_volume<stencil::VolumeTerms{{{terms}}}, "
        suffix = (
            f">, {tile['register_floor']}, {tile['launch_bound_blocks']}, stencil::SmResources> >"
        )
    elif manifest["kernel"] == "linear_rhs_es_kernel":
        args = fields(
            False,
            collisions,
            rk,
            False,
            tile["velocity_chunk"],
            tile["launch_bound_blocks"] == 1,
        )
        prefix = f"electrostatic::linear_rhs_es_kernel<electrostatic::Electrostatic<{args}>, "
        suffix = ">"
    elif rk:
        terms = fields(manifest["projection"], rk, collisions)
        policy = (
            "StageColumns"
            if tile["launch_bound_blocks"] == 2
            else "ParallelColumns<unsigned long, 1>"
        )
        prefix = (
            f"native::linear_rhs_fused_kernel<stencil::ParallelTerms{{stencil::Fields{{{fields(apar, bpar)}}}, "
            f"{terms}}}, stencil::{policy}, "
        )
        suffix = fields(False, tile["ky_tiles"] > 1) + ">"
    else:
        return None
    return prefix, suffix
