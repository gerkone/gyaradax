"""Enumerate legal cuts of the linear update, keeping the other launches fixed.

Each cut materializes an actual producer result, with a matching read in the
consumer. All four stages use the same cuts and tile. Occupancy is a constraint,
never a multiplier on peak bandwidth or arithmetic throughput.
"""

import math
from dataclasses import asdict, dataclass, replace
from itertools import pairwise, product

from .model import Work, estimate
from .resources import Allocation, live_peak, occupancy, specialization


@dataclass(frozen=True)
class Operator:
    name: str
    domain: str
    input: str
    output: str
    support: str


def _operators(plan):
    sbp = "volume" in plan
    ops = []
    collision = plan["collisions"] == "fused"
    if collision:
        ops.append(
            Operator(
                "collision",
                "velocity column",
                "distribution",
                "collision_rhs",
                "v ±1 and μ ±1, clipped at both ends",
            )
        )
    ops.extend(
        [
            Operator(
                "volume",
                "strip" if sbp else "field line",
                "collision_rhs" if collision else "distribution",
                "slope",
                "spatial halos and peer rows" if sbp else "mapped spatial taps",
            ),
            Operator(
                "RK", "point", "slope", "next", "stage-dependent accumulator and initial state"
            ),
        ]
    )
    if sbp:
        ops.append(
            Operator(
                "moments",
                "velocity column",
                "next",
                "moments_out",
                "all velocities at fixed species, μ and spatial point",
            )
        )
    return ops


def _boundaries(plan):
    """Reasons direct concatenation would violate the current CTA ownership."""
    reasons = {}
    if "solve" in plan:
        reasons["projection → poles"] = (
            "Projection owns one species and velocity per block. The pole solve needs "
            "both incident windows across species and velocities, including linked peers."
        )
        reasons["poles → volume"] = (
            "Correction synthesis crosses pole blocks at strip and linked-mode boundaries."
        )
    if "trace" in plan:
        reasons["trace → characteristics"] = (
            "The dense face response reduces velocity and species across trace blocks."
        )
        reasons["characteristics → volume"] = (
            "A face response feeds multiple μ blocks and receiving rows."
        )
    if "volume" in plan:
        reasons["fields → volume"] = (
            "The field contraction and external surface maps must finish before the strip sweep."
        )
    elif plan["fields"] == "moments":
        reasons["field moments → volume"] = (
            "Partial velocity reductions and the field solve must finish before mapped taps."
        )
    if plan["collisions"] == "separate":
        reasons["collisions → volume"] = (
            "The volume sweep reads a separate collision RHS."
        )
    return reasons


def partitions(operators):
    """All contiguous partitions of the ordered, lane-local update chain."""
    for left, right in pairwise(operators):
        if left.output != right.input:
            raise ValueError(f"Disconnected operators {left.name} and {right.name}")
    for cuts in product((False, True), repeat=len(operators) - 1):
        groups = [[operators[0].name]]
        for cut, op in zip(cuts, operators[1:], strict=True):
            if cut:
                groups.append([])
            groups[-1].append(op.name)
        yield groups


def _collision(work, plan, n, nv, nm, skin):
    sbp = "volume" in plan
    neighbours = 2 * (nm - 1) * (n // nm)
    # the sweep stores the taps of the neighbouring magnetic moments only
    stencil = 72 * (work.reads["coeff"] // 48) if sbp else work.reads["collision_stencil"]
    reads = {"g": 16 * n, "collision_stencil": stencil}
    extra = {"g": 16 * neighbours, "collision_stencil": 72 * n - reads["collision_stencil"]}
    live = (3 * nv - 2) * (3 * nm - 2) * (n // (nv * nm))
    flops = {"collision contraction": 4 * live}
    repeated = {"collision zeros": 4 * (9 * n - live)}
    if skin and not sbp:
        for key in ("apar", "bessel", "g2f_vfac", "fmaxwl"):
            reads[key] = work.reads[key]
            extra[key] = (16 if key == "apar" else 8) * (n + neighbours) - reads[key]
        repeated["physical reconstruction"] = 7 * (n + neighbours)
    elif skin:
        reads.update({key: work.reads[key] for key in ("apar", "bessel", "vfac")})
        reads["maxwell"] = work.reads["coeff"] // 6
        for key in ("apar", "bessel", "vfac", "maxwell"):
            extra[key] = (16 if key == "apar" else 8) * (n + neighbours) - reads[key]
        repeated["physical reconstruction"] = 6 * (n + neighbours)
    writes = {"collision_rhs": 16 * n}
    if "conservation" in work.reads:
        for key in ("conservation", "conserved"):
            reads[key], extra[key] = work.reads[key], 32 * n - work.reads[key]
        # a separate reduction forms the moments before the rate is corrected
        reads["conserved_input"] = 16 * n
        writes["conserved_out"] = work.reads["conserved"]
        flops["conservation correction"] = work.flops["conservation correction"]
        flops["conserved moments"] = 8 * n
    return Work("collision", flops, reads, writes, extra, extra_flops=repeated)


def _detach_native(work, plan, n):
    base = replace(
        work,
        reads=work.reads.copy(),
        extra_reads=work.extra_reads.copy(),
        flops=work.flops.copy(),
        extra_flops=work.extra_flops.copy(),
    )
    side = plan["collision_side_loads"]
    base.extra_reads["g"] = base.extra_reads.get("g", 0) - 16 * side
    if plan["apar"] and side:
        for key in ("bessel", "g2f_vfac", "fmaxwl"):
            base.extra_reads[key] -= 8 * side
        base.extra_flops["g to f reloads and padding"] -= 7 * side
    del base.reads["collision_stencil"]
    base.extra_reads.pop("collision_stencil", None)
    del base.flops["collisions"]
    del base.extra_flops["collision zeros and padding"]
    base.reads["collision_rhs"] = 16 * n
    base.flops["add collisions"] = 2 * n
    return base


def _cut_update(work, number, plan, groups, n):
    """Move RK and/or reductions out of the volume without losing live outputs."""
    sweep = next(group for group in groups if "volume" in group)
    sbp = "volume" in plan
    split_rk = "RK" not in sweep
    split_moments = sbp and "moments" not in sweep
    base = replace(
        work,
        reads=work.reads.copy(),
        writes=work.writes.copy(),
        extra_reads=work.extra_reads.copy(),
        flops=work.flops.copy(),
    )
    if not (split_rk or split_moments):
        return [base]
    rk = Work("RK", {}, {}, {})
    moments = Work("moments", {}, {}, {})
    if split_moments:
        moments.writes["moments_out"] = base.writes.pop("moments_out")
        for key in ("outgoing moments", "speed moment weight", "ampere_scaling"):
            if key in base.flops:
                moments.flops[key] = base.flops.pop(key)
        for key in ("weight", "speed", "ampere_v", "ampere_gyro"):
            if key in base.reads:
                moments.reads[key] = base.reads.pop(key)
        moments.reads["adjoint_weight"] = base.reads["spatial"] // (10 if plan["rank"] else 8)
        moments.reads["links"] = base.reads["links"]
        moments.extra_reads["adjoint_weight"] = 8 * n - moments.reads["adjoint_weight"]
        for key in ("weight", "speed", "ampere_v"):
            if key in moments.reads:
                moments.extra_reads[key] = 8 * n - moments.reads[key]
    if split_rk:
        rk.flops["RK updates"] = base.flops.pop("RK updates")
        for key in ("prev", "acc", "rk_coef"):
            if key in base.reads:
                rk.reads[key] = base.reads.pop(key)
        if "rk_coef" in base.extra_reads:
            rk.extra_reads["rk_coef"] = base.extra_reads.pop("rk_coef")
        if number == 1:
            rk.reads["g"] = 16 * n
            base.extra_reads.pop("prev_alias")
            if not sbp:
                rk.extra_reads["acc_alias"] = 16 * n
                base.extra_reads.pop("acc_alias", None)
        if number == 2 and sbp:
            rk.reads["g"] = 16 * n
            base.extra_reads.pop("mixed half step", None)
        rk.writes.update(base.writes)
        base.writes.clear()
        base.writes["slope"] = rk.reads["slope"] = 16 * n
    launches = [base]
    if split_rk:
        launches.append(rk)
    if split_moments:
        if ["RK", "moments"] in groups:
            launches[-1] = replace(
                rk,
                name="RK + moments",
                reads=rk.reads | moments.reads,
                writes=rk.writes | moments.writes,
                flops=rk.flops | moments.flops,
                extra_reads=rk.extra_reads | moments.extra_reads,
            )
        else:
            moments.reads["stage_out" if number < 4 else "acc_out"] = 16 * n
            launches.append(moments)
    return launches


def _variants(plan, groups):
    sweep = next(g for g in groups if "volume" in g)
    if "volume" not in plan:
        yield plan["schedule"]
        return
    for tile in plan["volume_choices"]:
        if tile["collisions"] != ("collision" in sweep):
            continue
        if bool(tile["moments"]) == ("moments" in sweep):
            yield tile


def _resources(plan, tile, groups, compiler, apar, bpar):
    """Register floors for existing loops, explicit live payloads for new passes."""
    moments = plan.get("moments", 0)
    resources = []
    for group in groups:
        source = "live values"
        static = 0
        record = None
        threads = 128
        if "volume" in group:
            threads = math.prod(tile["block"])
            ranges = [
                Allocation("sweep budget", 0, 2, tile["register_floor"], tile["shared_bytes"])
            ]
            if plan.get("kernel") == "linear_rhs_fused_kernel":
                static = 24  # declared reciprocals, compiler may eliminate one
            source = "schedule floor"
            if (
                compiler
                and ("moments" in group or "RK" not in group or not moments)
                and not (
                    plan.get("kernel") == "linear_rhs_es_kernel"
                    and "RK" not in group
                    and plan["collisions"] != "off"
                    and "collision" not in group
                )
            ):
                signature = specialization(
                    plan, tile, apar, bpar, "RK" in group, "collision" in group
                )
                if signature:
                    matches = [
                        v
                        for k, v in compiler.items()
                        if k.startswith(signature[0]) and k.endswith(signature[1])
                    ]
                    if len(matches) == 1:
                        (record,) = matches
                        static = record["static_bytes"]
                        source = "ptxas"
        elif "collision" in group:
            ranges = [
                Allocation("three velocity windows", 0, 2, 9 * 4),
                Allocation("complex sum and real weight", 1, 1, 6),
            ]
            if apar and "volume" in plan:
                ranges.append(Allocation("physical reconstruction", 0, 0, 4 + 4 + 2))
        else:
            ranges = []
            if "RK" in group:
                ranges.append(Allocation("slope, input, output and scale", 0, 0, 14))
            if "moments" in group:
                ranges.extend(
                    [
                        Allocation("moment accumulators", 0, 1, 4 * moments),
                        Allocation("next value and weight", 1, 1, 6),
                    ]
                )
        peak = live_peak(ranges)
        resources.append(
            {
                "operators": group,
                "source": source,
                "live": [asdict(r) for r in ranges],
                "threads": threads,
                "dynamic_bytes": peak["shared"],
                "static_bytes": static,
                "registers": record["registers"] if record else peak["registers"],
                "compiler": record,
            }
        )
    return resources


def _cost(launches, device):
    rows = [estimate(w, device) for w in launches]
    return {
        "schedule_ns": sum(row["schedule"]["ns"] for row in rows),
        "uncached_ns": sum(row["uncached"]["ns"] for row in rows),
        **{
            key: sum(row[key] for row in rows)
            for key in ("unique_bytes", "requested_bytes", "scheduled_flops", "shared_bytes")
        },
        "launches": [
            {
                "name": r["name"],
                "reads": r["reads"],
                "writes": r["writes"],
                "limiting": r["schedule"]["limiting"],
                "schedule_ns": r["schedule"]["ns"],
                "requested_bytes": r["requested_bytes"],
                "shared_bytes": r["shared_bytes"],
            }
            for r in rows
        ],
    }


def _price(row, plan, tile, works, groups, device, sweep, shape, apar):
    n = math.prod(shape)
    nv, nm = shape[-5:-3]
    split = groups[0] == ["collision"]
    stages = []
    for number, stage in enumerate(works, 1):
        original = stage[-1]
        base = (
            sweep(tile, number)
            if sweep
            else _detach_native(original, plan, n)
            if split
            else original
        )
        launches = _cut_update(base, number, plan, groups, n)
        if split:
            launches.insert(0, _collision(original, plan, n, nv, nm, apar))
        stages.append(_cost(launches, device))
    row["stages"] = stages
    row.update({key: sum(stage[key] for stage in stages) for key in stages[0] if key != "launches"})
    columns = math.prod(tile["grid"]) // tile.get("velocity_chunks", 1)
    row["block_barriers"] = 4 * columns * nv
    row["halo_loads"] = (
        4
        * (tile.get("internal_halo_loads", 0) + tile.get("linked_halo_loads", 0))
        * (n // math.prod(shape[-3:]))
    )


def _face_candidate(plan, stage, device):
    """Retile trace and characteristics together, one block per physical face."""
    if "trace" not in plan:
        return None
    if not plan["dense_face_slots"]:
        return {"rejected": "A one-to-one mapping between slots and live open ends is required."}
    kernels = {w.name: w for w in stage}
    trace = kernels["sbp_trace"]
    response = kernels["sbp_characteristics"]
    nf = plan["topology"]["synthesis_faces"]
    threads = plan["characteristics"]["block"][0]
    paired = plan["face_paired"]
    chunks = plan["characteristics"]["chunks"]
    trace_bytes = trace.writes["trace_x"]
    reads = trace.reads.copy()
    del reads["face_slot"]
    reads.update(face_to_end=4 * nf, face_core=response.reads["face_core"])
    extra = trace.extra_reads.copy()
    del extra["face_slot"]
    extra["face_to_end"] = 4 * nf * (threads - 1)
    shared = response.shared_bytes + trace_bytes + chunks * response.reads["trace_x"]
    fused = Work(
        "one block per face",
        trace.flops | response.flops,
        reads,
        response.writes,
        extra,
        shared_bytes=shared,
        extra_flops=trace.extra_flops | response.extra_flops,
    )
    columns = plan["face_rank"] // plan["trace"]["passes"]
    allocations = [
        Allocation("shared trace", 0, 1, shared=trace_bytes // nf),
        Allocation(
            "trace, projection, physical value, potential, scalings",
            0,
            0,
            registers=4 * (columns + 3) + 6 + (10 if "apar" in reads else 0),
        ),
        Allocation(
            "matrix products and parity tile",
            1,
            1,
            registers=10 * (1 + paired),
            shared=16 * threads * (1 + paired),
        ),
    ]
    peak = live_peak(allocations)
    separate = _cost([trace, response], device)
    combined = _cost([fused], device)
    return {
        "grid": [nf, 1, 1],
        "threads": threads,
        "dynamic_bytes": peak["shared"],
        "live": [asdict(v) for v in allocations],
        "registers": peak["registers"],
        "separate_ns": 4 * separate["schedule_ns"],
        "combined_ns": 4 * combined["schedule_ns"],
        "saved_requests": 4 * (separate["requested_bytes"] - combined["requested_bytes"]),
        "shared_traffic_added": 4 * (shared - response.shared_bytes),
        "extra_block_barriers": 4 * nf,
        "stage": combined,
    }


def _price_faces(study, device, observed=()):
    face = study.get("face_fusion")
    if not face or "grid" not in face:
        return
    regs = max([face["registers"], *observed])
    face["source"] = (
        "max of observed component registers and live values" if observed else "live values"
    )
    query = (face["threads"], regs, face["dynamic_bytes"], 0)
    (face["resources"],) = occupancy(device, [query])


def select(composition):
    """Apply constraints and rank only the changed launches, keeping ties visible."""
    accepted = []
    for row in composition["candidates"]:
        if "resources" not in row:
            continue
        reasons = []
        for launch in row["resources"]:
            ops = " + ".join(launch["operators"])
            limits = launch.get("observed", launch)
            if limits["resident_blocks"] < composition["min_blocks"]:
                reasons.append(f"{ops} permits {limits['resident_blocks']} blocks/SM")
            if (
                launch["compiler"]
                and composition["exclude_spills"]
                and (
                    launch["compiler"]["spill_store_bytes"]
                    or launch["compiler"]["spill_load_bytes"]
                )
            ):
                reasons.append(f"{ops} has compiler-reported spills")
        row["rejected"] = reasons
        if not reasons:
            accepted.append(row)
    best = min((r["schedule_ns"] for r in accepted), default=None)
    composition["best_ns"] = best
    composition["best"] = [r["name"] for r in accepted if math.isclose(r["schedule_ns"], best)]
    face = composition.get("face_fusion")
    saving = 0
    if face and "resources" in face:
        face["rejected"] = (
            "Insufficient residency"
            if face["resources"]["resident_blocks"] < composition["min_blocks"]
            else None
        )
    if face and not face["rejected"]:
        saving = max(0, face["separate_ns"] - face["combined_ns"])
    composition["fuse_faces"] = bool(saving and accepted)
    composition["best_rk4_ns"] = best + composition["fixed_ns"] - saving if accepted else None


def explore(
    plan,
    works,
    device,
    shape,
    apar,
    bpar,
    *,
    sweep=None,
    compiler=None,
    min_blocks=1,
    exclude_spills=False,
):
    """Search the legal launch partitions around the volume update."""
    if min_blocks < 1:
        raise ValueError("Minimum resident blocks must be positive")
    operators = _operators(plan)
    candidates = []
    resources = []
    for groups in partitions(operators):
        for tile in _variants(plan, groups):
            label = " | ".join(" + ".join(group) for group in groups)
            if sweep:
                label += " · wide" if tile["wide"] else " · compact"
            current = (
                len(groups) == 1
                and (not sweep or tile["wide"] == plan["volume"]["wide"])
            )
            row = {"name": label, "current": current, "groups": groups}
            candidates.append(row)
            if "rejected" in tile:
                row["rejected"] = [tile["rejected"]]
                continue
            row["resources"] = _resources(plan, tile, groups, compiler, apar, bpar)
            resources.extend(row["resources"])
            row["launch_bound_threads"] = tile["launch_bound_threads"]
            row["launch_bound_blocks"] = tile["launch_bound_blocks"]
            row["grid"] = tile["grid"]
            row["strips"] = tile.get("strips")
            _price(row, plan, tile, works, groups, device, sweep, shape, apar)
    queries = [
        (r["threads"], r["registers"], r["dynamic_bytes"], r["static_bytes"]) for r in resources
    ]
    for r, report in zip(resources, occupancy(device, queries), strict=True):
        r.update(report)
    (current,) = (r for r in candidates if r["current"])
    fixed = sum(estimate(w, device)["schedule"]["ns"] for stage in works for w in stage[:-1])
    composition = {
        "operators": [asdict(op) for op in operators],
        "boundaries": _boundaries(plan),
        "candidates": candidates,
        "fixed_ns": fixed,
        "face_fusion": _face_candidate(plan, works[0], device),
        "current_ns": current["schedule_ns"],
        "min_blocks": min_blocks,
        "exclude_spills": exclude_spills,
    }
    _price_faces(composition, device)
    select(composition)
    return composition


def attach_observations(study, families, device, warnings):
    """Use the worst observed sweep variant only for the current launch."""
    composition = study["composition"]
    (current,) = (r for r in composition["candidates"] if r["current"])
    (launch,) = current["resources"]
    launch.pop("observed", None)
    anchor = study["manifest"].get("kernel", "sbp_volume")
    rows = families[anchor]
    face_regs = [
        int(r["registers"])
        for name in ("sbp_trace", "sbp_characteristics")
        for r in families.get(name, ())
        if r.get("registers") is not None
    ]
    _price_faces(composition, device, face_regs)
    if rows:
        queries = [
            (
                launch["threads"],
                int(r["registers"]),
                launch["dynamic_bytes"],
                int(r["static_shared_bytes"]),
            )
            for r in rows
            if r.get("registers") is not None and r.get("static_shared_bytes") is not None
        ]
        reports = occupancy(device, queries)
        if reports:
            observed = min(reports, key=lambda a: a["resident_blocks"])
            launch["observed"] = observed
            if launch["compiler"] and (observed["registers"], observed["static_bytes"]) != (
                launch["registers"],
                launch["static_bytes"],
            ):
                warnings.append(
                    "Compiler and runtime sweep resources disagree. Check the build and capture."
                )
            for record in rows:
                reported = record.get("theoretical_occupancy")
                if (
                    reported is not None
                    and len(reports) == 1
                    and min(abs(reported - observed[k]) for k in ("occupancy", "thread_fraction"))
                    > 0.001
                ):
                    warnings.append(
                        "Trace and calculated theoretical occupancy disagree. Check device limits."
                    )
                    break
    select(composition)
