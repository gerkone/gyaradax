"""CUDA work of a stage at the operator boundaries of ``backends.cuda.sweep.volume``."""

from dataclasses import dataclass, replace

import numpy as np

from gyaradax.backends import _sbp
from gyaradax.backends._sbp import CLOSURE_ROWS
from gyaradax.backends.cuda import native
from gyaradax.backends.cuda.dispatch import volume_collisions
from gyaradax.backends.planning import CollisionStrategy
from gyaradax.core.config import SBPDamping

from .model import Work
from .schedule import sbp_manifest


@dataclass(frozen=True)
class _Grid:
    na: int
    nv: int
    nm: int
    ns: int
    nk: int
    skin: bool
    magnetic: bool
    moments: int
    collision: CollisionStrategy
    conserve: bool
    native: bool
    projected: bool

    @property
    def spatial(self):
        return self.ns * self.nk

    @property
    def reduced(self):
        return self.na * self.nm * self.spatial

    @property
    def phase(self):
        return self.nv * self.reduced

    @property
    def column(self):
        return self.na * self.nv * self.nm

    def skin_arrays(self, points):
        if not self.skin:
            return {}
        return {
            "apar": 16 * points,
            "bessel": 8 * self.na * self.nm * points,
            "vfac": 8 * self.na * self.nv,
        }


def _fields(g, curvature, stream_rows):
    components = 1 + g.magnetic
    reduced = g.reduced
    reads = {
        "t": 16 * reduced,
        "psi": 16 * reduced,
        "z_response": 8 * reduced,
        "bessel": 8 * reduced,
    }
    if g.magnetic:
        reads["magnetic"] = 8 * reduced
    writes = {"dual": 16 * g.spatial * components}
    flops = {"field response": 4 * (1 + components) * reduced}
    extra = {}
    if curvature:
        table = 4 * 8 * g.na * g.nm * stream_rows
        reads.update(
            q=16 * reduced, inverse=8 * components * reduced, curvature=table, links=8 * g.nk
        )
        extra.update(q_neighbours=4 * 16 * reduced, curvature=4 * 8 * reduced - table)
        writes["projected"] = 16 * components * g.spatial
        flops["curvature contraction"] = (4 * 6 + 4 * components) * reduced
    return Work("sbp_fields", flops, reads, writes, extra)


def _faces(g, data, plan):
    live = plan["topology"]["synthesis_faces"]
    nf, _, _, rank = data.mu_basis.shape
    if not rank:
        return []
    loops = plan["trace"]["passes"]
    av = g.na * g.nv
    samples = live * CLOSURE_ROWS * g.column
    table = int(np.any(np.asarray(data.face_slot).reshape(2, -1) >= 0, axis=1).sum())
    table *= CLOSURE_ROWS * g.column
    reads = dict(
        g=16 * samples,
        psi=16 * samples // g.nv,
        amplitude=8 * table,
        maxwell=8 * table,
        trace=8 * CLOSURE_ROWS,
        face_slot=8 * g.nk,
        face_basis=8 * live * g.na * g.nm * rank,
        **g.skin_arrays(live * CLOSURE_ROWS),
    )
    loads = samples * loops
    extra = {
        "g repeated ranks": 16 * (loads - samples),
        "psi": 16 * loads - reads["psi"],
        "face_basis": reads["face_basis"] * (g.nv - 1),
        "trace tables": 16 * (loads - table),
        "trace": 8 * loads - reads["trace"],
        "face_slot": reads["face_slot"] * (av * loops - 1),
    }
    if g.skin:
        extra.update(
            apar=16 * loads - reads["apar"],
            bessel=8 * loads - reads["bessel"],
            vfac=8 * live * av * loops - reads["vfac"],
        )
    trace = Work(
        "sbp_trace",
        {"trace response": samples * (9 + 6 * g.skin), "face basis": 4 * live * g.column * rank},
        reads,
        {"trace_x": 16 * live * av * rank},
        extra,
        extra_flops={"repeated traces": (loops - 1) * samples * (9 + 6 * g.skin)},
    )
    paired = data.face_even_odd is not None
    dim = g.na * (g.nv // 2 if paired else g.nv) * rank
    matrices = nf * (1 + paired)
    x = 16 * dim * matrices
    chunks = plan["characteristics"]["chunks"]
    response = Work(
        "sbp_characteristics",
        {"matrix products": 4 * matrices * dim**2, "velocity parity": 12 * paired * nf * dim},
        {"trace_x": x, "face_core": 8 * matrices * dim**2},
        {"face_response": 16 * nf * av * rank},
        {"trace_x": x * (chunks - 1)},
        shared_bytes=x * (chunks + dim),
        extra_flops={"repeated parity transforms": 4 * paired * nf * dim * (chunks - 1)},
        notes=("All allocated slots participate in the dense response, including padding.",),
    )
    return [trace, response]


def _projection(g, rank, plan):
    p = plan["project"]
    valid = plan["topology"]["complete_windows"]
    complete = valid * g.column
    samples = g.phase
    extra = {kind: p[kind] * g.column * 16 for kind in ("internal_halo_loads", "linked_halo_loads")}
    halos = sum(extra.values()) // 16
    basis = rank * g.na * g.nm * plan["topology"]["incident_cells"]
    reads = dict(
        g=16 * samples,
        psi=16 * g.reduced,
        volume_basis=8 * basis,
        amplitude=8 * g.column * g.ns,
        maxwell=8 * g.column * g.ns,
        links=8 * g.nk,
        **g.skin_arrays(g.spatial),
    )
    extra.update(
        psi=16 * (samples + halos - g.reduced),
        response_tables=16 * (samples + halos - g.column * g.ns),
        volume_basis=8 * (2 * rank * complete - basis),
    )
    if g.skin:
        extra.update(
            apar=16 * (samples + halos - g.spatial), bessel=8 * (samples + halos - g.reduced)
        )
    projection = g.na * g.nv * rank * g.spatial * 16
    return Work(
        "sbp_upwind_project",
        {
            "weighted response": (6 + 6 * g.skin) * samples,
            "third difference": 8 * complete,
            "two incident bases": 8 * rank * complete,
        },
        reads,
        {"hl": projection, "hr": projection},
        extra,
        shared_bytes=16 * (samples + halos + p["open_halo_slots"] * g.column + 4 * complete),
        notes=("Incomplete differences still emit zero projections.",),
        extra_flops={"halo reconstruction": (6 + 6 * g.skin) * halos},
    )


def _pole(g, up, rank, plan):
    variant = plan["solve"]["variant"]
    dmma = variant.startswith("dmma")
    split = variant == "dmma_split"
    topo = plan["topology"]
    cells = topo["incident_cells"]
    directions = 2 * topo["complete_windows"]
    poles = int(up.omega.size)
    m = g.nv // 2 if up.paired else g.nv
    groups = 1 + int(up.coef_o is not None)
    order = int(up.coef_e.shape[0]) + groups - 1
    sides = directions * g.na * m
    channels = 2 * sides  # even and odd, each complex
    per_side = 16 * g.na * rank * m * (1 + up.paired)
    projection = per_side * directions // 2
    correction = 16 * g.na * g.nv * rank * g.spatial
    triangular = order * (order + 1) // 2
    offdiag = triangular - order
    if up.paired:
        assembly = g.na * (2 * rank * triangular + 3 * order + 5 * offdiag) + order
        inversion = {1: 2, 2: 5, 3: 34}[order]
        apply = 4 * order + (4 * order**2 if order > 1 else 0)
    else:
        assembly = g.na * (2 * rank * triangular + 6 * order + 4 * offdiag)
        assembly += 3 * order + 4 * offdiag
        inversion = {1: 8, 2: 22, 3: 156}[order]
        apply = 8 * order + (8 * order**2 if order > 1 else 0)
    flops = {
        "Woodbury systems": (assembly + inversion) * cells * poles,
        "inverse applications": apply * 2 * directions * poles,
        "parity transforms": 6 * channels * rank * up.paired,
    }
    batches = (poles + 15) // 16
    tensor = padded = 0
    if dmma:
        tensor = 4 * channels * poles * (groups * rank + order)
        blocks = topo["active_dmma_blocks"]
        padded = 4096 * blocks * g.na * batches * ((m + 15) // 16)
        padded *= 2 * (1 if split else 2) * (groups * rank + order)
        flops["rank transforms"] = 4 * rank * order * channels * (poles + batches * m) // m
    elif variant == "scalar_cached":
        flops["velocity contractions"] = 4 * poles * channels * (rank * groups + order)
        flops["rank transforms"] = 4 * rank * order * channels * (poles + batches * m) // m
    else:
        flops["velocity contractions"] = 8 * poles * order * channels
        flops["rank transforms"] = 8 * rank * order * channels * batches
    table_count = (5 if up.paired else 8) if groups == 2 else (2 if up.paired else 3)
    reads = {
        "hl": projection,
        "hr": projection,
        "links": 8 * g.nk,
        "pole_coefficients": 8 * cells * order * (g.na * rank + 2),
        "phi_tables": 8 * 2 * groups * g.na * poles * m,
        "gram_tables": 8 * table_count * g.na * poles,
        "omega": 8 * poles,
    }
    extra = {}
    if dmma:
        extra["phi_tables"] = reads["phi_tables"] * (2 * blocks - 1)
    else:
        extra["phi_tables"] = reads["phi_tables"] * (2 * cells - 1)
    writes = {}
    repeated = {}
    if split:
        repeated["split matrix rebuilds"] = (assembly + inversion) * (directions - cells) * poles
    if variant == "scalar":
        partial = 2 * projection * (batches - 1)
        extra.update(projections=partial, partial_sums=partial)
        writes["partial_sums"] = partial
        repeated["partial additions"] = 2 * (partial // 16)
        repeated["parity transforms"] = flops["parity transforms"] * (batches - 1)
    return Work(
        "sbp_upwind_zolotarev_dmma" if dmma else "sbp_upwind_zolotarev",
        flops,
        reads,
        {"ol": correction, "on": correction},
        extra,
        notes=(
            (
                "Scalar arithmetic estimates omit address work and sign changes. "
                "Pole coefficient reloads and shared transfers are unmodeled."
            ),
        ),
        tensor_flops=tensor,
        extra_tensor_flops=padded - tensor,
        extra_flops=repeated,
        extra_writes=writes,
    )


def _volume(g, data, rank, plan, stream_rows, stage):
    v = plan["volume"]
    spatial, n, reduced = g.spatial, g.phase, g.reduced
    rows = g.column * g.ns
    active = v["active_samples"] * g.column
    width = 6 if g.native else 10 if rank else 8
    stream = stream_rows * width * g.column
    halo = {kind: v[kind] * g.column * 16 for kind in ("internal_halo_loads", "linked_halo_loads")}
    reads = dict(
        g=16 * n,
        psi=16 * reduced,
        field=32 * reduced,
        coeff=48 * rows,
        taps=48 * rows,
        spatial=8 * stream,
        envelope=8 * g.na * g.nv,
        weight=8 * g.nv,
        kx=8 * g.nk,
        ky=8 * g.nk,
        hyper=8 * g.nk,
        links=8 * g.nk,
        **g.skin_arrays(spatial),
    )
    # one lane copies each table entry of a row, for both link classes
    extra = dict(**halo, spatial=8 * (2 * width * rows - stream))
    flops = {
        "folded stream": 26 * n,
        "velocity": 20 * n,
        "field lifts": (4 if g.native else 15) * n,
        "drift, drive and hyperdiffusion": 16 * n,
        "parallel contribution": 2 * active,
        "outgoing moments": 4 * g.moments * n,
    }
    if g.native and g.projected:
        reads.update(damped=64 * reduced, damp=8 * g.na * g.nv, speed=8 * g.nv)
        flops["projected damping"] = 9 * n
        flops["speed moment weight"] = n
    if not g.native:
        reads.update(adjoint=16 * reduced, active=4 * g.nk, correction_row=4 * g.ns)
        flops["boundary closure"] = 6 * v["correction_samples"] * g.column
        flops["peer taps"] = 4 * v["peer_taps"] * g.column
        if data.origin is not None and active < n:
            reads["origin_rate"] = 16 * rows
    if v["peer_samples"]:
        linked_sides = int(np.any(np.asarray(data.minus) >= 0)) + int(
            np.any(np.asarray(data.plus) >= 0)
        )
        reads["peer"] = 8 * linked_sides * g.column * CLOSURE_ROWS**2
        extra["peer"] = 8 * (2 * CLOSURE_ROWS**2 * g.column) - reads["peer"]
    if v["synthesis_samples"]:
        face_rank = data.mu_basis.shape[-1]
        nf = plan["topology"]["synthesis_faces"]
        lifts = v["synthesis_samples"] * g.column
        reads.update(
            face_response=16 * nf * g.na * g.nv * face_rank,
            face_basis=8 * nf * g.na * g.nm * face_rank,
            trace=8 * CLOSURE_ROWS,
        )
        extra.update(
            face_response=16 * lifts * max(face_rank - CLOSURE_ROWS, 0),
            face_basis=8 * lifts * max(face_rank - CLOSURE_ROWS, 0),
        )
        flops["open face lift"] = (4 * face_rank + 5) * lifts
    if rank:
        corrections = v["correction_loads"] * g.column
        flops.update(synthesis=8 * rank * n, upwind_stream=21 * n)
        reads.update(volume_basis=8 * rank * reduced, ol=16 * rank * g.na * g.nv * spatial)
        reads["on"] = reads["ol"]
        extra.update(
            correction_vectors=32 * rank * corrections - 2 * reads["ol"],
            volume_basis=16 * rank * corrections - reads["volume_basis"],
        )
    elif not g.native and g.projected:
        reads.update(lift=16 * (1 + 2 * g.skin) * reduced, profiles=8 * (1 + g.skin) * g.nv)
        flops["projected curvature"] = (4 + 9 * g.skin) * n
        if plan["mode_taps"]:
            reads["curvature"] = 5 * 8 * reduced
            extra["curvature"] = 5 * 8 * (n - reduced)
            flops["curvature taps"] = 20 * n
    elif not g.native:
        reads["curvature_lift"] = 16 * reduced
        flops["curvature lift"] = 5 * n
        if data.speed_v is not None:
            reads["speed"] = 8 * g.nv
            flops["speed moment weight"] = n
    neighbours = 0
    if g.collision is CollisionStrategy.FUSED:
        neighbours = 2 * (g.nm - 1) * g.na * g.nv * spatial
        reads["collision_stencil"] = 8 * (6 + 2 * g.skin) * rows
        extra["mu_neighbours"] = 16 * neighbours
        # the velocity weights include the taps at the same magnetic moment
        flops["collisions"] = 24 * n
    if g.conserve:
        reads.update(conservation=32 * rows, conserved=32 * g.na * spatial)
        extra["conserved"] = 32 * (reduced - g.na * spatial)
        flops["conservation correction"] = 8 * n
    if g.collision is CollisionStrategy.JAX:
        reads["collision_rhs"] = 16 * n
        flops["add collisions"] = 2 * n
    reloads = sum(halo.values()) // 16 + neighbours
    holes = sum(min(g.nv, abs(d)) for d in range(-2, 3)) * g.reduced
    repeated = {"velocity zeros": 4 * holes}
    flops["velocity"] -= 4 * holes
    if g.collision is CollisionStrategy.FUSED:
        live_taps = (3 * g.nv - 2) * 2 * (g.nm - 1) * g.na * spatial
        repeated["collision zeros"] = 4 * (6 * n - live_taps)
        flops["collisions"] -= repeated["collision zeros"]
    if g.skin:
        reads["ampere_v"] = 8 * g.na * g.nv
        if g.native or not g.projected:
            reads["ampere_gyro"] = 8 * reduced
            flops["ampere_scaling"] = 2 * reduced
        halo_rows = sum(halo.values()) // 16 // g.nv
        loads = reduced + halo_rows + neighbours // g.nv
        extra.update(apar=16 * (loads - spatial), bessel=8 * (loads - reduced))
        flops.update(reconstruction=6 * n, apar_drive=6 * n)
        repeated["halo and neighbour reconstruction"] = 6 * reloads
    if rank:
        repeated["halo synthesis"] = 8 * rank * (corrections - n)
    writes = {"moments_out": 16 * g.moments * reduced}
    if stage == 1:
        extra["prev_alias"] = 16 * n
    elif stage < 4:
        reads["prev"] = 16 * n
    if stage >= 3:
        reads["acc"] = 16 * n
    if stage > 1:
        writes["acc_out"] = 16 * n
    if stage < 4:
        writes["stage_out"] = 16 * n
    flops["RK updates"] = (4 * ((stage > 1) + (stage < 4)) + 6 * (stage == 2)) * n
    if stage == 2 and g.skin:
        extra["mixed half step"] = 16 * n
    # streaming, potential and damping fields, then the skin and the conserved rates
    held = 2 + 2 * g.projected if g.native else 3 + (not rank)
    if g.projected and not g.native:
        held += 2 * g.skin
    held += g.skin + 2 * g.conserve
    if g.collision is CollisionStrategy.FUSED:
        held += 4 + 2 * g.skin
    # wide tiles keep the moments in registers, and a split reduction leaves none
    stored = 0 if v["wide"] or v.get("moments") == 0 else 2 * g.moments
    shared = (1 + 5 + (6 if rank else 4) + held + stored) * n
    shared += sum(halo.values()) // 16 + (v["correction_samples"] + v["peer_taps"]) * g.column
    if rank:
        shared += corrections + 4 * n
    return Work(
        "sbp_volume",
        flops,
        reads,
        writes,
        extra,
        shared_bytes=16 * shared,
        extra_flops=repeated,
        notes=("Shared traffic excludes row tables, padding and initialization.",),
    )


def _topology(shape, pre):
    """Links and closure tables of the field lines, neutral for the native closure."""
    data = pre.sbp
    if data is None:
        nk = shape[-2] * shape[-1]
        return native._links(pre.native), dict(
            face_slot=np.full(2 * nk, -1),
            correction_row=np.arange(shape[-3]),
            active=np.ones(nk),
            nf=0,
            face_rank=0,
            face_paired=False,
        )
    if len(data.norm) != shape[-3]:
        raise ValueError("SBP topology and distribution disagree")
    return _sbp._links(data), dict(
        face_slot=data.face_slot,
        correction_row=data.correction_row,
        active=data.active,
        nf=data.mu_basis.shape[0],
        face_rank=data.mu_basis.shape[-1],
        face_paired=data.face_even_odd is not None,
    )


def volume_plan(shape, params, pre, device):
    """Describe the four stages of one step for either parallel closure."""
    data = pre.sbp
    upwind = data is not None and data.damping == SBPDamping.UPWIND
    up = data.volume_upwind if upwind else None
    na, nv, nm, ns, nx, ny = shape if len(shape) == 6 else (1, *shape)
    skin = bool(params.physics.nlapar)
    magnetic = pre.fields.bpar_mu_weight is not None
    rank = data.volume_basis.shape[2] if upwind else 0
    collision = volume_collisions(params, pre)
    conserve = collision is CollisionStrategy.FUSED and pre.collisions.mom_weight is not None
    curvature = data.projected if data is not None else None
    projected = pre.native.streaming.projection is not None if data is None else curvature is not None
    mode_taps = curvature is not None and curvature.shared_rows is None
    speed = projected if data is None else data.speed_v is not None
    moments = 1 + (data is not None) + skin + speed + 2 * conserve
    g = _Grid(
        na,
        nv,
        nm,
        ns,
        nx * ny,
        skin,
        magnetic,
        moments,
        collision,
        conserve,
        data is None,
        projected,
    )
    links, topology = _topology(shape, pre)
    links = np.asarray(links).reshape(2, -1)
    if links.shape[1] != g.nk:
        raise ValueError("Field line topology and distribution disagree")
    factors = {
        "rank": rank,
        "paired": bool(up and up.paired),
        "ke": up.coef_e.shape[0] if up else 0,
        "ko": int(up is not None and up.coef_o is not None),
        "poles": up.omega.size if up else 0,
    }
    plan = sbp_manifest(
        links=links,
        ns=ns,
        na=na,
        nv=nv,
        nm=nm,
        upwind=upwind,
        collisions=g.collision is CollisionStrategy.FUSED,
        apar=skin,
        conserve=conserve,
        sm=device.sm,
        shared_sm=device.shared_sm,
        shared_block=device.shared_block,
        reserved=device.reserved,
        native=g.native,
        projected=projected,
        mode_taps=mode_taps,
        **topology,
        **factors,
    )
    slots = np.asarray(topology["face_slot"]).reshape(2, -1)
    assigned = slots[(links < 0) & (slots >= 0)]
    plan.update(
        native=g.native,
        projected=projected,
        mode_taps=mode_taps,
        dense_face_slots=bool(np.array_equal(np.sort(assigned), np.arange(topology["nf"]))),
        face_paired=topology["face_paired"],
        **factors,
        face_rank=topology["face_rank"],
        moments=moments,
        conserve=conserve,
        collisions="separate" if g.collision is CollisionStrategy.JAX else g.collision.name.lower(),
    )
    stream_rows = sum(
        count * np.unique(side >= 0).size
        for count, side in zip((ns // 2, ns - ns // 2), links, strict=True)
    )
    notes = [
        "Excludes XLA field preparation, lifts, current reduction and step diagnostics.",
        (
            "Counts FP64 multiply-adds as two operations. Separates velocity and collision zero padding. "
            "Scheduled bytes include selected reloads, omitting some repeated scalar and index loads."
        ),
    ]
    common = []
    if data is not None and data.origin is not None:
        notes.append("Origin assembly and constraint projections are XLA work outside the model.")
        blocks = data.origin.landau
        if blocks is not None:
            cells, _, size, _ = blocks.shape
            columns = 1 if cells == ns else 2
            vector = 16 * cells * 2 * size * columns
            common.append(
                Work(
                    "landau_rows",
                    {"parity contraction": 4 * blocks.size * columns},
                    {"landau_matrix": 8 * blocks.size, "landau_x": vector},
                    {"landau_y": vector},
                )
            )
    if g.collision is CollisionStrategy.JAX:
        notes.append(
            "JAX evaluates collisions separately. Only the RHS read is counted."
        )
    if upwind:
        notes.append(
            "Pole dispatch assumes compiled PTX matches the target SM. Check the trace variant."
        )
        common.extend((_projection(g, rank, plan), _pole(g, up, rank, plan)))
    if not g.native:
        common.append(_fields(g, not upwind and not projected, stream_rows))
        common.extend(_faces(g, data, plan))
    stages = [[*common, _volume(g, data, rank, plan, stream_rows, i)] for i in range(1, 5)]

    def sweep(tile, number):
        grid = g
        if g.collision is CollisionStrategy.FUSED and not tile["collisions"]:
            # the separate collision pass owns the conserved moments and their correction
            grid = replace(
                g,
                collision=CollisionStrategy.JAX,
                conserve=False,
                moments=g.moments - 2 * g.conserve,
            )
        variant = dict(plan, volume={**plan["volume"], **tile})
        return _volume(grid, data, rank, variant, stream_rows, number)

    return plan, stages, notes, sweep
