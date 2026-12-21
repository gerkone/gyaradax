"""One interior linear RK stage on the single-device native FP64 CUDA path."""

import subprocess

import numpy as np
from jax import ShapeDtypeStruct

from gyaradax.backends.cuda.dispatch import field_strategy
from gyaradax.backends.planning import FieldStrategy
from gyaradax.core.config import LinearArithmetic
from gyaradax.operators.collisions import collisions_on

from .model import Work
from .schedule import executable


def _schedule(shape, general, projection, wide, classes):
    args = (*shape, int(general), int(projection), int(wide), classes)
    binary = executable("native")
    result = subprocess.run([binary, *map(str, args)], check=False, capture_output=True, text=True)
    if result.returncode == 2:
        raise ValueError("Field line exceeds the selected native CUDA column limit")
    result.check_returncode()
    return {k: int(v) for k, v in (pair.split("=") for pair in result.stdout.split())}


def _topology(native, spatial, schedule, general):
    """Count map addresses and distinct coefficient (s, class, shift) keys."""
    ns, nx, ny = spatial
    pad = schedule["ky_tiles"] * schedule["ky_width"] - ny
    rows = np.arange(ns)[:, None, None]
    modes = np.arange(nx)[None, :, None]
    classes = np.broadcast_to(np.asarray(native.par_stencil_class), spatial)
    class_keys = rows * native.streaming.s_upar_tab.shape[-2] + classes
    valid, source, target = (
        np.asarray(a).reshape(9, *spatial)
        for a in (native.valid_shift, native.s_shift, native.kx_shift)
    )
    taps = []
    for i in range(schedule["first_tap"], schedule["end_tap"]):
        row = rows + i - 4
        edge = np.broadcast_to((row < 0) | (row >= ns), spatial)
        mapped = edge if general else np.ones(spatial, dtype=bool)
        live = ~mapped | (valid[i] & (source[i] >= 0))
        cross = mapped & live & (target[i] != modes)
        if np.any(mapped & live & ((source[i] >= ns) | (target[i] < 0) | (target[i] >= nx))):
            raise ValueError("Invalid source in a live parallel shift")
        keys = np.unique(class_keys[live])
        taps.append(
            {
                "shift": i - 4,
                "valid": int(live.sum()),
                "open": int((~live).sum()),
                "cross_kx": int(cross.sum()),
                "same_kx": int((live & ~cross).sum()),
                "wrapped_same_kx": int((edge & live & ~cross).sum()),
                "map_reads": int(mapped.sum()),
                "coefficient_keys": int(keys.size),
                "padded_valid": pad * int(live[..., -1].sum()),
                "padded_cross_kx": pad * int(cross[..., -1].sum()),
            }
        )
    totals = {k: sum(t[k] for t in taps) for k in taps[0] if k != "shift"}
    return dict(
        **totals,
        taps=taps,
        padded_ky=pad,
        class_counts=np.bincount(classes.ravel(), minlength=5).tolist(),
    )


def _fields(shape, pre, schedule, moments, apar, bpar, projection, separate):
    sp, nv, mu, ns, nx, ny = shape
    x = ns * nx * ny
    n = sp * nv * mu * x
    work = []

    def reduce(names, weights, *, skin=False, project=False):
        batch = sp if project else 1
        chunks = schedule["projection_chunks" if project else "field_chunks"]
        label = "+".join(names)
        partial = label + "_partial"
        reads = {"g": 16 * n, **{w: 8 * n for w in weights}}
        extra = {}
        writes = {partial: 16 * chunks * batch * len(names) * x}
        ops = {f"{name} moment": 4 * n for name in names}
        if skin:
            reads.update(g2f_factor=8 * n, apar=16 * x)
            extra["apar"] = 16 * x * (chunks * batch - 1)
            ops["g to f"] = 4 * n
        work.append(
            Work(
                f"field_moments_kernel ({label})",
                ops,
                reads,
                writes,
                extra,
                launches=batch,
                notes=(f"{batch} batch(es), {chunks} partials per batch",),
            )
        )
        reads = {partial: writes[partial]}
        ops = {"partial sums": 2 * (chunks - 1) * batch * len(names) * x}
        if not project:
            reads["apar_diag" if names == ["apar"] else "phi_diag"] = 8 * x
            ops["diagonal solve"] = 2 * len(names) * x
        work.append(
            Work(f"JAX reduction ({label})", ops, reads, {name: 16 * batch * x for name in names})
        )

    def reconstruct():
        work.append(
            Work(
                "JAX g_to_f",
                {"g to f": 4 * n},
                {"g": 16 * n, "apar": 16 * x, "g2f_factor": 8 * n},
                {"f": 16 * n},
            )
        )

    if moments:
        if apar:
            reduce(["apar"], ["apar_weight"])
        names = ["phi", "bpar"] if bpar else ["phi"]
        reduce(names, [name + "_weight" for name in names], skin=apar)
    else:
        if apar:
            work.append(
                Work(
                    "JAX Ampere solve",
                    {"current": 4 * n, "diagonal solve": 2 * x},
                    {"g": 16 * n, "apar_weight": 8 * n, "apar_diag": 8 * x},
                    {"apar": 16 * x},
                )
            )
            reconstruct()
        fields = pre.fields
        work.append(
            Work(
                "JAX calculate_phi_adiabatic",
                {
                    "density": 4 * n,
                    "surface moment": 4 * x,
                    "surface correction": 2 * nx * ny + 4 * x,
                },
                {
                    "f" if apar else "g": 16 * n,
                    "phi_weight": 8 * fields.phi_weight.size,
                    "phi_corr_weight": 8 * fields.phi_corr_weight.size,
                    "phi_gamma": 8 * fields.phi_gamma.size,
                },
                {"phi": 16 * x},
            )
        )
    if projection:
        reduce(["dproj_m0", "dproj_m1"], ["dproj_w0", "dproj_w1"], skin=apar, project=True)
    if apar and moments and separate:
        reconstruct()
    return work


def _collision_work(shape, tables, chunk, distribution):
    sp, nv, mu, ns, nx, ny = shape
    x = ns * nx * ny
    n = sp * nv * mu * x
    rows = sp * nv * mu * ns
    samples = (nv + 2 * ((nv - 1) // chunk)) * (3 * mu - 2) * sp * x
    work = []
    correction = tables.mom_factor is not None
    separate = correction and tables.self_stencil is not None
    for name in ["collision", "self_collision"] if separate else ["collision"]:
        weights = name + "_stencil"
        live = sp * x * (3 * nv - 2) * (3 * mu - 2)
        work.append(
            Work(
                f"collision_rhs_kernel ({name})",
                {"collisions": 4 * live},
                {distribution: 16 * n, weights: 72 * rows},
                {name: 16 * n},
                {distribution: 16 * (samples - n), weights: 72 * (n - rows)},
                extra_flops={"collision zeros": 4 * (9 * n - live)},
            )
        )
    if correction:
        base = "self_collision" if separate else "collision"
        weight_bytes = 8 * nv * mu * ns
        moment_reads = {base: 16 * n, "vpar_weight": weight_bytes, "vsq_weight": weight_bytes}
        moment_flops = {"momentum and energy": 8 * n}
        if tables.self_groups is not None:
            moment_reads["self_groups"] = sp**2
            moment_flops["combine species moments"] = 4 * sp * (sp - 1) * x
        work.append(
            Work(
                "JAX conservation moments",
                moment_flops,
                moment_reads,
                {"dp": 16 * sp * x, "de": 16 * sp * x},
            )
        )
        work.append(
            Work(
                "JAX conservation correction",
                {"correction": 8 * n},
                {
                    "collision": 16 * n,
                    "dp": 16 * sp * x,
                    "de": 16 * sp * x,
                    "mom_factor": weight_bytes,
                    "ene_factor": weight_bytes,
                },
                {"corrected_collision": 16 * n},
            )
        )
    return work, "corrected_collision" if correction else "collision"


def native_plan(shape, params, pre, device):
    """Return launch metadata, stage work and limitations for a fused native stage."""
    shape = tuple(map(int, shape))
    physics = params.physics
    if len(shape) not in (5, 6) or min(shape) <= 0 or pre.native is None:
        raise ValueError("Expected a native five- or six-dimensional distribution")
    execution = params.execution
    if execution.n_gpus_sp * execution.n_gpus_vp * execution.n_gpus_mu != 1:
        raise ValueError("Native analysis requires a single GPU")
    if (
        physics.non_linear
        or not execution.fused_linear
        or execution.linear_arith != LinearArithmetic.FP64
    ):
        raise ValueError("Native analysis requires a linear fused FP64 stage")
    strategy = field_strategy(ShapeDtypeStruct(shape, np.complex128), params, pre)
    moments = strategy is FieldStrategy.MOMENTS
    if not moments and (len(shape) != 5 or pre.fields.phi_corr_weight is None):
        raise ValueError("Expected kinetic CUDA moments or precomputed adiabatic fields")
    if len(shape) == 5:
        shape = (1, *shape)
    sp, nv, mu, ns, nx, ny = shape
    x = ns * nx * ny
    rows = sp * nv * mu * ns
    n = rows * nx * ny
    apar = bool(physics.nlapar)
    bpar = bool(physics.nlbpar and pre.fields.bpar_weight is not None)
    projection = pre.native.streaming.projection is not None
    general = bool(physics.nlapar or physics.nlbpar or projection)
    coll = collisions_on(params, pre)
    separate = coll and bool(physics.coll_mom_conservation or physics.coll_ene_conservation)
    fused = coll and not separate
    classes = int(pre.native.streaming.s_upar_tab.shape[-2])
    if not general and n >= 2**31:
        raise ValueError("Electrostatic grid exceeds the fused sweep's 32-bit index limit")
    wide = max(n, 18 * x, rows * classes * 9, 9 * rows if fused else 0) >= 2**32
    schedule = _schedule(shape, general, projection, wide, classes)
    topo = _topology(pre.native, (ns, nx, ny), schedule, general)
    chunk = schedule["velocity_chunk"]
    chunks = (nv + chunk - 1) // chunk
    blocks = sp * mu * nx * schedule["ky_tiles"] * chunks
    schedule.update(
        grid=[blocks, 1, 1],
        block=[schedule["threads"], 1, 1],
        velocity_chunks=chunks,
        final_chunk=nv - (chunks - 1) * chunk,
    )
    if moments or projection:
        width = schedule["moment_threads"]
        schedule["moment_grid_x"] = (x + width - 1) // width
        schedule["projection_launches"] = sp if projection else 0
    if separate:
        width = schedule["collision_threads"]
        depth = schedule["collision_chunk"]
        schedule["collision_grid"] = [(x + width - 1) // width, (nv + depth - 1) // depth, sp * mu]
    limitations = [
        "The base stage models RK2/3 with both outputs. Excludes setup, normalization and diagnostics.",
        (
            "Global loads follow source expressions including padded lanes, before compiler reuse, "
            "cache hits and transaction rounding. JAX operations are logical groups with unknown fusion."
        ),
        (
            "Counts real FMAs as two operations, divisions as one and sign flips as free. "
            "Zero-filled velocity/collision taps, repeated gyro/projection evaluations and padded "
            "lanes are scheduled separately. Nonzero tests of stored weights are omitted."
        ),
    ]
    if projection and sp > 1:
        limitations.append(
            "Projection combines the per-species CUDA launches of one FFI call. "
            "Each species reads the same A_parallel plane when enabled."
        )
    if schedule["shared_bytes"] > device.shared_block:
        limitations.append("The selected block exceeds the device shared-memory limit.")
    if not moments:
        limitations.append(
            "Adiabatic solve assumes static masks and diagonal factors, real "
            "scalings and a fused surface correction. XLA materialization is unknown."
        )
    work = _fields(shape, pre, schedule, moments, apar, bpar, projection, separate)
    distribution = "f" if apar else "g"
    if separate:
        collision, extra_name = _collision_work(
            shape, pre.collisions, schedule["collision_chunk"], distribution
        )
        work.extend(collision)

    padded_y = ny + topo["padded_ky"]
    lanes = blocks * schedule["threads"]
    scheduled = rows * nx * padded_y
    replicas = sp * nv * mu
    cross_loads = replicas * (topo["cross_kx"] + topo["padded_cross_kx"])
    valid = replicas * topo["valid"]
    taps = valid + replicas * topo["padded_valid"]
    keys = sp * nv * topo["coefficient_keys"]
    if general:
        planes = sum(max(nv - abs(d), 0) for d in range(-2, 3))
    else:
        planes = sum(min(nv, v + chunk + 2) - max(0, v - 2) for v in range(0, nv, chunk))
    velocity_loads = planes * sp * mu * ns * nx * padded_y
    sides = 2 * (mu - 1) * (3 * nv - 2) if fused else 0
    side_loads = sides * sp * ns * nx * (ny if general else padded_y)
    reads, extra = {}, {}

    def load(name, distinct, count, size=8):
        if count < distinct:
            raise ValueError(f"{name} has fewer scheduled loads than distinct elements")
        if distinct:
            reads[name] = size * distinct
        if count > distinct:
            extra[name] = size * (count - distinct)

    load("g", n, velocity_loads + side_loads + cross_loads, 16)
    load("phi", x, lanes + cross_loads, 16)
    load("bessel", sp * mu * x, lanes + cross_loads + (side_loads if apar else 0))
    load("par_class", x, lanes, 4)
    load("packed_maps", topo["map_reads"], topo["map_reads"] // ny * padded_y * sp * mu * chunks)
    load("s_upar_tab", keys, taps)
    load("s_t7_tab", keys * mu, taps)
    load("kx_vals", nx, lanes)
    load("ky_vals", ny, lanes)
    load("hyper", nx * ny, lanes)
    load("drift_x", rows, scheduled)
    load("drift_y", rows, scheduled)
    load("rk_coef", 2, 2 * (n if general else lanes))
    load("prev", n, n, 16)
    load("acc", n, n, 16)
    shared_taps = taps - cross_loads
    if general:
        shared = 16 * (2 + projection) * (scheduled + shared_taps) + 8 * (
            2 * blocks + 2 * scheduled
        )
    else:
        shared = 16 * (5 * lanes + 6 * scheduled + 2 * shared_taps)
    gyro = 2 + 4 * bpar
    overhead = {
        "gyroaverage reloads": gyro * (lanes + cross_loads - sp * mu * x),
        "padded parallel taps": (8 + 4 * projection) * (taps - valid),
    }
    holes = sum(min(nv, abs(d)) for d in range(-2, 3)) * sp * mu * x
    pad = scheduled - n
    ops = {
        "streaming": 4 * valid,
        "term VII": 4 * valid,
        "gyroaverage": gyro * sp * mu * x,
        "RK updates": 8 * n,
    }
    if not general:
        load("wvp", 5 * sp * mu * ns, 5 * scheduled)
        load("drive_a", rows * ny, scheduled)
        load("drive_b", rows, scheduled)
        ops.update(velocity=20 * n - 4 * holes, drift=7 * n, drive=6 * n, hyper=4 * n)
        overhead.update(velocity_zeros=4 * holes, padded_local=37 * pad)
    else:
        load("utrap", sp * mu * ns, scheduled)
        load("abs_vp", sp * mu * ns, scheduled)
        load("dmaxwel", rows * ny, scheduled)
        samples = velocity_loads + side_loads + cross_loads
        load("fmaxwl", rows, scheduled + (samples if apar else 0))
        load("signz0", sp, scheduled)
        load("tmp0", sp, scheduled)
        zeros = 8 * holes - (2 * n if nv == 1 else 0)
        ops.update(
            velocity=40 * n - zeros,
            drift=5 * n,
            hyper=2 * n,
            drive=(11 if apar or bpar else 7) * n,
            assembly=12 * n,
            reciprocals=2 * blocks,
        )
        overhead.update(
            velocity_zeros=zeros, padded_local=(59 + (11 if apar or bpar else 7) + 5 * apar) * pad
        )
        if apar:
            load("apar", x, scheduled + cross_loads, 16)
            load("g2f_vfac", sp * nv, samples)
            ops["g to f"] = 7 * n
            overhead["g to f reloads and padding"] = 7 * (samples - n)
            ops["reciprocals"] += blocks
            load("chi_vfac", sp * nv, scheduled)
            ops["chi"] = 5 * n
        if bpar:
            load("bpar", x, scheduled + cross_loads, 16)
            load("bpar_chi", sp * mu * x, scheduled + cross_loads)
        if projection:
            load("s_disp_tab", keys, taps)
            for i in range(2):
                load(f"dproj_m{i}", sp * x, scheduled + cross_loads, 16)
                load(f"dproj_e{i}", n, scheduled + cross_loads)
            ops["projection"] = 8 * n + 4 * valid
            overhead["projection reloads and padding"] = 6 * cross_loads + 8 * pad
    if fused:
        weights = 9 * nv * mu if general else 3 * nv * mu + sides
        load(
            "collision_stencil", sp * ns * weights, 9 * n if general else 3 * scheduled + side_loads
        )
        live_weights = (3 * nv - 2) * (3 * mu - 2)
        ops["collisions"] = 4 * sp * x * live_weights + (2 * n if general else 0)
        overhead["collision zeros and padding"] = (
            4 * sp * ns * (weights * (ny if general else padded_y) - live_weights * ny)
        )
    if separate:
        load(extra_name, n, n, 16)
        ops["add collisions"] = 2 * n
    kernel = "linear_rhs_fused_kernel" if general else "linear_rhs_es_kernel"
    work.append(
        Work(
            kernel,
            ops,
            reads,
            {"acc_out": 16 * n, "stage_out": 16 * n},
            extra,
            shared_bytes=shared,
            extra_flops=overhead,
        )
    )
    manifest = {
        "kernel": kernel,
        "schedule": schedule,
        "topology": topo,
        "projection": projection,
        "apar": apar,
        "bpar": bpar,
        "fields": "moments" if moments else "adiabatic",
        "collisions": "separate" if separate else "fused" if fused else "off",
        "velocity_samples_per_column": planes,
        "collision_side_loads": side_loads,
        "cross_kx_loads": cross_loads,
        "velocity_loads": velocity_loads,
    }
    return manifest, work, limitations
