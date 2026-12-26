"""Reduced SBP solves and inputs to the CUDA velocity sweep."""

import logging
from dataclasses import dataclass, replace
from enum import IntEnum

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi
from jax.sharding import PartitionSpec

from gyaradax import sharding
from gyaradax.backends.cuda import library, native
from gyaradax.backends.cuda.dispatch import rk_aliases, velocity_axes
from gyaradax.backends.cuda.tables import collision_centre, conservation_table, neighbour_table
from gyaradax.backends.planning import CollisionStrategy
from gyaradax.core.config import SBPDamping
from gyaradax.core.sbp import SBPCoefficients
from gyaradax.operators import sbp_parallel as sbp
from gyaradax.operators.collisions import collision_term, conserved_moments, group_moments
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.sbp_landau import apply_landau
from gyaradax.operators.sbp_origin import origin_rate
from gyaradax.operators.stencils import VPAR_D4

CLOSURE_ROWS = 4


def check_mesh(data, mesh):
    if mesh.shape["vp"] > 1:
        raise NotImplementedError(
            "CUDA SBP supports species and mu splits only. Use backend='jax' to split vpar."
        )
    _, _, nmu, rank = data.mu_basis.shape
    local_mu = nmu // mesh.shape["mu"]
    if rank > local_mu:
        raise NotImplementedError(
            f"CUDA SBP open-face rank {rank} exceeds the local mu block of {local_mu}. "
            "Use fewer mu devices or backend='jax'."
        )


def _map_blocks(fn, mesh, operands, outputs):
    """Bind the local FFI arguments, keeping absent operands replicated."""
    args = tuple(x for x, _ in operands)
    if mesh is None:
        return fn(*args)
    axes = tuple(() if x.shape == (0,) else ax for x, ax in operands)
    return sharding.velocity_map(fn, mesh, args, axes, outputs)


def _adjoint_weights(data, nv):
    """Expand the odd weights once for a sweep in increasing velocity order."""

    def expand(w):
        if data.paired_vp is None:
            return w
        centre = jnp.zeros_like(w[..., : nv % 2, :, :, :, :])
        return jnp.concatenate((-jnp.flip(w, axis=-5), centre, w), axis=-5)

    return jnp.stack([expand(data.t_open), expand(data.t_link)])


def _upwind_taps(data, damping, linked):
    """Form the seven diagonals of the masked third-difference normal operator."""
    ns = len(data.norm)
    weights = np.zeros((7, ns))
    third = (-1, 3, -3, 1)
    for i, wi in enumerate(third):
        valid = slice(None) if linked else slice(i, ns - 3 + i)
        for j, wj in enumerate(third):
            weights[3 + j - i, valid] += wi * wj
    scale = -damping * data.face_scale * abs(data.velocity)
    return {
        d: scale * w[:, None, None] * jnp.roll(data.amplitude, -d, axis=-3)
        for d, w in zip(range(-3, 4), weights)
    }


def _spatial_weights(data, damping):
    """Fold the local SAT into Q in difference form, keeping peer taps separate."""
    velocity = data.velocity
    trace = data.trace
    ns = len(data.norm)
    i = jnp.arange(ns)
    left = i < ns // 2
    normal = jnp.where(left, -1.0, 1.0)[:, None, None]
    dist = jnp.minimum(i, ns - 1 - i)
    amplitude = data.amplitude
    scale = data.face_scale
    width = len(trace)
    r = jnp.where(dist < width, trace[dist], 0)[:, None, None]
    lift, source = r * scale, r * amplitude
    change = data.link_matrix

    def local(column, linked):
        depth = jnp.where(left, column, ns - 1 - column)
        valid = (dist < width) & (depth >= 0) & (depth < width)
        if linked:
            weight = change[width + dist, width + depth][:, None, None]
            value = -normal * velocity * scale * weight * amplitude[..., column, :, :]
        else:
            factor = -0.5 * (normal * velocity + abs(velocity)) * lift
            value = factor * source[..., column, :, :]
        return jnp.where(valid[:, None, None], value, 0)

    def peer_tap(d):
        weight = jnp.where(dist < width, change[width + dist, width - 1 - d], 0)
        factor = -normal * velocity * scale * weight[:, None, None]
        return factor * jnp.where(
            left[:, None, None], amplitude[..., -1 - d, None, :, :], amplitude[..., d, None, :, :]
        )

    peer = jnp.stack([peer_tap(d) for d in range(width)], axis=-1)
    rows, curvature, outer = [], [], []
    offsets = (-2, -1, 1, 2)
    for linked in (False, True):
        if data.damping == SBPDamping.UPWIND:
            up = _upwind_taps(data, damping, linked)
            taps = [velocity * t + up[d] for d, t in zip(offsets, data.stream_taps)]
            centre = velocity * data.stream_sum + sum(up[d] for d in range(-2, 3))
            outer.append(jnp.stack((up[-3], up[3]), axis=-1))
        else:
            edge = jnp.full((1, 1), 0 if linked else -1)
            block = replace(data, minus=edge, plus=edge)
            taps = sbp._spatial_taps(block, damping)
            centre = velocity * data.stream_sum
            curvature.append(
                jnp.stack([c * data.inv_mu for c in sbp._curvature_taps(block)], axis=-1)
            )
        centre += local(i, linked)
        folded = []
        for d, tap in zip(offsets, taps):
            w = local(i + d, linked)
            folded.append(tap + w)
            centre += w
        correction_weight = velocity * data.stream_taps[4]
        if linked:
            w = jnp.where((data.correction_row != i)[:, None, None], local(data.correction_row, True), 0)
            correction_weight += w
            centre += w
        rows.append(jnp.stack((centre, *folded, correction_weight), axis=-1))
    # The volume kernel reads eight entries per cell, plus two outer taps for upwinding.
    dual = _adjoint_weights(data, data.maxwell.shape[-5])
    window = sbp._velocity_window(data.maxwell)
    skew = sum(k * w for k, w in zip(data.skew_taps, window))
    field_lift = skew + 0.5 * dual * data.inv_metric
    parts = [jnp.stack(rows), field_lift[..., None], dual[..., None]]
    if outer:
        parts.append(jnp.stack(outer))
    return jnp.concatenate(parts, axis=-1), jnp.stack(curvature) if curvature else None, peer


def _streaming_fields(psi, data, damping):
    """Apply the folded SAT to the gyroaveraged field for each velocity sign."""
    trace = data.trace
    ns = len(data.norm)
    x = data.sat_source * psi
    left, right = sbp._traces(lambda i: x[..., i, :, :], trace)
    minus, plus = data.minus, data.plus
    field = sbp._streaming_field(psi, data) + data.sat_lift * sbp._link_correction(x, data)
    # Only the incoming characteristic at an open end needs a trace penalty.
    incoming_left = jnp.where(minus < 0, left, 0)
    incoming_right = jnp.where(plus < 0, -right, 0)

    loss = None
    if data.damping == SBPDamping.UPWIND:
        lap = sbp._third_transpose(sbp._third(x, data), data, masked=True)
        loss = damping * data.sat_lift * lap

    def signed(negative):
        l = incoming_left if negative else jnp.zeros_like(incoming_left)
        h = jnp.zeros_like(incoming_right) if negative else incoming_right
        value = field + data.sat_lift * sbp._lift(l, h, trace, ns)
        if loss is not None:
            value = value + loss if negative else value - loss
        return value

    return jnp.stack((signed(False), signed(True)))


def _real(x):
    return jnp.empty(0, jnp.float64) if x is None else jnp.asarray(x, jnp.float64)


def _complex(x):
    return jnp.empty(0, jnp.complex128) if x is None else jnp.asarray(x, jnp.complex128)


def _result(dims, enabled=True):
    return jax.ShapeDtypeStruct(dims if enabled else (0,), jnp.complex128)


def _links(data):
    ny = data.plus.shape[-1]
    links = jnp.stack([data.minus, data.plus]).astype(jnp.int32)
    return jnp.where(links < 0, -1, links * ny + jnp.arange(ny, dtype=jnp.int32))


def _upwind_project(g, psi, apar, bessel, vfac, data, links):
    """Project complete third differences onto the two incident cell bases."""
    basis = data.volume_basis
    out = _result((*g.shape[:2], basis.shape[2], *g.shape[-3:]))
    call = ffi.ffi_call("gyaradax.stencil.sbp_upwind_project", (out, out), vmap_method="sequential")
    return call(
        _complex(g),
        _complex(psi),
        _complex(apar),
        _real(bessel),
        _real(vfac),
        data.amplitude,
        data.maxwell,
        basis,
        links,
    )


def _upwind_zolotarev(hl, hr, up, links):
    """Apply the pole sum and align both masked corrections with their windows."""
    # table order follows Gram and UpwindCfg.phi_table in sbp_upwind.cu
    phi = [up.phi_e_d2, up.phi_e_sd]
    gram = [up.ge_tab, up.gbe_tab]
    if up.coef_o is not None:
        phi.extend((up.phi_o_d2, up.phi_o_sd))
        gram.extend((up.go_tab, up.gbo_tab, up.xeo_tab))
    if not up.paired:
        gram.append(up.xee_tab)
        if up.coef_o is not None:
            gram.extend((up.geo_tab, up.xoo_tab))

    def modes(even, odd):
        return even if odd is None else jnp.concatenate((even, odd))

    reuse = library.upwind_in_place(
        *hl.shape[:3], up.coef_e.shape[0], int(up.coef_o is not None), up.paired, up.omega.size
    )
    if not reuse:
        logging.getLogger(__name__).debug(
            f"CUDA upwind requires two separate correction buffers ({hl.nbytes:,} bytes each) "
            "because the streaming pole solve rereads its projections",
        )
    out = _result(hl.shape)
    call = ffi.ffi_call(
        "gyaradax.stencil.sbp_upwind_zolotarev",
        (out, out),
        vmap_method="sequential",
        input_output_aliases={0: 0, 1: 1} if reuse else {},
    )
    return call(
        hl,
        hr,
        modes(up.coef_e, up.coef_o),
        modes(up.lam_e, up.lam_o),
        modes(up.one_plus_e, up.one_plus_o),
        up.omega,
        jnp.stack(phi),
        jnp.stack(gram),
        links,
        paired=np.int32(up.paired),
        reuse=np.int32(reuse),
    )


def _upwind_modes(pair, up, links, mesh):
    """Solve a disjoint interval of ky modes with all species on each device."""
    ny = links.shape[-1]
    ky = pair[0].ndim - 1
    width = ny // mesh.size
    start = jax.lax.axis_index(("mu", "sp")) * width

    def tile(x):
        return None if x is None else jax.lax.dynamic_slice_in_dim(x, start, width, axis=-1)

    # links preserve ky but their flattened row stride changes inside the tile
    local = tile(links)
    offsets = (local // ny) * width + jnp.arange(width, dtype=jnp.int32)
    local_links = jnp.where(local < 0, -1, offsets)
    factors = replace(up, **sbp._upwind_planes(up, tile))

    # reduce mu into ky tiles, then exchange species and ky in opposite directions
    if mesh.shape["mu"] > 1:
        pair = jax.lax.psum_scatter(pair, "mu", scatter_dimension=ky, tiled=True)
    pair = jax.lax.all_to_all(pair, "sp", split_axis=ky, concat_axis=0, tiled=True)
    pair = _upwind_zolotarev(*pair, factors, local_links)
    pair = jax.lax.all_to_all(pair, "sp", split_axis=0, concat_axis=ky, tiled=True)
    if mesh.shape["mu"] > 1:
        pair = jax.lax.all_gather(pair, "mu", axis=ky, tiled=True)
    return pair


def _upwind_corrections(g, psi, apar, bessel, vfac, data, links, mesh):
    """Reduce the two incident projections before the coupled velocity solve."""
    # only a species split has a full projection gather to replace
    tiled = mesh is not None and mesh.shape["sp"] > 1 and g.shape[-1] % mesh.size == 0

    def local(g, psi, apar, bessel, vfac, amplitude, maxwell, basis, links):
        block = replace(data, amplitude=amplitude, maxwell=maxwell, volume_basis=basis)
        pair = _upwind_project(g, psi, apar, bessel, vfac, block, links)
        if tiled:
            return _upwind_modes(pair, data.volume_upwind, links, mesh)
        if mesh is not None:
            if mesh.shape["mu"] > 1:
                pair = jax.lax.psum(pair, "mu")
            if mesh.shape["sp"] > 1:
                pair = jax.lax.all_gather(pair, "sp", axis=0, tiled=True)
        return _upwind_zolotarev(*pair, data.volume_upwind, links)

    cell = velocity_axes(psi)
    operands = (
        (g, velocity_axes(g)),
        (psi, cell),
        (_complex(apar), ()),
        (_real(bessel), cell),
        (_real(vfac), cell),
        (data.amplitude, cell),
        (data.maxwell, cell),
        (data.volume_basis, ("sp", "mu")),
        (links, ()),
    )
    output = PartitionSpec("sp") if tiled else PartitionSpec()
    return _map_blocks(local, mesh, operands, (output, output))


def _field_lifts(q, t, psi, pre, curvature, links, mesh):
    """Contract both local responses before applying the common surface maps."""
    data = pre.sbp
    ns, nx, ny = psi.shape[-3:]
    field = _result((len(data.inverse_rows), ns, nx, ny))
    cur = curvature is not None
    outputs = (field, _result(field.shape, cur))
    contract = ffi.ffi_call("gyaradax.stencil.sbp_fields", outputs, vmap_method="sequential")
    cell = velocity_axes(t)
    magnetic = pre.fields.bpar_chi_factor if pre.fields.bpar_mu_weight is not None else None
    operands = (
        (_complex(q if cur else None), cell),
        (_complex(t), cell),
        (_complex(psi), cell),
        (data.z_response, cell),
        (pre.species.bessel, cell),
        (_real(magnetic), cell),
        (_real(data.inverse_rows if cur else None), (None, *cell)),
        (_real(curvature), (None, *cell)),
        (links if cur else jnp.empty(0, jnp.int32), ()),
    )

    def local(*args):
        dual, projected = contract(*args)
        if mesh is not None:
            dual = jax.lax.psum(dual, ("sp", "mu"))
            if cur:
                projected = jax.lax.psum(projected, ("sp", "mu"))
        return dual, projected

    dual, projected = _map_blocks(local, mesh, operands, (PartitionSpec(), PartitionSpec()))
    return sbp._adjoint_lift(dual, data), sbp._project_lift(projected, pre) if cur else None


def _face_response(g, psi, apar, bessel, vfac, data, *, mesh=None):
    """Return C B^T x only on open faces, with adjacent slots for the volume lift."""
    nsp, nv = g.shape[:2]
    basis = data.mu_basis
    nf, rank = basis.shape[0], basis.shape[-1]
    if not rank:
        return jnp.empty((nsp, nv, rank, nf), jnp.complex128)
    if mesh is not None:
        # exchange only the projected traces across species and mu
        def sample(i):
            row = g[..., i, :, :]
            maxwell = data.maxwell[..., i, :, :]
            if bessel is not None:
                row = row + (vfac[..., 0, :, :] * maxwell * bessel[..., i, :, :]) * apar[i]
            return data.amplitude[..., i, :, :] * (row + maxwell * psi[..., i, :, :])

        values = sbp._face_values(*sbp._traces(sample, data.trace), data)
        return jnp.moveaxis(sbp._face_correction(values, data), 0, -1)

    x = _result((nf, nsp, nv, rank))
    y = _result((nsp, nv, rank, nf))
    faces = ffi.ffi_call("gyaradax.stencil.sbp_faces", (x, y), vmap_method="sequential")
    _, response = faces(
        _complex(g),
        _complex(psi),
        _complex(apar),
        _real(bessel),
        _real(vfac),
        data.amplitude,
        data.maxwell,
        data.trace,
        basis,
        data.face_even_odd if data.face_even_odd is not None else data.face_correction,
        data.face_slot,
    )
    return response


def _landau(h, blocks):
    def contract(matrix, x):
        call = ffi.ffi_call(
            "gyaradax.stencil.sbp_landau", _result(x.shape), vmap_method="sequential"
        )
        return call(matrix, _complex(x))

    return apply_landau(h, blocks, contract=contract)


@dataclass(frozen=True, slots=True)
class VolumeTables:
    """Stage-independent coefficients for a given SBP grid and damping scheme."""

    data: SBPCoefficients[jax.Array]
    damping: float
    volume_damping: float
    coeff: jax.Array
    taps: jax.Array
    spatial: jax.Array
    curvature: jax.Array | None
    peer: jax.Array
    links: jax.Array
    active: jax.Array
    correction_row: jax.Array
    kx: jax.Array
    ky: jax.Array


def prepare_volume(shape, params, pre, collision=CollisionStrategy.OFF) -> VolumeTables:
    nx, ny = shape[-2:]
    data = pre.sbp
    # The open trace has three nonzero weights. CUDA shares its width with the linked halo.
    data = replace(data, trace=jnp.pad(data.trace, (0, CLOSURE_ROWS - len(data.trace))))
    upwind = data.damping == SBPDamping.UPWIND
    damping = params.numerics.parallel_disp / (64 if upwind else 12)
    # the two incident upwind corrections share the window weight
    volume_damping = damping / 2 if upwind else damping

    # cell coefficients omit both Fourier axes
    diss = params.numerics.disp_vp * pre.species.abs_dum2_vp / pre.grid.dvp
    taps = [k + c * diss for k, c in zip(data.skew_taps, VPAR_D4)]
    if collision is CollisionStrategy.FUSED:
        own = collision_centre(pre.collisions.stencil)
        taps[1:4] = [x + y for x, y in zip(taps[1:4], own, strict=True)]
    # The sweep reconstructs samples two planes ahead, so the taps carry that maxwellian.
    taps = jnp.stack([*taps, jnp.roll(data.maxwell, -2, axis=-5)], axis=-1)
    coeff = jnp.stack(
        [
            data.maxwell,
            data.face_scale,
            data.inv_metric * pre.fields.field_vp,
            params.physics.drive_scale * pre.species.drive_per_ky,
            pre.species.drift_x,
            pre.species.drift_y,
        ],
        axis=-1,
    )
    links = _links(data)
    spatial, curvature, peer = _spatial_weights(data, damping)
    return VolumeTables(
        data=data,
        damping=damping,
        volume_damping=volume_damping,
        coeff=coeff,
        taps=taps,
        spatial=spatial,
        curvature=curvature,
        peer=peer,
        links=links,
        active=data.active.astype(jnp.int32),
        correction_row=data.correction_row,
        kx=jnp.broadcast_to(pre.grid.kx_b.reshape(nx, 1), (nx, ny)),
        ky=jnp.broadcast_to(pre.grid.ky_b.reshape(1, ny), (nx, ny)),
    )


class VolumeLayout(IntEnum):
    """Strip layout of the volume sweep, matching ``stencil::TileLayout`` in the kernels."""

    AUTOMATIC = 0
    COMPACT = 1
    WIDE = 2


def volume(
    g,
    fields,
    moments,
    params,
    pre,
    *,
    mixed,
    collision: CollisionStrategy,
    mesh=None,
    rk=None,
    measure=None,
    layout: VolumeLayout = VolumeLayout.AUTOMATIC,
):
    """Apply the SBP volume operator or advance one RK stage with outgoing moments.

    The stencil reads physical f. For mixed inputs the sweep converts g on
    load and the open-face solve converts only the rows in the trace.
    ``layout`` selects the strip layout; the default lets the dispatcher choose.
    """
    phi, apar, bpar = fields
    tables = prepare_volume(g.shape, params, pre, collision)
    data, links = tables.data, tables.links
    nv, nmu, ns, nx, ny = g.shape[-5:]
    origin = data.origin
    # mixed and physical inputs coincide at the origin
    rate = None
    if origin is not None:
        rate = origin_rate(g, params, origin, landau=_landau)
    nsp = g.shape[0] if g.ndim == 6 else 1
    g6 = _complex(g).reshape(nsp, nv, nmu, ns, nx, ny)
    q, t, speed_q, conserved = moments
    psi = sbp._gyro_field(phi, bpar, pre)
    has_apar = apar is not None
    bessel = pre.species.bessel if has_apar else None
    vfac = pre.fields.apar_chi_vfac if has_apar else None
    skin_bessel = bessel if mixed and has_apar else None
    skin_vfac = vfac if mixed and has_apar else None
    if collision is CollisionStrategy.FUSED:
        coll = neighbour_table(pre.collisions.stencil, data.maxwell if has_apar else None, g6.shape)
    elif collision in (CollisionStrategy.JAX, CollisionStrategy.CUDA):
        f = g_to_f(g, apar, params, pre) if mixed else g
        if collision is CollisionStrategy.CUDA:
            coll = native.collision_rhs(mesh, f, pre, conserved)
        else:
            coll = collision_term(f, pre.collisions, mesh, conserved)
    elif collision is CollisionStrategy.OFF:
        coll = _complex(None)
    else:
        raise ValueError(f"Unsupported SBP collision strategy {collision}")

    prev = acc = bracket = None
    c_acc = c_stage = 0.0
    if rk is not None:
        prev, acc, bracket, c_acc, c_stage = rk

    defer = c_acc is None
    if defer:
        c_acc = 0.0

    if data.damping == SBPDamping.UPWIND:
        ol, on = _upwind_corrections(g6, psi, apar, skin_bessel, skin_vfac, data, links, mesh)
        up = (data.volume_basis, ol, on)
    else:
        up = (_real(None), _complex(None), _complex(None))
    adjoint, projected = _field_lifts(
        q if speed_q is None else speed_q, t, psi, pre, tables.curvature, links, mesh
    )
    response = _face_response(g6, psi, apar, skin_bessel, skin_vfac, data, mesh=mesh)
    cell = velocity_axes(g)
    full = velocity_axes(g6)
    fused = collision is CollisionStrategy.FUSED
    conserve = fused and conserved is not None
    inputs = (
        (g6, full),
        (_complex(psi), cell),
        (_complex(_streaming_fields(psi, data, tables.damping)), (None, *cell)),
        (_complex(adjoint), cell),
        (_complex(projected), cell),
        (_complex(apar), ()),
        (response, ("sp",)),
        (coll, full if fused else cell),
        (_complex(prev), cell),
    )
    aliases = rk_aliases(len(inputs), g, prev, acc, bracket)
    weights = parseval = dpsi = dapar = None
    partial_shape = ()
    if measure is not None:
        metric = measure.metric
        partial_shape = library.sbp_partials(nx * ny, measure.stage)
        weights = jnp.stack((metric.cell_mass, metric.cell_level), axis=-1)
        parseval = jnp.broadcast_to(metric.parseval.reshape(1, ny), (nx, ny))
        if measure.stage == 3:
            dphi, dapar, dbpar = jax.tree.map(
                lambda b, c: (c - b) / 3, tuple(measure.second_fields), tuple(fields)
            )
            dpsi = sbp._gyro_field(dphi, dbpar, pre)
    delta = measure is not None and not defer
    operands = inputs + (
        (_complex(acc), cell),
        (_complex(bracket), cell),
        (_real(bessel), cell),
        (_real(vfac), cell),
        (_real(pre.fields.apar_v_weight if has_apar and rk is not None else None), full),
        (_real(pre.fields.apar_gyro_weight if has_apar and rk is not None else None), full),
        (tables.coeff, cell),
        (tables.taps, cell),
        (tables.spatial, (None, *cell)),
        (data.velocity_envelope, cell),
        (_real(data.speed_v), ()),
        (data.trace, ()),
        (_real(pre.fields.field_vp if rk is not None else None), ()),
        (tables.kx, ()),
        (tables.ky, ()),
        (pre.grid.hyper, ()),
        (jnp.asarray([tables.volume_damping, c_acc, c_stage], jnp.float64), ()),
        (links, ()),
        (tables.active, ()),
        (tables.correction_row, ()),
        (tables.peer, cell),
        (data.mu_basis, (None, "sp", "mu")),
        (_complex(rate), cell),
        (data.face_slot, ()),
        (up[0], ("sp", "mu")),
        (up[1], ("sp",)),
        (up[2], ("sp",)),
        (_real(weights), cell),
        (_real(parseval), ()),
        (_complex(dpsi), cell),
        (_complex(dapar), ()),
        (_real(conservation_table(pre.collisions, g.shape) if conserve else None), full),
        (
            _complex(conserved.reshape(2, nsp, ns, nx, ny) if conserve else None),
            (None, "sp"),
        ),
    )
    enabled = (
        not defer,
        prev is not None,
        rk is not None,
        rk is not None,
        rk is not None and speed_q is not None,
        rk is not None and has_apar,
        delta,
        delta and has_apar,
        rk is not None and conserve,
        rk is not None and conserve,
    )

    def sweep(*args):
        shape = args[0].shape[-g.ndim:]
        moment = (*shape[:-5], 1, *shape[-4:])
        out = tuple(_result(shape if i < 2 else moment, on) for i, on in enumerate(enabled))
        partials = (*shape[:-5], shape[-4], ns, *partial_shape) if partial_shape else (0,)
        call = ffi.ffi_call(
            "gyaradax.stencil.sbp_volume",
            (*out, jax.ShapeDtypeStruct(partials, jnp.float64)),
            vmap_method="sequential",
            input_output_aliases=aliases,
        )
        return call(
            *args,
            mixed=np.int32(mixed and has_apar),
            has_coll=np.int32(fused),
            layout=np.int32(VolumeLayout(layout)),
        )

    specs = tuple(PartitionSpec(*cell) if on else PartitionSpec() for on in enabled)
    partial_axes = tuple(a for a in cell if a != "vp") if partial_shape else ()
    specs += (PartitionSpec(*partial_axes),)
    total, stage, charge, dual, speed, current, density, flow, momentum, energy, partials = (
        _map_blocks(sweep, mesh, operands, specs)
    )
    if rk is None:
        return total
    if conserved is not None:
        if conserve:
            totals = jnp.stack((momentum, energy)).sum(axis=-4, keepdims=True)
            conserved = group_moments(totals, pre.collisions.self_groups)
        else:
            conserved = conserved_moments(total if prev is None else stage, pre.collisions)
    sums = (charge, dual, speed if speed_q is not None else None, conserved)
    ampere = (
        jnp.sum(current.reshape(nsp, nmu, ns, nx, ny), axis=(0, 1)) if apar is not None else None
    )
    measurement = None
    if partial_shape:
        rates = jnp.moveaxis(partials.sum(axis=(-3, -2)), -1, 0)
        conjugates = []
        if delta:
            axes = tuple(range(g.ndim - 3))
            conjugates.append(jnp.sum(pre.species.bessel * density, axis=axes))
            if has_apar:
                conjugates.append(jnp.sum(bessel * flow, axis=axes))
            if bpar is not None:
                conjugates.append(jnp.sum(pre.fields.bpar_chi_factor * density, axis=axes))
        measurement = rates, tuple(conjugates)
    return (
        None if defer else total,
        stage if prev is not None else None,
        (sums, ampere),
        measurement,
    )
