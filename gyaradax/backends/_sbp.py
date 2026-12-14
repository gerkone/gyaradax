"""Reduced SBP solves and inputs to the CUDA velocity sweep."""

import jax
import jax.numpy as jnp
from jax import ffi

from gyaradax.operators import sbp_parallel as sbp
from gyaradax.operators.collisions import collision_term, collisions_on
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.sbp_landau import apply_landau
from gyaradax.operators.sbp_origin import origin_rate
from gyaradax.operators.stencils import VPAR_D4


def _adjoint_weights(data, nv):
    """Expand the odd weights once for a sweep in increasing velocity order."""

    def expand(w):
        if "paired_vp" not in data:
            return w
        centre = jnp.zeros_like(w[..., : nv % 2, :, :, :, :])
        return jnp.concatenate((-jnp.flip(w, axis=-5), centre, w), axis=-5)

    return jnp.stack([expand(data[key]) for key in ("t_open", "t_link")])


def _spatial_weights(data, damping):
    """Fold the local SAT into Q in difference form, keeping peer taps separate."""
    velocity = data["velocity"]
    trace = data["trace"]
    ns = len(data["norm"])
    i = jnp.arange(ns)
    left = i < ns // 2
    normal = jnp.where(left, -1.0, 1.0)[:, None, None]
    dist = jnp.minimum(i, ns - 1 - i)
    r = jnp.where(dist < len(trace), trace[dist], 0)[:, None, None]
    lift = r * data["face_scale"]
    source = r * data["amplitude"]
    # On a five-row block the two trace supports are only two rows apart.
    wide = velocity * data["stream_taps"][4] if "wide" in data else jnp.zeros_like(lift)
    rows, curvature = [], []
    for link in (-1, 0):
        edge = jnp.full((1, 1), link)
        block = dict(data, minus=edge, plus=edge)
        taps = sbp._spatial_taps(block, damping)
        curvature.append(
            jnp.stack([c * data["inv_mu"] for c in sbp._curvature_taps(block)], axis=-1)
        )
        # Subtracting nV/2 cancels the symmetric endpoint in Q. Open
        # ends additionally lose |V|/2. Restore the modified row sum.
        local = -0.5 * (normal * velocity + (abs(velocity) if link < 0 else 0)) * lift
        centre = velocity * data["stream_sum"] + local * source
        folded = []
        for d, tap in zip((-2, -1, 1, 2), taps):
            delta = local * jnp.roll(source, -d, axis=-3)
            same_end = (i + d >= 0) & (i + d < ns) & (left == (i + d < ns // 2))
            delta = jnp.where(same_end[:, None, None], delta, 0)
            folded.append(tap + delta)
            centre += delta
        rows.append(jnp.stack((centre, *folded, wide), axis=-1))
    # Only linked ends need the opposite trace, ordered from the end inward.
    peer = jnp.stack(
        [
            0.5
            * normal
            * velocity
            * lift
            * jnp.where(
                left[:, None, None], source[..., -1 - t, None, :, :], source[..., t, None, :, :]
            )
            for t in range(len(trace))
        ],
        axis=-1,
    )
    return jnp.stack(rows), jnp.stack(curvature), peer


def _streaming_fields(psi, data):
    """Apply the folded SAT to the gyroaveraged field for each velocity sign."""
    trace = data["trace"]
    ns = len(data["norm"])
    x = data["sat_source"] * psi
    left, right = sbp._traces(lambda i: x[..., i, :, :], trace)
    minus, plus = data["minus"], data["plus"]
    # At a link, take the gyroaverage on the source side before gathering.
    lo = 0.5 * (left - sbp._linked(right, minus))
    hi = 0.5 * (sbp._linked(left, plus) - right)
    field = sbp._streaming_field(psi, data)

    def signed(negative):
        l = jnp.where(minus >= 0, lo, left if negative else 0)
        h = jnp.where(plus >= 0, hi, 0 if negative else -right)
        return field + data["sat_lift"] * sbp._lift(l, h, trace, ns)

    return jnp.stack((signed(False), signed(True)))


def _real(x):
    return jnp.empty(0, jnp.float64) if x is None else jnp.asarray(x, jnp.float64)


def _complex(x):
    return jnp.empty(0, jnp.complex128) if x is None else jnp.asarray(x, jnp.complex128)


def _result(dims, enabled=True):
    return jax.ShapeDtypeStruct(dims if enabled else (0,), jnp.complex128)


def _links(data):
    ny = data["plus"].shape[-1]
    links = jnp.stack([data["minus"], data["plus"]]).astype(jnp.int32)
    return jnp.where(links < 0, -1, links * ny + jnp.arange(ny, dtype=jnp.int32))


def _upwind_project(g, psi, apar, skin, data, links):
    """Project complete third differences onto the two incident cell bases."""
    basis = data["volume_basis"]
    out = _result((*g.shape[:2], basis.shape[2], *g.shape[-3:]))
    call = ffi.ffi_call("sbp_upwind_project_ffi", (out, out), vmap_method="sequential")
    return call(
        _complex(g),
        _complex(psi),
        _complex(apar),
        _real(skin),
        data["amplitude"],
        data["maxwell"],
        basis,
        links,
    )


def _upwind_zolotarev(hl, hr, up, links):
    """Apply the pole sum and align both masked corrections with their windows."""
    odd = "coef_o" in up
    paired = "xee_tab" not in up
    # compact order matches Gram and UpwindCfg.phi_table in sbp_upwind.cu
    phi = ("phi_e_d2", "phi_e_sd")
    gram = ("ge_tab", "gbe_tab")
    if odd:
        phi += ("phi_o_d2", "phi_o_sd")
        gram += ("go_tab", "gbo_tab", "xeo_tab")
    if not paired:
        gram += ("xee_tab", "geo_tab", "xoo_tab") if odd else ("xee_tab",)

    def modes(name):
        even = up[name + "_e"]
        return jnp.concatenate((even, up[name + "_o"])) if odd else even

    out = _result(hl.shape)
    call = ffi.ffi_call("sbp_upwind_zolotarev_ffi", (out, out), vmap_method="sequential")
    return call(
        hl,
        hr,
        modes("coef"),
        modes("lam"),
        modes("one_plus"),
        up["omega"],
        jnp.stack([up[key] for key in phi]),
        jnp.stack([up[key] for key in gram]),
        links,
        paired=np.int32(paired),
    )


def _field_lifts(q, t, psi, pre, curvature, links):
    """Contract both local responses before applying the common surface maps."""
    data = pre["sbp"]
    ns, nx, ny = psi.shape[-3:]
    field = _result((len(data["inverse_rows"]), ns, nx, ny))
    contract = ffi.ffi_call("sbp_fields_ffi", (field, field), vmap_method="sequential")
    dual, projected = contract(
        _complex(q),
        _complex(t),
        _complex(psi),
        data["z_response"],
        pre["bessel"],
        _real(pre.get("bpar_chi_factor") if "bpar_mu_weight" in pre else None),
        data["inverse_rows"],
        curvature,
        links,
    )
    return sbp._adjoint_lift(dual, data), sbp._project_lift(projected, pre)


def _face_response(g, psi, apar, skin, data):
    """Return C B^T x only on open faces, with adjacent slots for the volume lift."""
    nsp, nv = g.shape[:2]
    basis = data["mu_basis"]
    nf, rank = basis.shape[0], basis.shape[-1]
    if not rank:
        return jnp.empty((nsp, nv, rank, nf), jnp.complex128)
    x = _result((nf, nsp, nv, rank))
    y = _result((nsp, nv, rank, nf))
    faces = ffi.ffi_call("sbp_faces_ffi", (x, y), vmap_method="sequential")
    _, response = faces(
        _complex(g),
        _complex(psi),
        _complex(apar),
        _real(skin),
        data["amplitude"],
        data["maxwell"],
        data["trace"],
        basis,
        data["face_even_odd"] if "face_even_odd" in data else data["face_correction"],
        data["face_slot"],
    )
    return response


def _landau(h, blocks):
    def contract(matrix, x):
        call = ffi.ffi_call("sbp_landau_ffi", _result(x.shape), vmap_method="sequential")
        return call(matrix, _complex(x))

    return apply_landau(h, blocks, contract=contract)


def volume(g, fields, moments, params, pre, *, mixed, rk=None):
    """Apply the SBP volume operator or advance one RK stage with outgoing moments.

    The stencil reads physical f. For mixed inputs the sweep converts g on
    load and the open-face solve converts only the rows in the trace.
    """
    phi, apar, bpar = fields
    data = pre["sbp"]
    nv, nmu, ns, nx, ny = g.shape[-5:]
    origin = data.get("origin")
    # A_parallel vanishes at the origin, so the mixed and physical inputs coincide.
    rate = None
    if origin is not None:
        rate = origin_rate(g, params, origin, landau=_landau)
    nsp = g.shape[0] if g.ndim == 6 else 1
    shape = (nsp, nv, nmu, ns, nx, ny)
    q, t, speed_q = moments
    psi = sbp._gyro_field(phi, bpar, pre)
    damping = params.disp_par / 12
    skin = pre["g2f_factor"] if mixed and apar is not None else None
    coll = None
    if collisions_on(params, pre):
        coll = collision_term(g_to_f(g, apar, params, pre) if mixed else g, params, pre)

    # Separate the drive from ky so all cell coefficients omit both Fourier axes.
    diss = params.disp_vp * pre["abs_dum2_vp"] / pre["dvp"]
    taps = jnp.stack([k + c * diss for k, c in zip(data["skew_taps"], VPAR_D4)], axis=-1)
    coeff = jnp.stack(
        [
            data["maxwell"],
            data["face_scale"],
            data["inv_metric"] * pre["field_vp"],
            params.drive_scale * pre["drive_per_ky"],
            pre["drift_x"],
            pre["drift_y"],
        ],
        axis=-1,
    )
    links = _links(data)
    wide = data.get("wide", jnp.arange(ns)).astype(jnp.int32)
    prev = acc = extra = None
    plane_scale = c_acc = c_stage = 0.0
    if rk is not None:
        prev, acc, extra, plane_scale, c_acc, c_stage = rk

    defer = c_acc is None
    if defer:
        c_acc = 0.0

    spatial, curvature, peer = _spatial_weights(data, damping)
    # t/M = stream_v * gradient - L F. Add it to the skew action on F
    # to form the complete lift for each link class before the sweep.
    dual = _adjoint_weights(data, nv)
    skew = sum(k * w for k, w in zip(data["skew_taps"], sbp._velocity_window(data["maxwell"])))
    lift = skew + 0.5 * dual * data["inv_metric"]
    spatial = jnp.concatenate((spatial, lift[..., None], dual[..., None]), axis=-1)
    adjoint, projected = _field_lifts(
        q if speed_q is None else speed_q, t, psi, pre, curvature, links
    )
    response = _face_response(g.reshape(shape), psi, apar, skin, data)
    moment = q.shape
    out = (
        _result(g.shape, not defer),
        _result(g.shape, prev is not None),
        _result(moment, rk is not None),
        _result(moment, rk is not None),
        _result(moment, rk is not None and speed_q is not None),
        _result(moment, rk is not None and apar is not None),
    )
    # only pointwise inputs may be overwritten, never the distribution read by halos
    aliases = {}
    # Stage four must be free to write directly into the scan result.
    if prev is not None and acc is not None and acc is not g:
        aliases[9] = 0
    # The unscaled complex64 spectrum cannot alias a complex128 stage.
    if not plane_scale and extra is not None and prev is not None and extra is not g:
        aliases[10] = 1
    call = ffi.ffi_call(
        "sbp_volume_ffi", out, vmap_method="sequential", input_output_aliases=aliases
    )
    total, stage, charge, dual, speed, current = call(
        _complex(g).reshape(shape),
        _complex(psi),
        _complex(_streaming_fields(psi, data)),
        _complex(adjoint),
        _complex(projected),
        _complex(apar),
        response,
        _complex(coll),
        _complex(prev),
        _complex(acc),
        extra if plane_scale else _complex(extra),
        _real(skin),
        _real(pre.get("apar_chi_factor") if apar is not None else None),
        _real(pre.get("apar_weight") if apar is not None and rk is not None else None),
        coeff,
        taps,
        spatial,
        data["velocity_envelope"],
        _real(data.get("speed_v")),
        data["trace"],
        pre["field_vp"],
        jnp.broadcast_to(pre["kx_b"].reshape(nx, 1), (nx, ny)),
        jnp.broadcast_to(pre["ky_b"].reshape(1, ny), (nx, ny)),
        pre["hyper"],
        jnp.asarray([damping, c_acc, c_stage], jnp.float64),
        links,
        data["active"].astype(jnp.int32),
        wide,
        peer,
        data["mu_basis"],
        _complex(rate),
        data["face_slot"],
        plane_scale=plane_scale,
    )
    if rk is None:
        return total
    sums = (charge, dual, speed if speed_q is not None else None)
    ampere = (
        jnp.sum(current.reshape(nsp, nmu, ns, nx, ny), axis=(0, 1)) if apar is not None else None
    )
    return None if defer else total, stage if prev is not None else None, (sums, ampere)
