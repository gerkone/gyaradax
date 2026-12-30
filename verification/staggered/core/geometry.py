"""Geometry on the two parity grids and metric consistency at field line joins."""

import jax.numpy as jnp
import numpy as np

from .interpolation import interpolate


def check_rotation(g, p):
    """Require the equilibrium tensors for every requested flow term."""
    shear = np.any(np.asarray(p.uprim))
    if (shear or np.any(np.asarray(p.vcor))) and g.get("hfun") is None:
        raise ValueError("the flow terms require hfun")
    if shear and (g.get("bt_frac") is None or g.get("rfun") is None):
        raise ValueError("flow shear requires bt_frac and rfun")


def _shared_metric(g, ends):
    """Average two representations of the same metric after pulling back the shear."""
    kx, ky, plus = map(np.asarray, (g["kxrh"], g["krho"], g["ixplus"]))
    i, y = np.nonzero((plus >= 0) & (ky[None, :] != 0))
    if not len(i):
        return ends
    delta = (kx[plus[i, y]] - kx[i]) / ky[y]
    if not np.allclose(delta, delta[0], rtol=1e-12, atol=1e-14):
        raise ValueError("Incompatible shear jumps")
    transform = np.array([[1.0, 0.0], [delta[0], 1.0]])
    inverse = np.linalg.inv(transform)
    left, right = ends[:, [0, 1, 1, 2]].reshape(2, 2, 2)
    joined = (right + transform.T @ left @ transform) / 2
    return np.stack((inverse.T @ joined @ inverse, joined))[:, [0, 0, 1], [0, 1, 1]]


_TURN_FIELDS = ("ints", "sgrid", "efun", "dfun", "gfun", "hfun", "bt_frac", "rfun")


def parity_geometry(g, p):
    """Include the physical face coefficients at both ends of the even storage grid."""
    check_rotation(g, p)
    faces = face_geometry(g)
    if np.all(np.asarray(g["ixminus"]) >= 0):
        return g, faces
    even = dict(g)
    for name in ("bn", "ffun", "little_g", *_TURN_FIELDS):
        if faces.get(name) is not None and np.shape(faces[name])[:1] == (len(g["bn"]) + 1,):
            even[name] = jnp.concatenate((faces[name][:1], g[name], faces[name][-1:]))
    return even, faces


def face_geometry(g):
    """Sample each turn separately so shear never wraps at fixed radial index."""
    n = len(g["bn"])
    out = dict(g)
    u = interpolate(np.arange(n) + 0.5, np.arange(n + 1))
    for name in _TURN_FIELDS:
        if g.get(name) is not None and np.ndim(g[name]) and len(g[name]) == n:
            out[name] = jnp.asarray(np.tensordot(u, np.asarray(g[name]), axes=1))
    f, b = np.asarray(g["ffun"]), np.asarray(g["bn"])
    a, c, d = np.asarray(g["little_g"]).T
    if np.any(f * f[0] <= 0) or np.any(b <= 0) or np.any(d <= 0) or np.any(a * d <= c * c):
        raise ValueError("Invalid equilibrium or perpendicular metric")
    tilt = u @ (c / d)
    diag = np.exp(u @ np.log(d))
    schur = np.exp(u @ np.log(a - c * c / d))
    for name, value in (
        ("bn", np.exp(u @ np.log(b))),
        ("ffun", np.sign(f[0]) * np.exp(u @ np.log(abs(f)))),
        ("little_g", np.stack((schur + diag * tilt**2, diag * tilt, diag), axis=1)),
    ):
        if "face_" + name in g:
            ends = np.asarray(g["face_" + name])
            value[[0, -1]] = _shared_metric(g, ends) if name == "little_g" else ends.mean(axis=0)
        elif np.all(np.asarray(g["ixplus"]) == np.arange(len(g["kxrh"]))[:, None]):
            value[[0, -1]] = value[[0, -1]].mean(axis=0)
        out[name] = jnp.asarray(value)
    return out
