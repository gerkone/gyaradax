"""Small periodic slabs for transport and nonlinear interaction experiments."""

import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import GKParams
from verification.sbp_slab import periodic_geometry
from verification.wave_theory import gyro

SPECIES = ((1.0, 1.0, 1.0), (0.16, -1.0, 1.5))


def kinetic_slab(nv, nmu, *, ns=8, width=1, ny=3, electromagnetic=True):
    """Unit magnetic field and metric, distinct radial and binormal spacings."""
    g = periodic_geometry(ns, 2 * width + 1, ny, 0.6 * width, 0.8, nv, nmu, 5.0, 1.0)
    g.update(krho=jnp.linspace(0, 0.8, ny), kymax=0.8, kthnorm=1.0)
    p = kinetic_params(electromagnetic)
    g.update(mas=p.mas, signz=p.signz, tmp=p.tmp, vthrat=p.vthrat, de=p.de)
    return g, p


def kinetic_params(electromagnetic):
    """Undriven two-species plasma with all numerical dissipation disabled."""
    m, z, t = jnp.array(SPECIES).T
    return GKParams(
        backend="jax",
        parallel_closure="sbp_4_2_linked",
        sbp_origin="frozen",
        adiabatic_electrons=False,
        beta=0.01,
        mas=m,
        signz=z,
        de=jnp.ones(2),
        rln=jnp.zeros(2),
        rlt=jnp.zeros(2),
        disp_x=0.0,
        disp_y=0.0,
        sbp_disp=0.0,
        disp_vp=0.0,
        mixed_precision=False,
        tmp=t,
        vthrat=jnp.sqrt(t / m),
        nlapar=electromagnetic,
        nlbpar=electromagnetic,
        non_linear=True,
        sbp_damping="curvature",
    )


def potential_factors(g, k):
    """Continuum coefficients of phi, A_parallel, B_parallel at each velocity."""
    v = np.asarray(g["vpgr"])[:, None]
    y = 2 * np.asarray(g["mugr"])
    factors = []
    for m, z, t in SPECIES:
        j, pressure = gyro(k, (m, z, t), y)
        factors.append(np.broadcast_arrays(j, -2 * np.sqrt(t / m) * v * j, t / z * pressure))
    return np.asarray(factors).transpose(1, 0, 2, 3)


def zonal_triad(g):
    """N3 closed Galerkin system with p=(1,1), q=(1,-1), k=p+q.

    |ix|<=2 and |iy|<=1 discard p-q, k+p and k+q. Keep the three
    positive-x amplitudes. Reality fixes the other three modes.
    """
    from scipy.special import i0e

    v = np.asarray(g["vpgr"])[:, None]
    y = 2 * np.asarray(g["mugr"])
    fm = np.exp(-(v**2) - y) / np.pi**1.5
    initial = np.zeros((3, 2, len(v), len(y)), complex)
    initial[0, 0] = (1 + 0.3j) * fm
    initial[1, 1] = (0.4 - 0.8j) * (y - 0.3) * fm
    radii = np.array([1.0, 1.0, 1.2])
    gyro_phi = np.stack([potential_factors(g, k)[0] for k in radii])
    polarization = sum(z**2 / t * (1 - i0e(0.5 * m * t * (radii / z) ** 2)) for m, z, t in SPECIES)
    weight = np.outer(g["intvp"], g["intmu"])
    charge = np.array([sp[1] for sp in SPECIES])

    def potential(f):
        return np.einsum("asvm,asvm,vm,s->a", f, gyro_phi, weight, charge) / polarization

    def rhs(_, flat):
        f = flat.reshape(initial.shape)
        a, b, c = gyro_phi * potential(f)[:, None, None, None]
        p, q, k = f
        return (
            2
            * 0.6
            * 0.8
            * np.stack(
                [
                    c * q.conj() - b.conj() * k,
                    a.conj() * k - c * p.conj(),
                    b * p - a * q,
                ]
            )
        ).ravel()

    return initial, potential, rhs


def triad_spectrum(f, ns=8):
    """Pack the independent amplitudes into the full production slab."""
    result = np.zeros((*f.shape[1:], ns, 5, 2), complex)
    for (x, y), mode in zip(
        ((3, 1), (1, 1), (4, 0), (0, 0)), (f[0], f[1].conj(), f[2], f[2].conj())
    ):
        result[..., x, y] = mode[..., None]
    return result
