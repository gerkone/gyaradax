"""Continuum wave references. Frequencies use exp(i k_parallel z - i omega t)."""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.special import erf, i0e, i1e, j0, j1, roots_genlaguerre, roots_laguerre

from gyaradax.interop.case import ELECTRON_MASS_DEUTERIUM as ME
from verification import common as cm
from verification import kinetic as kn

CASES = ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "E1", "E2", "E3", "E4", "C2", "N1")
COLLISION_MODES = ((1, 0, -1), (0, 1, 1), (1, 1, 0), (2, 1, -1), (1, 2, 1))
MOMENTS = ("density", "flow", "Tpar", "Tperp")


@dataclass(frozen=True)
class Model:
    case: str
    k: float
    species: tuple  # mass, signed charge, temperature, density, R/L_n, R/L_T
    adiabatic: float = 0.0  # electron n/T
    beta: float = 0.0
    drift: float = 0.0
    nu: float = 0.0

    @property
    def fields(self):
        if self.case in ("E2", "E3"):
            return ("phi", "apar", "bpar")
        return ("phi", "apar") if self.beta else ("phi",)

    @property
    def channels(self):
        return list(self.fields) + [f"{m}_{i}" for i in range(len(self.species)) for m in MOMENTS]


def marginal(k, te=1.0):
    """Pure slab ITG with k_parallel v_Ti = 1. Return frequency and omega_*Ti."""
    b = k**2 / 2
    g = i0e(b)
    h = 0.5 + b * (1 - i1e(b) / g)
    z = np.sqrt((1 + 1 / te) * h / (1 + 1 / te - g))
    return z, (1 + 1 / te) / (g * z)


def model(case, *, k=None, te=None, me=None, beta=None, drive=None, nu=0.1):
    """Specify a reproducible scan point. Reduced masses keep electron recurrence late."""
    if case not in CASES:
        raise ValueError(f"Unknown wave {case}")
    if te is None:
        te = 3.0 if case == "K3" else 1.0
    if me is not None and case in ("K1", "K4", "K7", "C2"):
        raise ValueError("Adiabatic electrons have no kinetic mass parameter")
    if me is None:
        me = ME if case in ("E1", "E4") else 0.04
    if not np.isfinite([te, me]).all() or min(te, me) <= 0:
        raise ValueError("Mass and temperature must be positive")
    if k is None:
        k = {
            "K4": 0.5,
            "K5": 1.0,
            "K6": 0.5 / np.sqrt(me * te),
            "K7": 0.5,
            "E1": 1.0,
            "E2": 0.2,
            "E3": 0.2,
            "E4": 0.3,
            "N1": 0.1,
        }.get(case, 0.1)
    if beta is None:
        beta = {"E1": me, "E2": 0.1, "E3": 1.0, "N1": 0.25}.get(case, 0.0)
    if drive is not None and case not in ("K4", "K5", "K6", "K7"):
        raise ValueError("Gradient drive applies only to K4 through K7")
    if drive is None:
        drive = {"K4": 1.2, "K5": 8.0, "K6": 1.6, "K7": 8.0}.get(case, 0.0)
    if not np.isfinite([k, te, me, beta, drive, nu]).all() or min(k, te, me) <= 0 or nu < 0:
        raise ValueError("Invalid wave parameters")
    if beta < 0 or (beta > 0) != (case in ("E1", "E2", "E3", "N1")):
        raise ValueError("Only electromagnetic waves require positive beta")
    rn = drive if case == "K5" else 0.0
    rti = drive * marginal(k, te)[1] / k if case == "K4" else 0.0
    if case == "K7":
        rti = drive
    rte = (
        drive * marginal(k * np.sqrt(me * te), 1 / te)[1] / np.sqrt(me * te) / k
        if case == "K6"
        else 0.0
    )
    ions = [(1.0, 1.0, 1.0, 1.0, rn, rti)]
    if case == "K3":
        ions = [(1.0, 1.0, 1.0, 0.8, 0.0, 0.0), (2.0, 2.0, 1.0, 0.1, 0.0, 0.0)]
    ad = case in ("K1", "K4", "K7", "C2")
    if not ad:
        ions.append((me, -1.0, te, 1.0, rn, rte))
    return Model(
        case,
        k,
        tuple(ions),
        1 / te if ad else 0.0,
        beta,
        1.0 if case == "K7" else 0.0,
        nu if case == "C2" else 0.0,
    )


def gyro(k, sp, y):
    """J0 and perpendicular-pressure gyroaverage for y = v_perp^2/v_Ts^2."""
    m, z, t = sp[:3]
    x = k * np.sqrt(m * t * y) / z
    return j0(x), y * np.divide(2 * j1(x), x, out=np.ones_like(x), where=x != 0)


@lru_cache(None)
def quadrature(order):
    y, wy = roots_laguerre(order)
    u, wu = roots_genlaguerre(order, -0.5)
    return y, wy, u, wu / np.sqrt(np.pi)


def response(model, w, order=48, *, kpar=None):
    """Field residual and gyroaveraged physical f moments, one column per field.

    Landau-contour integration in x=v_parallel/v_Ts, Laguerre in y. For K7
    integrate x^2 as well, valid only above the magnetic drift branch cut.
    """
    if kpar is None:
        kpar = 0.0 if model.drift else 1.0
    if kpar < 0:
        raise ValueError("Expected nonnegative parallel wavenumber")
    nf = len(model.fields)
    matrix = np.diag([-model.adiabatic, model.k**2, 1.0])[:nf, :nf].astype(complex)
    moments = []
    y, wy, u, wu = quadrature(order)
    for sp in model.species:
        m, z, t, n, rn, rt = sp
        v = np.sqrt(t / m)
        j, b = gyro(model.k, sp, y)
        a = model.k * t / z
        if model.drift or kpar == 0:
            d = model.k * model.drift * t / z * (u[:, None] + y / 2)
            numerator = w - a * (rn + rt * (u[:, None] + y - 1.5))
            shift = kpar * v * np.sqrt(u[:, None])
            plus = numerator / (w - d - shift)
            minus = numerator / (w - d + shift)
            h = (plus + minus) / 2
            odd = (plus - minus) / 2
            integrals = [wu @ h, (np.sqrt(u) * wu) @ odd, (u * wu) @ h, (u**1.5 * wu) @ odd]
        else:
            xi = w / (kpar * v)
            # L_p = <x^p/(w-v*x)>, using polynomial division.
            L = [-cm.plasma_dispersion(xi) / (kpar * v)]
            for moment in (1, 0, 0.5, 0, 0.75):
                L.append(xi * L[-1] - moment / (kpar * v))
            integrals = [
                (w - a * (rn + rt * (y - 1.5))) * L[p] - a * rt * L[p + 2] for p in range(4)
            ]
        # h/F = (Z/T)(omega-omega_*^T) chi/(omega-v_parallel-omega_d).
        even = np.stack((j, np.zeros_like(j), b * t / z), axis=1)[:, :nf]
        H = []
        for p in range(3):
            hp = even * integrals[p][:, None]
            if nf > 1:
                hp[:, 1] = -2 * v * j * integrals[p + 1]
            H.append(hp * z / t)
        matrix[0, 0] -= n * z**2 / t
        matrix[0] += n * z * (wy * j) @ H[0]
        if nf > 1:
            matrix[1] -= model.beta * n * z * v * (wy * j) @ H[1]
        if nf == 3:
            matrix[2] += model.beta * n * t / 2 * (wy * b) @ H[0]
        f = H[0] - z / t * even
        moments.extend(
            [(wy * j) @ f, (wy * j) @ H[1], (wy * j) @ (2 * H[2] - H[0]), (wy * j * (y - 1)) @ f]
        )
    return matrix, np.array(moments)


def root(model, guess, order=48, *, kpar=None):
    def residual(pair):
        matrix, _ = response(model, complex(*pair), order, kpar=kpar)
        det = np.linalg.det(matrix) / (model.k**2 if model.beta else 1)
        return det.real, det.imag

    return complex(*cm.dispersion_zero(residual, [guess.real, guess.imag]))


def frequency(point):
    """Select the specified branch independently of the measured spectrum."""
    c, k = point.case, point.k
    if c in ("K1", "K2", "K3"):
        te = 1 / point.adiabatic if point.adiabatic else point.species[-1][2]
        w = kn.iaw_root(k, te)
    elif c == "K4":
        w = marginal(k, 1 / point.adiabatic)[0]
    elif c == "K5":
        w = -2 + 0.4j
    elif c == "K6":
        me, _, te = point.species[-1][:3]
        w = (-1.1 + 0.25j) * np.sqrt(te / me)
    elif c == "K7":
        w = 0.5 + 0.6j
    elif c == "E4":
        w = 1 / np.sqrt(point.species[-1][0] * 2 * (1 - i0e(k**2 / 2))) * (1 - 0.001j)
    elif c in ("E1", "E3"):
        w = 1 / np.sqrt(point.beta) * (1 - 1e-4j)
        for kk in np.geomspace(min(0.01, k), k, 24):
            w = root(replace(point, k=kk), w)
    elif c == "E2":
        if point.beta >= 1:
            w = -0.6j / point.beta
        else:
            w = kn.iaw_root(k, point.species[-1][2])
            for beta in np.linspace(0, point.beta, 20)[1:]:
                w = root(replace(point, beta=beta), w)
    else:
        raise ValueError(f"{c} requires a time-domain reference")
    w = root(point, w, 96 if c == "K7" else 48)
    if c == "E2" and point.beta >= 1 and (abs(w.real) > 1e-8 or w.imag >= 0):
        raise ValueError("Expected the purely damped compressive branch")
    if c == "K7" and (w.imag <= 0 or abs(w - root(point, w, 160)) > 1e-8):
        raise ValueError("K7 requires a resolved growing drift root")
    return w


def polarization(point, w):
    matrix, moments = response(point, w, 96 if point.drift else 48)
    vec = np.linalg.svd(matrix)[2][-1].conj()
    return np.concatenate([vec, moments @ vec])


def distribution(point, w, vp, y):
    """Growing electrostatic eigenmode f/(F phi) on an arbitrary velocity grid."""
    if point.beta:
        raise ValueError("Expected an electrostatic instability")
    if w.imag <= 0:
        raise ValueError("A damped Landau pole is not a velocity eigenfunction")
    out = []
    for sp in point.species:
        m, z, t, _, rn, rt = sp
        j, _ = gyro(point.k, sp, y)
        v = np.sqrt(t / m) * vp
        drive = point.k * t / z * (rn + rt * (vp**2 + y - 1.5))
        drift = point.k * point.drift * t / z * (vp**2 + y / 2)
        resonance = drift if point.drift else v
        out.append(z / t * j * (resonance - drive) / (w - resonance))
    return np.array(out)


def pitch_trace(point, times, order=40, substeps=4):
    """C2 potential via a Legendre propagator and scalar Volterra equation.

    At fixed speed the pitch operator is diagonal in orthonormal Legendre
    polynomials. Eliminate f by variation of constants, then solve the
    causal integral for phi with a composite trapezoid on a finer time mesh.
    """
    from numpy.polynomial.legendre import leggauss, legvander

    dt = (times[1] - times[0]) / substeps
    nt = (len(times) - 1) * substeps + 1
    free = np.zeros((nt, 4), complex)
    kernel = np.zeros_like(free)
    x, wx = leggauss(order)
    ell = np.arange(order)
    basis = legvander(x, order - 1) * np.sqrt(2 * ell + 1)
    off = ell[1:] / np.sqrt(4 * ell[1:] ** 2 - 1)
    streaming = np.diag(off, 1) + np.diag(off, -1)
    # Resolve the low-speed pitch boundary layer in v rather than v^2.
    speeds = 4 * (1 + x)
    weights = 16 * wx * speeds**2 * np.exp(-(speeds**2)) / np.sqrt(np.pi)
    for v, weight in zip(speeds, weights, strict=True):
        perp = v**2 * (1 - x**2)
        moment = np.stack((np.ones_like(x), v * x, 2 * (v * x) ** 2 - 1, perp - 1))
        projection = (moment * wx * j0(point.k * np.sqrt(perp)) / 2) @ basis
        pitch = (
            point.nu
            * ((2 - 1 / v**2) * erf(v) + 2 * np.exp(-(v**2)) / (v * np.sqrt(np.pi)))
            / (4 * v**3)
        )
        operator = -1j * v * streaming - np.diag(pitch * ell * (ell + 1))
        step = expm(dt * operator)
        columns = np.column_stack((np.eye(order)[0], -1j * v * streaming @ projection[0]))
        for i in range(nt):
            a, b = (projection @ columns).T
            free[i] += weight * a
            kernel[i] += weight * b
            columns = step @ columns
    diag = 1 + point.adiabatic - i0e(point.k**2 / 2)
    phi = free[:, 0] / diag
    # Only the density kernel vanishes at zero lag. Solve phi first,
    # then use its corrected endpoint in the parallel flow integral.
    for i in range(1, nt):
        free[i] += dt * (phi[i - 1 : 0 : -1] @ kernel[1:i] + kernel[i] * phi[0] / 2)
        phi[i] = free[i, 0] / diag
        free[i] += dt * kernel[0] * phi[i] / 2
    return np.column_stack((phi, free))[::substeps]


def collision_modes(point, times, amplitude):
    """N1 weak RMHD solution for equal primary Fourier coefficients.

    psi = 2 v_A A_parallel. Integrate the quadratic forcing in each
    Elsasser component of the two tertiary modes, retaining secular terms.
    """
    va = 1 / np.sqrt(point.beta)
    t = np.asarray(times)
    phase = np.exp(-1j * va * t)
    pump = amplitude * phase
    q = point.k**2 * amplitude**2 / (1j * va)
    secondary = q * (1 - phase**2)
    modes = [(pump, -pump), (pump, pump), (np.zeros_like(pump), secondary)]
    for sign in (-1, 1):
        # (2,1,-1) and (1,2,+1). Vorticity forcing has factor (2-1)/5.
        phi, psi = 0j, 0j
        for pol in (-1, 1):
            speed = pol * sign

            def integral(harmonic, speed=speed):
                delta = (harmonic - speed) * va
                return t if delta == 0 else -np.expm1(-1j * delta * t) / (1j * delta)

            source = point.k**2 * amplitude * q * (0.2 - pol * sign)
            component = source * phase**speed * (integral(1) - integral(3)) / 2
            phi += component
            psi += pol * component
        modes.append((phi, psi))
    return np.array(modes).transpose(2, 0, 1)
