"""Independent Maxwellian Hermite–Laguerre Galerkin reference for C4–C7.

Two unit-density, singly charged species at unit temperature. All integrations
are over R^3. No production collision coefficients or velocity grids are used.
"""

from functools import cache, lru_cache
from math import comb, factorial, sqrt

import numpy as np
from scipy.linalg import block_diag, eigh, null_space
from scipy.special import eval_hermitenorm, eval_laguerre


def modes(order):
    return [(d - 2 * j, j) for d in range(order + 1) for j in range(d // 2 + 1)]


def basis(order, z, r):
    """Orthonormal for exp(-z²-r²) d³u / pi^(3/2)."""
    return np.stack(
        [
            eval_hermitenorm(i, np.sqrt(2) * z) / sqrt(factorial(i)) * eval_laguerre(j, r**2)
            for i, j in modes(order)
        ],
        axis=-1,
    )


@cache
def gradients(order):
    """Expand Laguerre in Cartesian Hermites, then use He_n' = n He_(n-1)."""
    terms = []
    for col, (k, j) in enumerate(modes(order)):
        for l in range(j + 1):
            index = [2 * l, 2 * (j - l), k]
            coef = (-0.5) ** j * sqrt(comb(2 * l, l) * comb(2 * (j - l), j - l))
            for axis, n in enumerate(index):
                if n:
                    power = index.copy()
                    power[axis] -= 1
                    terms.append((col, axis, *power, coef * sqrt(n)))
    data = np.array(terms).T
    return data[:-1].astype(int), data[-1]


def gaussian(order, a, b, same, u):
    """Normalized coefficients of exp(delta*t*s - u²*(a*t+b*s)²/2).

    Return the generating function multiplied by (a*t+b*s)^j for j=0,1,2.
    """
    base = np.zeros((order, order))
    base[0, 0] = 1
    for i in range(2, order):
        base[i, 0] = -u * u * a * a * sqrt((i - 1) / i) * base[i - 2, 0]
    for j in range(1, order):
        base[:, j] = -u * u * b * b * sqrt((j - 1) / j) * base[:, j - 2]
        base[1:, j] += (same - u * u * a * b) * np.sqrt(np.arange(1, order) / j) * base[:-1, j - 1]

    def multiply(x):
        y = np.zeros_like(x)
        factor = np.sqrt(np.arange(1, order))
        y[1:] += a * factor[:, None] * x[:-1]
        y[:, 1:] += b * factor * x[:, :-1]
        return y

    first = multiply(base)
    return np.array([base, first, multiply(first)])


@lru_cache(maxsize=24)
def tensor(order, a, b, same):
    """Average two basis gradients contracted with U(W) for standard normal W.

    a and b are the signed correlations of the two arguments with W.
    Gaussian integration of (I-2t² WWᵀ) exp(-t² |W|²) from 0 to infinity,
    with u=sqrt(2)t/sqrt(1+2t²), leaves (1-u²)(I-u² ddᵀ), d=a*x+b*y,
    times the generating function. The remaining integrand is polynomial.
    """
    (cols, axis, *indices), coef = gradients(order)
    n = len(modes(order))
    equal = axis[:, None] == axis
    powers = [(axis[:, None] == i).astype(int) + (axis == i) for i in range(3)]
    result = np.zeros_like(equal, dtype=float)
    nodes, weights = np.polynomial.legendre.leggauss(order + 2)
    for u, weight in zip((nodes + 1) / 2, weights / 2):
        terms = gaussian(order, a, b, same, u)
        isotropic = equal.astype(float)
        dyad = np.ones_like(result)
        for k, power in zip(indices, powers):
            isotropic *= terms[0, k[:, None], k]
            dyad *= terms[power, k[:, None], k]
        result += weight * (1 - u * u) * (isotropic - u * u * dyad)
    transform = np.eye(n)[cols] * coef[:, None]
    return np.sqrt(2 / np.pi) * (transform.T @ result @ transform)


def couplings():
    # Unit keV, unit reference density in 10^19 m^-3, ion-ion frequency set to 1.
    lii = 17.3 - 0.5 * np.log(0.2)
    lie = 14.8 - 0.5 * np.log(0.1)
    lee = 14.9 - 0.5 * np.log(0.1)
    return np.sqrt(2) * np.array([[lii, lie], [lie, lee]]) / lii


def rates(me):
    """Initial decay of relative flow and temperature difference, per unit nu."""
    sigma = sqrt(1 + 1 / me)
    drag = couplings()[0, 1] * (2 / 3) * sqrt(2 / np.pi) / sigma
    return np.array([drag * sigma**2, 4 * drag / (1 + me)])


def stiffness(order, me):
    n = len(modes(order))
    mat = np.zeros((2 * n, 2 * n))
    speed = [1.0, 1 / sqrt(me)]
    for i, x in enumerate(speed):
        for j in range(i, 2):
            y = speed[j]
            sigma = np.hypot(x, y)
            a, b = x / sigma, -y / sigma
            scale = couplings()[i, j] / sigma / (2 if i == j else 1)
            p, q = slice(i * n, (i + 1) * n), slice(j * n, (j + 1) * n)
            mat[p, p] += scale * x * x * tensor(order, a, a, True)
            mat[q, q] += scale * y * y * tensor(order, b, b, True)
            cross = scale * x * y * tensor(order, a, b, False)
            mat[p, q] -= cross
            mat[q, p] -= cross.T
    return (mat + mat.T) / 2


def launches(order, me):
    """C4 zero total momentum, C5 zero net energy, C7 mixed higher moments."""
    e = np.eye(len(modes(order)))

    def mode(k, j):
        return e[modes(order).index((k, j))]

    drift = mode(1, 0)
    temp = mode(2, 0) / sqrt(2) - mode(0, 1)
    stress = sqrt(2) * mode(2, 0) + mode(0, 1)
    heat = sqrt(1.5) * mode(3, 0) - mode(1, 1)
    flow = np.r_[sqrt(me) * drift, -drift]
    thermal = np.r_[temp, -temp]
    mixed = (
        0.25 * flow
        + 0.4 * thermal
        + np.r_[stress + 0.5 * heat + 0.2 * mode(4, 0), -0.5 * stress + heat - 0.3 * mode(2, 1)]
    )
    return np.stack([flow, thermal, mixed], axis=1)


def relaxation(matrix, me, order, times):
    initial = launches(order, me)
    values, vectors = eigh(matrix)
    if np.max(abs(values[:4])) > 1e-10 or values[4] <= 0:
        raise ArithmeticError("Unexpected continuum null space")
    return vectors @ (np.exp(-times[:, None, None] * values[:, None]) * (vectors.T @ initial))


def acoustics(matrix, me, order):
    """Project onto zero charge and current at k_parallel v_Ti=1."""
    idx = modes(order)
    size = len(idx)
    stream = np.zeros((size, size))
    for k, (i, j) in enumerate(idx):
        if i:
            stream[k, idx.index((i - 1, j))] = sqrt(i / 2)
    stream += stream.T
    e = np.eye(size)
    charge = np.r_[e[0], -e[0]]
    current = np.r_[e[1], -e[1] / sqrt(me)]
    q = null_space(np.stack([charge, current]))
    adv = block_diag(stream, stream / sqrt(me))
    return q, q.T @ matrix @ q, q.T @ adv @ q
