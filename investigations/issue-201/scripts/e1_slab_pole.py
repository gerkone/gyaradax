"""Positive-frequency Landau pole of the spatially discretized, uniform E1 harmonic.

Run with no arguments to emit the weak-polarization scan as CSV.
"""
import csv
import sys

import numpy as np
from scipy.optimize import root
from scipy.special import i0e, wofz


MASS = np.array([1.0, 2.7244e-4])
THERMAL = 1 / np.sqrt(MASS)


def slab_pole(beta, kde, method, ns=64, harmonic=1):
    x = kde**2 * beta / MASS[1]
    b = 0.5 * x * MASS
    # Divide 1 - exp(-b) I0(b) by x before taking the zero-polarization limit.
    loss = np.where(b < 1e-4, 0.5 * MASS * (1 - 0.75*b + 5*b**2/12),
                    (1 - i0e(b)) / (x if x else 1))
    ell = sum(loss)
    weight = i0e(b)
    total = sum(weight)
    theta = 2*np.pi/ns
    phase = harmonic*theta
    k = (8*np.sin(phase) - np.sin(2*phase)) / (6*theta)
    vrms = np.sqrt(np.mean((4*(2*(np.arange(256) + 0.5)/256 - 1))**2))
    nu = 16*np.sin(phase/2)**4 / (12*theta) * vrms * THERMAL
    if method == "theory":
        k = float(harmonic)
        nu = np.zeros(2)
    retain = x*ell / (x*ell + total)
    eta = 0. if method in ("native", "theory") else (1-retain)/total
    mean_nu = nu @ weight / total
    charge_nu = 0. if method == "charge-row" else mean_nu

    def response(omega):
        shifted = omega + 1j*nu
        zeta = shifted / (k*THERMAL)
        B = -weight * (1j*np.sqrt(np.pi)*wofz(zeta)) / (k*THERMAL)
        T = shifted*B - weight
        # q_s / x = T_s h + i B_s c,  c = eta (sum nu_s q_s/x - charge_nu ell).
        matrix = [[sum(T), 1j*sum(B)], [-eta*(nu @ T), 1 - 1j*eta*(nu @ B)]]
        h, c = np.linalg.solve(matrix, [ell, -eta*charge_nu*ell])
        p = T*h + 1j*B*c
        sink = nu @ p - total*c
        residual = 2*omega*beta*(omega*ell + 1j*sink)/k**2 - (1 - x*h)
        return residual, h, p

    def equations(parts):
        value = response(complex(*parts))[0]
        return [value.real, value.imag]

    result = root(equations, [k / np.sqrt(beta * sum(MASS)), 0.], tol=1e-12)
    omega = complex(*result.x)
    residual, h, p = response(omega)
    if abs(residual) > 2e-12 or abs(sum(p)-ell) > 1e-12 or omega.real <= 0:
        raise ValueError((result.message, residual, p))
    return omega, h, p


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["beta", "kde", "method", "omega", "gamma", "force_over_x_re",
                     "force_over_x_im", "qi_over_x_re", "qi_over_x_im", "qe_over_x_re", "qe_over_x_im"])
    for beta in (MASS[1], 0.1*MASS[1]):
        for kde in (0., 0.003, 0.01, 0.03, 0.045597332, 0.069303891, 0.1):
            for method in ("theory", "native", "inverse-r", "charge-row"):
                omega, h, p = slab_pole(beta, kde, method)
                writer.writerow([beta, kde, method, omega.real, omega.imag, h.real, h.imag,
                                 p[0].real, p[0].imag, p[1].real, p[1].imag])
