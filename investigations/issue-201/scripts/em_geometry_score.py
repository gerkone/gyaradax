"""Score the field histories against Miller continuum edges and slab kinetic theory."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import hankel
from scipy.optimize import brentq, root
from scipy.special import erfcx, i0e, i1e, ive, wofz


def miller_frequency(t, z):
    """Linear fit to the cycle numbers of interpolated positive-going crossings."""
    y = z.real if np.linalg.norm(z.real) > np.linalg.norm(z.imag) else z.imag
    ix = np.flatnonzero((t[:-1] >= 0.12) & (y[:-1] <= 0) & (y[1:] > 0))
    if len(ix) < 4:
        raise ValueError("Too few complete Alfvén periods")
    times = t[ix] - y[ix] * np.diff(t)[ix] / (y[ix+1] - y[ix])
    return 2*np.pi / np.polyfit(np.arange(len(times)), times, 1)[0]


def alfven_pole(beta, kx):
    """Howes et al. (2006), eqs. 42–46 and C15, for equal T and unit charges."""
    mass = np.array([1., 2.7244e-4])
    alpha = kx*kx*mass/2
    gyro = i0e(alpha)
    pressure = gyro - i1e(alpha)

    def matrix(w):
        xi = w*np.sqrt(mass)  # k_parallel = 1
        response = 1j*np.sqrt(np.pi)*xi*wofz(xi)
        a = 2 + np.sum(gyro*response)
        b = np.sum(1 - gyro)
        c = np.dot([1., -1.], pressure*response)
        d = 2*np.sum(pressure*response)
        e = pressure[0] - pressure[1]
        return np.array([[a, a-b, c], [a-b, a-b-alpha[0]/(beta*w*w), c+e],
                         [c, c+e, d-2/beta]])

    def residual(x):
        det = np.linalg.det(matrix(complex(*x)))
        return [det.real, det.imag]

    sol = root(residual, [1/np.sqrt(beta), -0.1], tol=1e-11)
    if not sol.success or np.linalg.norm(sol.fun) > 1e-8:
        raise ValueError("Alfvén root failed to converge")
    w = complex(*sol.x)
    vec = np.linalg.svd(matrix(w))[2][-1].conj()
    return w, -vec[1]/(2*w*vec[0]), vec[2]/vec[0]


def fit_polarization(t, signals, start, end, rank):
    """Shared matrix-pencil poles and complex residues for exp(-i omega t)."""
    mask = (t >= start) & (t <= end)
    y = signals[:, mask]
    n = y.shape[1]
    blocks = [hankel(z[:n//2], z[n//2-1:])/np.linalg.norm(z) for z in y]
    vh = np.linalg.svd(np.vstack(blocks), full_matrices=False)[2][:rank]
    # Rows of the data matrices are linear combinations of the time exponentials.
    basis = vh.T
    factors = np.linalg.eigvals(np.linalg.lstsq(basis[:-1], basis[1:], rcond=None)[0])
    poles = 1j*np.log(factors)/np.mean(np.diff(t))
    residues = np.linalg.lstsq(factors[None, :]**np.arange(n)[:, None], y.T, rcond=None)[0]
    # Select the positive-frequency oscillation carrying the largest A_parallel residue.
    pos = np.flatnonzero(poles.real > 1.)
    i = pos[np.argmax(abs(residues[pos, 1]))]
    return poles[i], residues[i, 1]/residues[i, 0], residues[i, 2]/residues[i, 0]


def score(x):
    t, theta = x["t"], x["angle"]
    case = str(x["case"])
    kx, beta = float(x["kx"]), float(x["beta"])
    kappa = float(x["kappa"])
    if case == "miller":
        ellipticity = (kappa**2 - 1)/(kappa**2 + 1)
        for field in ("phi", "apar"):
            frequencies = []
            lower, upper = (np.cos, np.sin) if field == "phi" else (np.sin, np.cos)
            for label, projection, sign in (("lower", lower, -1), ("upper", upper, 1)):
                w = miller_frequency(t, x[field] @ projection(theta))*np.sqrt(beta)
                frequencies.append(w)
                yield field, label, w, 1 + sign*ellipticity/2, 0.01
            # Absolute gap tolerance in units of the unsplit frequency at kappa=1.
            yield field, "gap", frequencies[1]-frequencies[0], ellipticity, max(0.002, 0.05*ellipticity)
        return

    if case == "miller-pressure":
        # Exact Maxwellian moments at each poloidal point, integrated at fixed mu.
        bn = x["bn"]
        alpha = kx**2*x["grad_r_sq"]/(2*bn**2)
        harmonic = np.exp(1j*theta)
        gyro = i0e(alpha)
        pressure = gyro - i1e(alpha)
        second = 1.5*gyro - 2*i1e(alpha) + 0.5*ive(2, alpha)  # Gamma_0''
        b0 = -beta*np.exp(-alpha/2)*harmonic/(bn*(1+2*beta*pressure/bn**2))
        density = harmonic*np.exp(-alpha/2)*(1-alpha/4)
        compression = b0*(3*pressure-alpha*second)/(2*bn)
        phi_dot = -1j*kx*x["drift_r"]*(density+compression)/(1-gyro)
        for field, metric, obs, ref in [
            ("bpar", "initial_profile", x["bpar"][0], b0),
            ("phi", "initial_slope", (-3*x["phi"][0]+4*x["phi"][1]-x["phi"][2])/(2*t[1]), phi_dot),
        ]:
            error = np.max(abs(obs-ref))/np.max(abs(ref))
            yield field, metric+"_max_relative_error", error, 0., 0.01
        return

    proj = np.exp(-1j*theta)/len(theta)
    signals = np.array([x[name] @ proj for name in ("phi", "apar", "bpar")])
    if case == "compression":
        pressure = i0e(kx**2/2)-i1e(kx**2/2)
        initial = -beta*np.exp(-kx*kx/4)/(1+2*beta*pressure)
        decay = -brentq(lambda a: 2*beta*pressure*np.sqrt(np.pi)*a*erfcx(-a)-1, 0., 2.)
        yield "bpar", "initial", signals[2, 0], initial, 0.01*abs(initial)
        for start in (6., 8.):
            mask = t >= start
            rate = np.polyfit(t[mask], np.log(np.abs(signals[2, mask])), 1)[0]
            yield "bpar", f"gamma_from_{start:g}", rate, decay, 0.01*abs(decay)
        return

    theory, apar, bpar = alfven_pole(beta, kx)
    for start, end, rank in [(0.55, 3.5, 8), (0.8, 3.3, 6)]:
        measured, a, b = fit_polarization(t, signals, start, end, rank)
        window = f"_{start:g}_{end:g}"
        for field, label, obs, ref, rtol in [
            ("apar", "omega", measured.real, theory.real, 0.01),
            ("apar", "gamma", measured.imag, theory.imag, 0.05),
            ("apar", "over_phi", a, apar, 0.02), ("bpar", "over_phi", b, bpar, 0.02),
        ]:
            yield field, label+window, obs, ref, rtol*abs(ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    rows = []
    seen = set()
    for path in args.traces:
        with np.load(path) as x:
            run = tuple(x[key].item() for key in ("case", "model", "kappa", "ns", "nv", "nmu"))
            if run in seen:
                parser.error(f"duplicate configuration in {path}: {run}")
            seen.add(run)
            for field, metric, obs, ref, tolerance in score(x):
                err = abs(obs-ref)
                rows.append(dict(case=str(x["case"]), model=str(x["model"]), kappa=float(x["kappa"]),
                                 ns=int(x["ns"]), nv=int(x["nv"]), nmu=int(x["nmu"]), dt=float(x["dt"]),
                                 field=field, metric=metric, measured_re=obs.real, measured_im=obs.imag,
                                 theory_re=np.real(ref), theory_im=np.imag(ref), abs_error=err,
                                 abs_tolerance=tolerance, passed=bool(err <= tolerance)))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    failed = [r for r in rows if not r["passed"]]
    for row in failed:
        print(row)
    print(f"{len(rows)-len(failed)}/{len(rows)} checks pass")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
