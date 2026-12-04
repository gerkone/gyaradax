"""Score periodic slab potential and pair-density traces against continuum theory."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import hankel
from scipy.optimize import root
from scipy.special import i0e, i1e, wofz


def reference(drive, ky):
    b = ky**2/2
    g = i0e(b)
    c = -0.5 + b*(i1e(b)/g - 1)
    marginal = 2/(g*np.sqrt(-2*c/(2-g)))

    def residual(parts):
        z = complex(*parts)
        plasma = 1j*np.sqrt(np.pi)*wofz(z)
        value = 2 + g*(z*plasma - drive*((z*z+c)*plasma+z))
        return value.real, value.imag

    solution = root(residual, [1., 0.], tol=1e-12)
    if np.linalg.norm(residual(solution.x)) > 1e-10:
        raise ValueError(f"No dispersion root at A={drive}")
    return marginal, complex(*solution.x)


def pole(t, phi, start=9., end=20., rank=5):
    """Select the positive-frequency pole with largest potential residue."""
    y = phi[(t >= start) & (t <= end)]
    window = len(y)//2
    h = hankel(y[:window], y[window-1:])
    v = np.linalg.svd(h, full_matrices=False)[2][:rank].T
    factors = np.linalg.eigvals(np.linalg.lstsq(v[:-1], v[1:], rcond=None)[0])
    residues = np.linalg.lstsq(factors[None, :]**np.arange(len(y))[:, None], y, rcond=None)[0]
    z = 1j*np.log(factors)/np.mean(np.diff(t))
    positive = np.flatnonzero(z.real > 0)
    return z[positive[np.argmax(abs(residues[positive]))]]


def critical_drive(drives, poles):
    # The scan straddles the first crossing on the tracked ion branch.
    crossings, = np.where(np.diff(np.signbit(poles.imag)))
    if len(crossings) != 1:
        raise ValueError(f"Expected one sign change, found {crossings}")
    i = crossings[0]
    return np.interp(0., poles.imag[i:i+2], drives[i:i+2])


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def score(archive, output):
    itg, pair = [], []
    for ns in (16, 32, 64):
        with np.load(archive/f'streaming-{ns}.npz') as s:
            measured = s['density']/s['density'][0]
            spacing = 2*np.pi/ns
            k_eff = (8*np.sin(spacing)-np.sin(2*spacing))/(6*spacing)
            discrete_trace = np.exp(-(k_eff*s['t'])**2/4)
            np.testing.assert_allclose(measured, np.broadcast_to(discrete_trace[:, None], measured.shape),
                                       atol=2e-10, rtol=0)
            np.testing.assert_allclose(s['phi_peak'], 0, atol=1e-12)
            for t, (ion, electron), phi in zip(s['t'], measured, s['phi_peak']):
                target = np.exp(-t*t/4)
                pair.append(dict(ns=ns, t=t, theory=target, ion_real=ion.real,
                                 electron_real=electron.real, phi_peak=phi,
                                 max_complex_error=max(abs(ion-target), abs(electron-target))))
        with np.load(archive/f'scan-{ns}.npz') as scan, np.load(archive/f'twice-{ns}.npz') as twice:
            for i, (name, history) in enumerate(zip(scan['models'], scan['phi'])):
                t = scan['t']
                poles = np.array([pole(t, y) for y in history])
                threshold = critical_drive(scan['drives'], poles)
                drive2 = twice['drives'][i]
                np.testing.assert_allclose(drive2, 2*threshold, atol=1e-10, rtol=0)
                for drive, y in zip([*scan['drives'], drive2], [*history, twice['phi'][i]]):
                    critical, target = reference(drive, scan['ky'])
                    z = pole(t, y)
                    z2 = pole(t, y, 12, 23, 4)
                    np.testing.assert_allclose(z, z2, atol=1e-8, rtol=0)
                    if ns == 64:
                        np.testing.assert_allclose(z, target, atol=4e-4, rtol=0)
                        np.testing.assert_allclose(threshold, critical, atol=0.0015, rtol=0)
                    itg.append(dict(ns=ns, model=name, drive=drive, omega=z.real, gamma=z.imag,
                                    omega_theory=target.real, gamma_theory=target.imag,
                                    fit_window_difference=abs(z2-z), critical_drive=threshold,
                                    critical_theory=critical))
    write(output/'electrostatic-itg.csv', itg)
    write(output/'neutral-streaming.csv', pair)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    score(args.archive, args.output)
