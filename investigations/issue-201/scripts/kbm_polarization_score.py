"""Reconstruct the archived CGYRO ion row and score the ion-only FLR ablation."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import i0e, j0

from strong_drive_score import overlap


def cgyro(case):
    # File layouts from cgyro_write_initdata. These two archives use FP64.
    grid = np.loadtxt(case/'out.cgyro.grids')
    nr, nt, ne, nx = grid[3:7].astype(int)
    equilibrium = np.loadtxt(case/'out.cgyro.equilibrium')
    rho = equilibrium[35]
    geometry = np.fromfile(case/'bin.cgyro.geo', dtype=np.float64).reshape(13, nt)
    mid = int(np.argmin(abs(geometry[0])))
    bn, kperp = geometry[[2, 11], mid]
    b = (rho*kperp/bn)**2  # unit ion charge, mass, density and temperature
    energy, w = np.loadtxt(case/'out.cgyro.egrid', max_rows=ne).T
    xi, wx = np.polynomial.legendre.leggauss(nx)
    offset = 11 + nr + nt + ne
    np.testing.assert_allclose(xi, grid[offset:offset+nx], atol=6e-8, rtol=0)
    # cgyro_init_arrays + cgyro_field: w_exi = w_e * w_xi, integral of 1-J0^2.
    argument = np.sqrt(2*b*energy[:, None]*(1-xi**2))
    ion = w @ (1-j0(argument)**2) @ (wx/2)
    omega, gamma = np.loadtxt(case/'out.cgyro.freq')[-1] * equilibrium[1]
    return dict(code='CGYRO', convention='stock', ns=nt, theta=geometry[0, mid],
                b_i=b, continuum=1-i0e(b), ion=ion, gamma=gamma, omega=-omega,
                kinetic_residual='', phi_overlap='')


def score(archive, cg, output):
    rows = [cgyro(cg/case) for case in ('base', 'fine')]
    for ns in (32, 64, 65):
        baseline = np.load(archive/f'paper-{ns}.npz')['fields'][-1, 0]
        for convention in ('paper', 'local-B'):
            with np.load(archive/f'{convention}-{ns}.npz') as data:
                assert str(data['ion_flr']) == convention
                mid = int(np.argmin(abs(data['theta'])))
                theta = data['theta'][mid]
                h = 0.786*theta - data['alpha']*np.sin(theta)
                b = 0.1**2*(1+h*h)
                if convention == 'local-B':
                    b *= (1+.18*np.cos(theta))**2
                theory = 1-i0e(b)
                actual = data['ion_polarization'][mid]
                np.testing.assert_allclose(actual, theory, atol=1e-14)
                lam = np.sqrt(2)*data['rate'][-1]
                err = data['residual'][-1]
                assert err < 1e-6
                rows.append(dict(code='Gyaradax', convention=convention, ns=ns, theta=theta,
                                 b_i=b, continuum=theory, ion=actual, gamma=lam.real,
                                 omega=lam.imag, kinetic_residual=err,
                                 phi_overlap=overlap(baseline, data['fields'][-1, 0])))
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('cgyro', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    score(args.archive, args.cgyro, args.output)
