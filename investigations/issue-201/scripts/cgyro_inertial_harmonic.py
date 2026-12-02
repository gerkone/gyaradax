"""Launch an electron-current harmonic on the stock CGYRO straight-field deck."""
import argparse
import numpy as np
from pathlib import Path

import cgyro as cg


def run(directory, m, ns, gpu):
    beta = .1*cg.MASS_E
    k = .03*np.sqrt(beta/cg.MASS_E)
    d = cg.kaw_deck(beta, k, dict(n_theta=ns, n_xi=96, n_energy=32, e_max=24),
                    dict(dt=.0001/m, t_end=.65/m, print_dt=.001/m))
    d.update(Q=1e-6, RMAJ=1e6, RMIN=.001, EQUILIBRIUM_MODEL=1, HIPREC_FLAG=1,
             KY=k/(2*np.pi*np.sqrt(2)), BETAE_UNIT=beta, COLLISION_MODEL=5)
    path = directory / f"em-cgyro-{m}-{ns}"
    cg.write_input(path, d)
    prep = path / "prep"
    cg.write_input(prep, cg.prep_restart_deck(d))
    cg.run_cgyro(prep, nomp=1, gpu=gpu)
    if not cg.finished(prep):
        raise RuntimeError(prep)
    angle = cg.read_theta(prep)
    energy, pitch = cg.read_vgrid(prep)
    h = np.zeros((2, len(energy), len(pitch), 1, ns), complex)
    h[1] = 1e-6*np.sqrt(2*energy)[:, None, None, None]*pitch[None, :, None, None]*np.exp(1j*m*angle)
    cg.write_restart_h(prep, path, h)
    cg.run_cgyro(path, nomp=1, gpu=gpu)
    if not cg.finished(path):
        raise RuntimeError(path)
    t, a = cg.read_fieldb(path, 1)
    np.savez(directory / (path.name+".npz"), t=t*np.sqrt(2), apar=a[:, 0], angle=angle, harmonic=m)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("m", type=int)
    p.add_argument("ns", type=int)
    p.add_argument("gpu", type=int)
    run(**vars(p.parse_args()))
