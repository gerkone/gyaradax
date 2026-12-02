"""Finite-gyroradius ion-acoustic initial value test, Maxwellian m=1 launch."""
import argparse
from pathlib import Path

import numpy as np


def run(case, k, ns, directory, gpu):
    path = directory / f"slab-{case}-{k:g}-{ns}"
    if case == "gyaradax":
        from electrostatic_slab import E1Slab, geometry, itg, register_geometry_model
        register_geometry_model(E1Slab())
        itg(geometry(ns, 128, 24, k), Path(str(path) + ".npz"), None, drives=[0.])
        return
    import cgyro as cg
    d = cg.iaw_deck(1., k, dict(n_theta=ns, n_xi=ns, n_energy=ns, e_max=24),
                    dict(dt=.0125, t_end=10., print_dt=.1))
    # Straight-field limit at fixed qR, m=1 and finite radial wavenumber.
    d.update(EQUILIBRIUM_MODEL=1, Q=1e-6, RMAJ=1e6, RMIN=.001,
             KY=k/(2*np.pi*np.sqrt(2)), HIPREC_FLAG=1)
    cg.write_input(path, d)
    # Generate a restart header in finite curvature. A constant zonal seed in
    # the straight limit trips the stock frequency-underflow diagnostic.
    prep = path / "prep"
    cg.write_input(prep, cg.prep_restart_deck({**d, "Q": 1., "RMAJ": 1., "RMIN": .05}))
    cg.run_cgyro(prep, nomp=1, gpu=gpu)
    if not cg.finished(prep):
        raise RuntimeError(prep)
    cg.m1_start(str(path), d, "iaw")
    t0 = cg.write_t0_deck(path, d)
    for folder in (path, t0):
        cg.run_cgyro(folder, nomp=1, gpu=gpu)
        if not cg.finished(folder):
            raise RuntimeError(folder)
    np.testing.assert_array_equal(cg.read_theta(prep), cg.read_theta(path))
    t, y = cg.m1_trace(path)
    np.savez(str(path)+".npz", t=t, y=y)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["gyaradax", "cgyro"])
    p.add_argument("k", type=float)
    p.add_argument("ns", type=int)
    p.add_argument("directory", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    run(**vars(args))
