"""Audit collision, boundary and total work in the electrostatic midplane experiment."""
import argparse
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigvals, eigvalsh

from midplane_operator import midplane_operator
from gyaradax.backends import create_ops
from gyaradax.core.params import gkparams_from_input_and_geometry
from gyaradax.geometry import create_geometry, geometry_spec_from_input_dat
from gyaradax.io.gkw import parse_input_dat
from gyaradax.operators.collisions import velocity_collision_term
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.eigenvalue import _build_rhs_matvec
from gyaradax.solver.cfl import estimate_linear_timestep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-grid", type=int, nargs=2, metavar=("NVPAR", "NMU"))
    args = parser.parse_args()
    deck = str(Path(__file__).resolve().parents[1] / "configs/midplane_pitch/input.dat")
    grid = parse_input_dat(deck)["gridsize"]
    spec = replace(geometry_spec_from_input_dat(deck), vpar_max=grid["vpmax"])
    if args.velocity_grid:
        spec = replace(spec, nvpar=args.velocity_grid[0], nmu=args.velocity_grid[1])
    geom = create_geometry(spec)
    params = replace(gkparams_from_input_and_geometry(deck, geom), mixed_precision=False)
    native = linear_precompute(geom, params)
    gyro_params = replace(params, coll_gyro_diffusion=True)
    gyro_pre = linear_precompute(geom, gyro_params)
    pre, corrected = midplane_operator(geom, params, native)
    stock = create_ops(pre, backend="jax")
    shape = (spec.nvpar, spec.nmu, 1, 1, 1)
    basis = np.eye(np.prod(shape), dtype=complex)

    def matrix(action):
        return np.column_stack([np.asarray(action(jnp.asarray(v.reshape(shape)))).ravel() for v in basis])

    def diagonal(value):
        return np.diag(np.broadcast_to(value, shape).ravel())

    phi = matrix(lambda f: stock.compute_fields(f, geom, params, pre)[0])
    response = pre["signz0"] / pre["tmp0"] * pre["fmaxwl"] * pre["bessel"]
    h = basis + np.broadcast_to(response, shape).reshape(-1, 1) @ phi
    weights = np.outer(geom["intvp"], geom["intmu"]) * float(geom["bn"][0])
    root = np.sqrt(weights.ravel() / np.asarray(pre["fmaxwl"]).ravel())
    metric = root[:, None] * h / root
    np.testing.assert_allclose(metric, metric.conj().T, atol=1e-14)
    drift = -1j * diagonal(pre["drift_x"] * pre["kx_b"] + pre["drift_y"] * pre["ky_b"]) @ h
    collision = matrix(lambda f: velocity_collision_term(f, params, pre))
    escape = -diagonal(abs(pre["upar"]) / pre["sgr_dist"]) @ h
    old = matrix(_build_rhs_matvec(geom, params, pre, stock))
    new = matrix(_build_rhs_matvec(geom, params, pre, corrected))
    np.testing.assert_allclose(new, drift + escape + collision @ h, atol=2e-12)

    production = matrix(_build_rhs_matvec(geom, params, native, stock))
    production_collision = production - (old - collision)
    gyro = matrix(_build_rhs_matvec(geom, gyro_params, gyro_pre, stock))
    gamma = diagonal(gyro_pre["coll_angular"] * gyro_pre["coll_phase_sq"])
    np.testing.assert_allclose(production_collision, collision @ h, atol=2e-12)
    np.testing.assert_allclose(gyro, production - gamma @ h, atol=2e-12)

    # Pitch scattering differentiates along constant-speed circles. Any
    # isotropic entropy perturbation is a null mode when gyro-diffusion is off.
    fm = np.asarray(pre["fmaxwl"]).ravel()
    speed2 = (np.asarray(geom["vpgr"])[:, None]**2
              + 2 * float(geom["bn"][0]) * np.asarray(geom["mugr"])[None, :]).ravel()
    velocity_generator = root[:, None] * collision / root
    np.testing.assert_allclose(velocity_generator, velocity_generator.conj().T, atol=2e-12)
    spectrum = eigvalsh(velocity_generator)
    nullity = np.count_nonzero(abs(spectrum) < 1e-12 * abs(spectrum[0]))
    print(f"Pitch collision nullity: {nullity}/{len(spectrum)}")
    for power in (1, 2):
        radial = speed2**power
        isotropic = fm * (radial - np.average(radial, weights=weights.ravel() * fm))
        rate = np.vdot(root * isotropic, root * (collision @ isotropic)).real / np.linalg.norm(root * isotropic)**2
        print(f"Isotropic v^{2 * power} work / (2W): {rate:.12g}")

    print("operator,max_work,max_eigenvalue_real")
    for label, generator in (
        ("production collision", production_collision), ("production total", production),
        ("gyro-diffusion control", gyro),
        ("previous collision", collision), ("corrected collision", collision @ h),
        ("previous parallel", old - drift - collision), ("corrected parallel", escape),
        ("previous total", old), ("corrected total", new),
    ):
        scaled = root[:, None] * generator / root
        work = metric @ scaled
        largest = eigvalsh((work + work.conj().T) / 2, metric)[-1]
        print(f"{label},{largest:.12g},{eigvals(scaled).real.max():.12g}")
        if label.startswith("corrected") or label == "production collision":
            assert largest <= 5e-12, (label, largest)

    scaled = root[:, None] * gyro / root
    dt_cfl = min(params.dt, float(estimate_linear_timestep(gyro_pre, params=gyro_params)))
    for dt in dict.fromkeys((params.dt, dt_cfl)):
        step = basis.copy()
        power = basis.copy()
        for order in range(1, 5):
            power = dt / order * scaled @ power
            step += power
        amplification = eigvalsh(step.conj().T @ metric @ step, metric)[-1]
        print(f"Gyro-diffusion control RK4 maximum W(next)/W(now) at dt={dt:.12g}: {amplification:.12g}")
        if dt == dt_cfl:
            assert amplification <= 1



if __name__ == "__main__":
    main()
