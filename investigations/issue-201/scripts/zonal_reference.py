"""Generate signed zonal potential traces for collisionless Miller benchmarks."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

# q, inverse aspect ratio, radial k in units of 1/rho_thi.
CASES = {"long": (1.3, .05, .025), "orbit": (1.3, .05, .25), "gam": (2.5, .05, .055),
         "candy-q1": (1., .033, .025), "candy-q1.5": (1.5, .033, .025),
         "elongated": (1.3, .05, .025)}


Z3_ELONGATION = {f"z3-k{k:g}": k for k in (1., 1.5, 2., 2.5, 3.)}
ZONAL_CASES = {**CASES, **dict.fromkeys(Z3_ELONGATION, (1.4, .1, .01))}


def elongation(case):
    return 1.6 if case == "elongated" else Z3_ELONGATION.get(case, 1.)


def run_cgyro(directory, case, fine, gpu):
    import cgyro as cg

    q, eps, k = ZONAL_CASES[case]
    path = directory / f"cgyro-{case}-{fine}"
    ns, pitch, energy = (48, 48, 20) if not fine else (64, 80, 32)
    deck = cg.zonal_deck(q, eps, k, dict(n_theta=ns, n_xi=pitch, n_energy=energy, e_max=16),
                         dict(dt=.0125, t_end=100, print_dt=.125), shat=.1592 if case in Z3_ELONGATION else .8, kappa=elongation(case))
    deck.update(HIPREC_FLAG=1)
    cg.write_input(path, deck)
    t0 = cg.write_t0_deck(path, deck)
    for folder in (t0, path):
        if not cg.finished(folder):
            cg.run_cgyro(folder, nomp=1, gpu=gpu)
        if not cg.finished(folder):
            raise RuntimeError(f"CGYRO failed in {folder}")
    t, y = cg.zonal_trace(path)
    np.savez(directory / (path.name + ".npz"), t=t, y=y)


def run_gkw(directory, case, strength):
    import re
    import subprocess
    import common as cm
    from zonal_gam import gkw_zonal_deck

    q, eps, k = ZONAL_CASES[case]
    suffix = "" if strength is None else f"-d{strength:g}"
    path = directory / f"gkw-{case}{suffix}"
    for is_t0, folder in [(True, path / "t0"), (False, path)]:
        deck, ranks = gkw_zonal_deck(q, eps, k, dict(ns=48, nvpar=96, nmu=16, vpmax=4.),
                                    t_end=100, dt_out=.125, dtim=.0125, geom_type="miller",
                                    miller=dict(kappa=elongation(case), delta=0., square=0., skappa=0.,
                                                sdelta=0., ssquare=0., Zmil=0., dRmil=0., dZmil=0.),
                                    cores=4, t0_run=is_t0)
        if strength is not None:
            deck, count = re.subn(r"(?m)^( +disp_par = ).+$", lambda m: m[1]+str(strength), deck)
            assert count == 1
        cm.gkw_write(folder, deck)
        if not cm.gkw_done(folder):
            subprocess.run(["bash", "-c", cm.gkw_command(ranks)], cwd=folder, check=True)
        if not cm.gkw_done(folder):
            raise RuntimeError(folder)
    _, p0, _ = cm.gkw_rhtest(path / "t0")
    t, phi, kx = cm.gkw_rhtest(path)
    ix = np.argmax(kx)
    np.testing.assert_allclose(kx[ix], k, rtol=1e-4)
    np.savez(directory / (path.name+".npz"), t=np.r_[0., t], y=np.r_[1., phi[:, ix]/p0[0, ix]])


def gyaradax_setup(case, fine, nvpar=None, ntheta=None, strength=1., nmu=None, z3_deck=False):
    import jax.numpy as jnp
    from gyaradax.core.params import GKParams
    from gyaradax.geometry import compute_geometry

    q, eps, k = ZONAL_CASES[case]
    ns, nv, nm = (32, 96, 16) if not fine else (48, 160, 24)
    if z3_deck:
        ns, nv, nm = (192, 192, 24) if fine else (128, 128, 16)
    if nmu is not None:
        nm = nmu
    if ntheta is not None:
        ns = ntheta
    if nvpar is not None:
        nv = nvpar
    shear = .1592 if case in Z3_ELONGATION else .8
    geom = compute_geometry(q=q, shat=shear, eps=eps, ns=ns, nkx=3, nky=1, nvpar=nv, nmu=nm,
                            vpar_max=3. if z3_deck else 4., kxmax=k, krhomax=0., Rref=1., geom_type="miller",
                            kappa=elongation(case))
    # Integrate the magnetic moment with sufficient accuracy for the small polarization.
    if not z3_deck:
        nodes, weights = np.polynomial.legendre.leggauss(nm)
        geom.update(mugr=jnp.asarray(7*(1+nodes)), intmu=jnp.asarray(14*np.pi*weights))
        geom["mugr_rms"] = jnp.sqrt(jnp.mean(geom["mugr"]**2))
    p = GKParams(rlt=0., rln=0., disp_par=strength, disp_vp=0., disp_x=0., disp_y=0.,
                 backend="jax", mixed_precision=False, disable_per_ky_norm=True,
                 sgr_dist=geom["sgr_dist"], dvp=geom["dvp"])
    return geom, p


def mirror_difference(f, spacing, stride):
    """Change only the mirror-force derivative spacing, retaining zero exterior values."""
    import jax.numpy as jnp
    from gyaradax.operators.stencils import VPAR_D1

    rows = jnp.arange(f.shape[0])
    def derivative(mult):
        result = jnp.zeros_like(f)
        for offset, weight in zip(range(-2, 3), VPAR_D1):
            if weight:
                index = rows + offset*mult
                valid = (index >= 0) & (index < len(rows))
                index = jnp.where(valid, index, len(rows))
                result += weight*jnp.take(f, index, axis=0, mode="fill", fill_value=0.)
        return result/(mult*spacing)
    return derivative(stride)-derivative(1)


def parallel_difference(f, spacing):
    import jax.numpy as jnp
    # Difference between the 2h and h fourth-order periodic derivatives.
    def antisymmetric_shift(offset):
        return jnp.roll(f, -offset, axis=2) - jnp.roll(f, offset, axis=2)

    def derivative(stride):
        return (8*antisymmetric_shift(stride)-antisymmetric_shift(2*stride))/(12*stride*spacing)
    return derivative(2) - derivative(1)


def run_gyaradax(directory, case, fine, model, nvpar=None, ntheta=None, strength=None,
                 switch_at=None, idisp=2, nmu=None, end=100, step=None, mirror_stride=1,
                 coarse_parallel=None, orbit_control=None, flow_launch=False, orbit_nodes=96,
                 skew_orbit=False, z3_deck=False):
    import jax
    import jax.numpy as jnp
    from centered_square import scalar_square
    from gyaradax.backends import create_ops
    from gyaradax.operators.orbit import orbit_symmetric_part
    from gyaradax.operators.precompute import linear_precompute

    if strength is None:
        strength = .01 if z3_deck else 1.
    geom, p = gyaradax_setup(case, fine, nvpar, ntheta, strength, nmu, z3_deck)
    p = replace(p, idisp=idisp)
    ns = len(geom["sgrid"])
    nv = len(geom["vpgr"])
    k = ZONAL_CASES[case][2]
    native = linear_precompute(geom, p)
    pre = native
    if model != "native":
        p = replace(p, disp_par=0.)
        pre = linear_precompute(geom, p)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    assert np.all(np.asarray(pre["par_stencil_class"]) == 2)
    assert np.isclose(geom["kxrh"][-1], k)
    ints = geom["ints"][:, None, None]
    response = pre["fmaxwl"] * pre["bessel"]
    weight = pre["phi_weight"]
    mass = 1/(abs(geom["ffun"])[:, None, None]*pre["fmaxwl"])
    kappa = strength*native["abs_dum2_par"]/(12*pre["sgr_dist"])
    # Q = diag(2-Gamma0) - 1 <.>. Add W R before inverting with Sherman-Morrison.
    gamma = pre["phi_gamma"].reshape(ns, 3, 1)
    diagonal = 2-gamma + jnp.sum(weight*response, axis=(0, 1))
    density_launch = pre["fmaxwl"] if z3_deck else response
    f = density_launch * jnp.array([1., 0., 1.], dtype=jnp.complex128)[None, :, None]

    if flow_launch:
        # Conjugate radial harmonics, identical launch charge, added parallel flow.
        signs = jnp.array([-1., 0., 1.])[None, None, None, :, None]
        f = f * (1 + 1j * geom["vpgr"][:, None, None, None, None] * signs)

    def field(f):
        return ops.compute_fields(f, geom, p, pre)[0]

    def potential_from_h(h):
        a = jnp.sum(h*weight, axis=(0, 1))/diagonal
        mean = jnp.sum(ints*a, axis=0)/(1-jnp.sum(ints/diagonal, axis=0))
        return a + mean/diagonal

    def inverse_energy(raw):
        return raw - response*potential_from_h(raw)

    def square(f):
        return inverse_energy(scalar_square(f, mass, kappa, periodic=True))

    if skew_orbit or orbit_control:
        metric = (mass * geom["intvp"][:, None, None, None, None]
                  * geom["intmu"][None, :, None, None, None])
    if skew_orbit:
        if coarse_parallel or mirror_stride != 1:
            raise ValueError("The skew orbit correction requires both centered derivatives at unit stride")
        symmetric = orbit_symmetric_part(pre, metric, response, potential_from_h, 1.)

    diagnostics = {}
    if orbit_control:
        from zonal_orbit_moment import orbit_moment

        invariant = jnp.asarray(orbit_moment(geom, k, orbit_nodes))
        basis = pre["fmaxwl"] * jnp.stack(
            (invariant.conj(), jnp.zeros_like(invariant), invariant), axis=-1
        )[..., None]
        stationary = inverse_energy(basis)
        np.testing.assert_allclose(stationary + response*field(stationary), basis, atol=1e-11)
        dual = basis.conj() * metric
        axes = (0, 1, 2)

        def moment(x):
            return jnp.sum(dual*x, axis=axes)

        norm = moment(stationary).at[1, 0].set(1.)
        assert np.all(np.asarray(norm).real > 0)

        def complement(x):
            return x - stationary * (moment(x)/norm)

        if orbit_control == "curvature":
            # Remove the stationary curvature in the square's own loss metric.
            raw_stationary = scalar_square(stationary, mass, kappa, periodic=True)
            loss_dual = -raw_stationary.conj() * metric
            stationary_loss = jnp.sum(loss_dual * stationary, axis=axes)
            safe_loss = jnp.where(stationary_loss.real > 0, stationary_loss, 1.)

            def constrained_square(x):
                amplitude = jnp.sum(loss_dual * x, axis=axes) / safe_loss
                raw = scalar_square(x, mass, kappa, periodic=True)
                return inverse_energy(raw - raw_stationary * amplitude)

    if model == "corrected":
        probe = f*(1+jnp.cos(2*np.pi*geom["sgrid"])[:, None, None])
        delta = square(probe)
        raw = scalar_square(probe, mass, kappa, periodic=True)
        recovered = delta + response*field(delta)
        np.testing.assert_allclose(recovered, raw, atol=1e-11, rtol=1e-9)

    dt = step if step is not None else (.00625 if fine else .0125)
    if dt <= 0 or not np.isclose(round(.125/dt)*dt, .125, rtol=0, atol=1e-14):
        raise ValueError("the timestep must divide the output interval 0.125")

    def transport(f):
        phi = field(f)
        base = ops.linear_rhs(f, phi, geom, p, pre)
        if skew_orbit:
            base -= symmetric(f + response*phi)
        if coarse_parallel in ("stream", "both"):
            base += pre["upar"] * parallel_difference(f, pre["sgr_dist"])
        if coarse_parallel in ("field", "both"):
            base += pre["term7_fac"] * parallel_difference(pre["bessel"]*phi, pre["sgr_dist"])
        if mirror_stride > 1:
            base += pre["utrap"] * mirror_difference(f, pre["dvp"], mirror_stride)
        return base

    if orbit_control == "curvature":
        def constrained_transport(x):
            return complement(transport(complement(x)))

        # Score each operator separately on a probe with velocity and spatial structure.
        probe = f * (1 + geom["vpgr"][:, None, None, None, None]
                     * jnp.sin(2*np.pi*geom["sgrid"])[:, None, None])

        def size(x):
            return jnp.sqrt(jnp.sum(metric*abs(x)**2))

        for name, operator in (("transport", constrained_transport), ("damping", constrained_square)):
            update = operator(probe)
            scale = jnp.sum(abs(dual*update), axis=axes)[-1, 0]
            diagnostics[name + "_moment_error"] = abs(moment(update)[-1, 0])/jnp.maximum(scale, 1e-300)
            np.testing.assert_array_less(diagnostics[name + "_moment_error"], 1e-10)
            right_null = operator(stationary)
            relative = size(right_null)*size(probe)/jnp.maximum(size(update)*size(stationary), 1e-300)
            diagnostics[name + "_stationary_error"] = relative
            np.testing.assert_array_less(relative, 1e-9)

    def advance(initial, samples, use_square):
        def rhs(f):
            if orbit_control == "curvature":
                return constrained_transport(f) + constrained_square(f)
            base = transport(f)
            return base + square(f) if use_square else base

        def sample(f, _):
            def step(_, old):
                return jax.lax.fori_loop(0, 4, lambda j, y: old + dt/(4-j)*rhs(y), old)
            f = jax.lax.fori_loop(0, round(.125/dt), step, f)
            measurement = jnp.sum(ints[:, 0, 0]*field(f)[:, -1, 0])
            if orbit_control:
                measurement = jnp.stack((measurement, moment(f)[-1, 0]))
            return f, measurement
        return jax.jit(lambda x: jax.lax.scan(sample, x, None, length=samples))(initial)

    y0 = jnp.sum(ints[:, 0, 0]*field(f)[:, -1, 0])
    if orbit_control:
        y0 = jnp.stack((y0, moment(f)[-1, 0]))
    before = 0 if switch_at is None else round(switch_at/.125)
    history = [np.ones((1, *y0.shape))]
    if before:
        f, prefix = advance(f, before, False)
        history.append(np.asarray(prefix/y0))
    _, tail = advance(f, 8*end-before, model == "corrected")
    history.append(np.asarray(tail/y0))
    y = np.concatenate(history)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite zonal field")
    suffix = f"-v{nv}" if nvpar is not None else ""
    if z3_deck:
        suffix += "-z3-deck"
    if idisp != 2:
        suffix += f"-idisp{idisp}"
    if switch_at is not None:
        suffix += f"-switch{switch_at}"
    if strength != 1.:
        suffix += f"-d{strength:g}"
    if ntheta is not None:
        suffix += f"-s{ns}"
    if nmu is not None:
        suffix += f"-m{nmu}"
    if end != 100:
        suffix += f"-t{end}"
    if coarse_parallel is not None:
        suffix += f"-coarse-{coarse_parallel}"
    if mirror_stride > 1:
        suffix += f"-mirror{mirror_stride}"
    if step is not None:
        suffix += f"-dt{dt:g}"
    if skew_orbit:
        suffix += "-skew"
    if flow_launch:
        suffix += "-flow"
    if orbit_control:
        suffix += f"-moment-{orbit_control}"
        if orbit_nodes != 96:
            suffix += f"-quad{orbit_nodes}"
        y, conserved = y.T
        diagnostics["moment"] = conserved
        diagnostics["stationary_field_fraction"] = (
            jnp.sum(ints[:, 0, 0]*field(stationary)[:, -1, 0])*y0[1]/(norm[-1, 0]*y0[0])
        )
    np.savez(directory / f"{model}-{case}-{fine}{suffix}.npz", t=np.arange(8*end+1)*.125,
             y=y, dt=dt, **diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["native", "corrected", "off", "cgyro", "gkw"])
    parser.add_argument("case", choices=ZONAL_CASES)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--z3-deck", action="store_true",
                        help="Use the PR 43 Z3 velocity grid, Maxwellian launch and default damping 0.01")
    parser.add_argument("--switch-at", type=int, help="switch from zero to corrected damping at this time")
    parser.add_argument("--strength", type=float, help="override the Gyaradax or GKW parallel damping strength")
    parser.add_argument("--ntheta", type=int, help="override the Gyaradax parallel spatial grid")
    parser.add_argument("--nvpar", type=int, help="override the Gyaradax parallel velocity grid")
    parser.add_argument("--idisp", type=int, choices=[1, 2], default=2,
                        help="Gyaradax damping speed: local absolute (1) or grid RMS (2)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--nmu", type=int, help="override the magnetic-moment quadrature order")
    parser.add_argument("--end", type=int, default=100, help="end time in units of R/vthi")
    parser.add_argument("--step", type=float, help="RK4 timestep dividing 0.125")
    parser.add_argument("--mirror-stride", type=int, choices=[1, 2], default=1)
    parser.add_argument("--coarse-parallel", choices=["stream", "field", "both"])
    parser.add_argument("--skew-orbit", action="store_true", help="Remove net work of the centered orbit operator")
    parser.add_argument("--orbit-control", choices=["observe", "curvature"],
                        help="Measure the Miller orbit invariant, or also protect it with the constrained curvature square")
    parser.add_argument("--flow-launch", action="store_true",
                        help="Add an odd parallel ion flow to the density launch")
    parser.add_argument("--orbit-nodes", type=int, default=96, help="Orbit integral quadrature order")
    args = parser.parse_args()
    if args.z3_deck and (args.case not in Z3_ELONGATION or args.model in ("cgyro", "gkw")):
        parser.error("--z3-deck requires a Z3 Gyaradax case")
    if args.skew_orbit and args.model not in ("native", "corrected", "off"):
        parser.error("--skew-orbit requires a Gyaradax run")
    if args.orbit_nodes < 2 or (args.orbit_nodes != 96 and not args.orbit_control):
        parser.error("--orbit-nodes requires an orbit control and at least two nodes")
    if args.flow_launch and args.model not in ("native", "corrected", "off"):
        parser.error("--flow-launch is a Gyaradax initial condition")
    if args.orbit_control and (args.model not in ("corrected", "off")
                               or args.switch_at or (args.orbit_control == "curvature" and args.model == "off")):
        parser.error("orbit controls require a corrected or undamped run with no switch")
    if args.coarse_parallel and args.model != "off":
        parser.error("--coarse-parallel is an undamped Gyaradax control")
    if args.mirror_stride != 1 and args.model != "off":
        parser.error("--mirror-stride is an undamped Gyaradax control")
    if args.end <= 0:
        parser.error("--end must be positive")
    if args.model in ("cgyro", "gkw") and (args.end != 100 or args.nmu is not None or args.step is not None):
        parser.error("--end, --nmu and --step are Gyaradax controls")
    if args.idisp != 2 and args.model not in ("native", "corrected"):
        parser.error("--idisp requires an active Gyaradax damping model")
    if args.switch_at is not None and (args.model != "corrected" or not 0 < args.switch_at < args.end):
        parser.error("--switch-at requires corrected damping and a time strictly inside the simulation interval")
    if args.strength is not None and args.model not in ("native", "corrected", "gkw"):
        parser.error("--strength requires an active Gyaradax damping model or GKW")
    if (args.nvpar or args.ntheta) and args.model not in ("off", "native", "corrected"):
        parser.error("a grid override requires a Gyaradax run")
    if args.model == "cgyro":
        run_cgyro(args.directory, args.case, args.fine, args.gpu)
    elif args.model == "gkw":
        run_gkw(args.directory, args.case, args.strength)
    else:
        run_gyaradax(args.directory, args.case, args.fine, args.model, args.nvpar, args.ntheta,
                     strength=args.strength,
                     switch_at=args.switch_at, idisp=args.idisp, nmu=args.nmu, end=args.end,
                     step=args.step, mirror_stride=args.mirror_stride,
                     coarse_parallel=args.coarse_parallel, orbit_control=args.orbit_control,
                     flow_launch=args.flow_launch, orbit_nodes=args.orbit_nodes, skew_orbit=args.skew_orbit,
                     z3_deck=args.z3_deck)
