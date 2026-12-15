"""C4–C7. Uniform electrostatic slab, two kinetic species, zero numerical damping."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import block_diag, eigh, expm

from gyaradax.core.config import ParallelClosure
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.params import GKParams
from gyaradax.geometry.grids import _build_velocity_grids
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.sbp_landau import landau_blocks
from gyaradax.operators.sbp_origin import origin_rate, project_origin
from verification import landau_reference as ref
from verification.sbp_slab import periodic_geometry

GRIDS = [
    (12, 6, 3),
    (24, 12, 3),
    (32, 12, 3),
    (32, 16, 4),
    (48, 16, 4),
    (32, 24, 4),
    (48, 24, 4),
    (40, 20, 5),
    (64, 32, 4),
    (80, 40, 4),
    (120, 60, 4),
]
MASS = [0.25, 0.04, 0.00027245]
NU = [0.01, 0.1, 1.0, 10.0, 100.0]
WAVE_TIMES = np.arange(65) / 16


def params(me):
    mass = jnp.array([1.0, me])
    return GKParams(
        parallel_closure="sbp_4_2_linked",
        sbp_origin="constrained",
        sbp_damping="upwind",
        disp_par=0.0,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        mixed_precision=False,
        disable_per_ky_norm=True,
        adiabatic_electrons=False,
        mas=mass,
        vthrat=1 / jnp.sqrt(mass),
        signz=jnp.array([1.0, -1.0]),
        de=jnp.ones(2),
        tmp=jnp.ones(2),
        rln=jnp.zeros(2),
        rlt=jnp.zeros(2),
        collisions=True,
        coll_freq_override=True,
        coll_freq=1.0,
    )


def velocity(grid):
    v, mu, dv, dm = map(np.asarray, _build_velocity_grids(*grid))
    z, r = np.broadcast_arrays(v[:, None], np.sqrt(2 * mu))
    w = dv[:, None] * dm * np.exp(-z * z - r * r) / np.pi**1.5
    return z, r, w


def slab_matrix(grid, p):
    """Expand the production parity blocks for dense slab eigenanalysis."""
    z, r, w = velocity(grid)
    (blocks,) = landau_blocks(
        z[:, 0],
        r[0] ** 2 / 2,
        np.ones(1),
        w[..., None],
        np.ones_like(w[..., None]),
        np.ones(1),
        p,
    )
    even, odd = blocks
    nv, nr = w.shape
    if nv % 2:
        raise ValueError("The slab eigenanalysis requires an even parallel velocity grid")
    index = np.arange(2 * nv * nr).reshape(2, nv, nr)
    lo = index[:, : nv // 2].ravel()
    hi = index[:, : nv // 2 - 1 : -1].ravel()
    k = np.empty((index.size, index.size))
    k[np.ix_(lo, lo)] = k[np.ix_(hi, hi)] = (even + odd) / 2
    k[np.ix_(lo, hi)] = k[np.ix_(hi, lo)] = (even - odd) / 2
    return k


def label(grid, me):
    return f"{me}_{grid[0]}_{grid[1]}_{grid[2]}"


def prepare(out, me):
    for grid in GRIDS:
        name = "K_" + label(grid, me)
        target = out / (name + ".npy")
        if not target.exists():
            print("Building", name, flush=True)
            np.save(out / (name + ".tmp.npy"), slab_matrix(grid, params(me)))
            (out / (name + ".tmp.npy")).replace(target)
            print("Ready", name, flush=True)


def reference(out, me, orders):
    for order in orders:
        name = f"reference_{me}_{order}.npy"
        if not (out / name).exists():
            print("Building", name, flush=True)
            k = ref.stiffness(order, me)
            x = ref.launches(order, me)[:, :2]
            np.testing.assert_allclose(
                (x * (k @ x)).sum(0) / (x * x).sum(0),
                ref.rates(me),
                rtol=2e-12,
                atol=16 * np.finfo(float).eps * np.linalg.norm(k, np.inf),
            )
            np.save(out / name, k)
        print("Ready", name, flush=True)


def sample_basis(order, grid):
    z, r, w = velocity(grid)
    b = ref.basis(order, z.ravel(), r.ravel()) * np.sqrt(w.ravel())[:, None]
    return block_diag(b, b)


def parity_evolution(k, h, grid, times):
    """Exploit exact reflection symmetry to keep each GPU eigensolve small."""
    nv, nr, _ = grid
    if nv % 2:
        raise ValueError("The relaxation grids require paired parallel velocities")
    ids = np.arange(2 * nv * nr).reshape(2, nv, nr)
    left = ids[:, : nv // 2].ravel()
    right = ids[:, ::-1][:, : nv // 2].ravel()
    mirror = ids[:, ::-1].ravel()
    defect = jnp.max(abs(k - k[mirror[:, None], mirror])) / jnp.max(abs(k))
    if not float(defect) < 1e-12:
        raise ArithmeticError(f"Broken velocity reflection symmetry: {defect}")
    ll = k[left[:, None], left]
    lr = k[left[:, None], right]
    pairs = [jnp.linalg.eigh(ll + sign * lr) for sign in (1, -1)]
    values = np.sort(np.concatenate([np.asarray(e) for e, _ in pairs]))
    steps = jnp.maximum(1, jnp.ceil(times[:, None] * values[-1] / 2))

    def propagate(steps):
        result = np.empty((len(times), *h.shape))
        parts = []
        for sign, (e, v) in zip((1, -1), pairs):
            y = times[:, None] * e
            if steps is None:
                decay = jnp.exp(-y)
            else:
                y /= steps
                poly = -y * (1 - y / 2 * (1 - y / 3 * (1 - y / 4)))
                decay = jnp.exp(steps * jnp.log1p(poly))
            coeff = v.T @ ((h[left] + sign * h[right]) / 2)
            parts.append(np.asarray(v @ (decay[..., None] * coeff)))
        result[:, left], result[:, right] = parts[0] + parts[1], parts[0] - parts[1]
        return result

    evolved = propagate(None)
    temporal = np.stack(
        [
            np.linalg.norm(propagate(n) - evolved, axis=1) / np.linalg.norm(h, axis=0)
            for n in (steps, 2 * steps)
        ]
    )
    return values, evolved, temporal


def relax(out, grid, me, matrix, order=26):
    """Evolve the symmetric mass-scaled weak form in its GPU eigensystem."""
    _, _, w = velocity(grid)
    root = np.sqrt(np.tile(w.ravel(), 2))
    k = jnp.asarray(matrix) / jnp.asarray(root[:, None] * root)
    x = ref.launches(4, me)
    b = sample_basis(4, grid)
    h = b @ x
    # Decay of relative flow, opposing temperatures and the mixed perturbation.
    times = np.unique(
        np.r_[
            0.0, np.geomspace(0.01, 6, 21), 1 / ref.rates(me), 3 / ref.rates(me), 6 / ref.rates(me)
        ]
    )
    rates = np.asarray((h * (k @ h)).sum(0) / (h * h).sum(0))
    values, evolved, temporal = parity_evolution(k, h, grid, times)
    idx = len(ref.modes(4))

    def eval_order(degree):
        spectral = np.load(out / f"reference_{me}_{degree}.npy")
        coeff = ref.relaxation(spectral, me, degree, times)
        size = len(ref.modes(degree))
        moments = np.concatenate((coeff[:, :idx], coeff[:, size : size + idx]), axis=1)
        return sample_basis(degree, grid) @ coeff, moments

    theory, exact = eval_order(order)
    low, low_moments = eval_order(order - 4)
    moments = b.T @ evolved
    # Physical density, total momentum and energy in Hermite–Laguerre coordinates.
    e = np.eye(idx)
    temp = e[2] / np.sqrt(2) - e[3]
    conserve = np.stack(
        [
            np.r_[e[0], e[0] * 0],
            np.r_[e[0] * 0, e[0]],
            np.r_[e[1], np.sqrt(me) * e[1]],
            np.r_[temp, temp],
        ]
    )
    drift = conserve @ (moments - moments[0])

    def relative(y, x0=h):
        return np.linalg.norm(y, axis=1) / np.linalg.norm(x0, axis=0)

    def histories(m):
        return (m * x).sum(1) / (x * x).sum(0)

    axis = np.arange(len(root)) % grid[1] == 0
    data = {
        "times": times,
        "rates": rates,
        "analytic": ref.rates(me),
        "trace": evolved,
        "reference": theory,
        "moments": moments,
        "exact": exact,
        "strength": values[-1],
        "residual": drift,
        "temporal": temporal,
        "spectrum": values[:6],
        "energy": (evolved**2).sum(1),
        "distribution": relative(evolved - theory),
        "first_row": relative((evolved - theory)[:, axis], h[axis]),
        "ref_change": relative(theory - low),
        "ref_moments": relative(exact - low_moments, x),
        "moment_error": relative(moments - exact, x),
        "response": histories(moments),
        "predicted": histories(exact),
        "sampled": histories(b.T @ theory),
    }
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ArithmeticError("nonfinite relaxation trace")
    name = "relax_" + label(grid, me)
    np.savez(out / name, **data)
    print(
        name,
        "initial",
        rates[:2] / ref.rates(me) - 1,
        "histories",
        abs(data["response"] - data["predicted"]).max(0),
        "distribution",
        data["distribution"].max(0),
        "invariants",
        abs(drift).max(),
        flush=True,
    )


def sound(me, order):
    """Hydrodynamic right-going launch and density, flow and temperature diagnostics."""
    e = np.eye(len(ref.modes(order)))
    temp = e[2] / np.sqrt(2) - e[3]
    c = np.sqrt(5 / (3 * (1 + me)))
    initial = []
    diagnostics = []
    for mass in (1, me):
        initial.append(e[0] + np.sqrt(2 * mass) * c * e[1] + (2 / 3) * temp)
        diagnostics.append(np.stack([e[0], e[1] / np.sqrt(2 * mass), (2 / 3) * temp]))
    return np.concatenate(initial), block_diag(*diagnostics)


def wave_reference(out, me, nu, order):
    k = np.load(out / f"reference_{me}_{order}.npy")
    q, collision, stream = ref.acoustics(k, me, order)
    h, diagnostic = sound(me, order)
    advance = expm((-nu * collision - 1j * stream) * WAVE_TIMES[1])
    series = [q.T @ h]
    for _ in WAVE_TIMES[1:]:
        series.append(advance @ series[-1])
    return np.array(series) @ (diagnostic @ q).T


def parallel_mode(ns):
    """Select the fundamental of the actual non-circulant SBP operator."""
    from gyaradax.operators.sbp_parallel import _derivative, _parallel_stencil, block_weights

    norm = block_weights(ParallelClosure.SBP_4_2_LINKED, ns) / ns
    link = np.zeros((1, 1), dtype=np.int32)
    sbp = _parallel_stencil(ParallelClosure.SBP_4_2_LINKED, norm, link, link)
    d = _derivative(np.eye(ns)[:, :, None, None], sbp)[:, :, 0, 0].T
    values, vec = eigh(-1j * np.sqrt(norm[:, None] / norm) * d / (2 * np.pi))
    i = abs(values - 1).argmin()
    return values[i], vec[:, i] / np.sqrt(norm)


def projected_wave(grid, me, matrix):
    z, _, w = velocity(grid)
    b = sample_basis(2, grid)
    h, diagnostics = sound(me, 2)
    root = np.sqrt(np.tile(w.ravel(), 2))
    velocity_z = np.r_[z.ravel(), z.ravel() / np.sqrt(me)]
    charge = root * np.repeat([1.0, -1.0], w.size)
    current = charge * velocity_z
    constraints = np.stack([charge / np.linalg.norm(charge), current / np.linalg.norm(current)])

    def project(x):
        return x - constraints.T @ (constraints @ x)

    def both(x):
        return project(project(x).T).T

    k = both(matrix / root[:, None] / root)
    adv = both(np.diag(velocity_z))
    return k, adv, project(b @ h), diagnostics @ b.T, root, constraints


def check_stage(grid, me, ns, matrix):
    """Compare the reduced generator with production including its electric multiplier."""
    g = periodic_geometry(ns, 1, 1, 0.0, 0.0, *grid, 1 / (2 * np.pi))
    p = params(me)
    origin = stage_coefficients(g, p).origin
    k, adv, initial, _, root, constraints = projected_wave(grid, me, matrix)
    wave, profile = parallel_mode(ns)
    fm = origin.fm

    def embed(x):
        y = (x / root).reshape(fm.shape[:-1])
        return (fm * y[..., None] * profile)[..., None, None]

    def extract(y):
        return np.asarray(y / fm).reshape(-1, ns) * root[:, None]

    probe = np.random.default_rng(42).standard_normal(len(initial)) * root
    probe -= constraints.T @ (constraints @ probe)
    errors = []
    for vector in (initial, probe):
        verify = embed(vector)
        y = project_origin(verify, p, origin)
        np.testing.assert_allclose(y, verify, atol=1e-13)
        actual = extract(origin_rate(y, p, origin))
        predicted = ((-k - 1j * wave * adv) @ vector)[:, None] * profile
        errors.append(np.linalg.norm(actual - predicted) / np.linalg.norm(predicted))
    # Spatially constant perturbations see the unprojected relative drift at k_parallel=0.
    h = sample_basis(4, grid) @ ref.launches(4, me)
    for vector in h.T:
        y = embed(vector) / profile[:, None, None]
        actual = extract(origin_rate(y, p, origin))
        predicted = (-(matrix @ (vector / root)) / root)[:, None] * np.ones(ns)
        errors.append(np.linalg.norm(actual - predicted) / np.linalg.norm(predicted))
    print("stage", grid, me, ns, errors, flush=True)
    np.testing.assert_array_less(errors, 1e-10)
    return errors


@jax.jit
def propagate(generator, initial, diagnostic, levels):
    """Power the RK4 polynomial, sampling every 1/16. Same linear map as substepping."""
    eye = jnp.eye(generator.shape[0])
    x = generator * (WAVE_TIMES[1] / 2.0**levels)
    step = eye + x @ (eye + x / 2 @ (eye + x / 3 @ (eye + x / 4)))
    advance = jax.lax.fori_loop(0, levels, lambda _, a: a @ a, step)

    def sample(y, _):
        return advance @ y, diagnostic @ y

    return jax.lax.scan(sample, initial.astype(complex), None, length=len(WAVE_TIMES))[1]


def fit(trace, start=0.5):
    """Effective complex frequency over a specified window of the density transient."""
    use = WAVE_TIMES >= start
    y = trace[use, 0]
    t = WAVE_TIMES[use]
    slopes = np.polyfit(t, np.stack([-np.unwrap(np.angle(y)), np.log(abs(y))], axis=1), 1)
    return slopes[0]


def wave(out, grid, me, matrix, ns, order=26):
    k, adv, h, diagnostic, _, constraints = projected_wave(grid, me, matrix)
    wavenumber, _ = parallel_mode(ns)
    data = []
    for nu in NU:
        generator = -nu * k - 1j * wavenumber * adv
        bound = np.linalg.norm(generator, np.inf)
        levels = max(0, int(np.ceil(np.log2(WAVE_TIMES[1] * bound))))
        obs = np.vstack([diagnostic, constraints])
        coarse, fine = [np.asarray(propagate(generator, h, obs, n)) for n in (levels, levels + 1)]
        theory = wave_reference(out, me, nu, order)
        low = wave_reference(out, me, nu, order - 4)
        measured = fine[:, :6]
        data.append(
            {
                "nu": nu,
                "trace": measured,
                "theory": theory,
                "low": low,
                "dt": WAVE_TIMES[1] / 2 ** (levels + 1),
                "residual": abs(fine[:, 6:]).max(),
                "temporal": abs(coarse - fine).max(),
                "measured": fit(measured),
                "exact": fit(theory),
                "ref_delta": abs(theory - low).max(0),
                "ref_fit": abs(fit(theory) - fit(low)),
                "error": abs(measured - theory).max(0),
                "later": fit(theory, 1.5),
            }
        )
        print(
            "C6",
            grid,
            me,
            ns,
            nu,
            "fit",
            fit(measured),
            "theory",
            fit(theory),
            "density",
            data[-1]["error"][0],
            "reference",
            data[-1]["ref_delta"][0],
            flush=True,
        )
    arrays = {key: np.stack([item[key] for item in data]) for key in data[0]}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ArithmeticError("nonfinite acoustic trace")
    np.savez(out / f"wave_{label(grid, me)}_{ns}", times=WAVE_TIMES, wave=wavenumber, **arrays)


def main():
    enable_x64()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["prepare", "reference", "relax", "wave", "stage"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--mass", type=float, nargs="+", default=MASS)
    parser.add_argument("--orders", type=int, nargs="+", default=[14, 18, 22, 26])
    parser.add_argument("--grids", type=int, nargs="+")
    parser.add_argument("--ns", type=int, nargs="+", default=[33])
    args = parser.parse_args()
    out = args.output
    if args.case in ("stage", "relax", "wave"):
        print(jax.devices(), jax.default_backend(), flush=True)
        if jax.default_backend() != "gpu":
            raise RuntimeError("Production campaign requires a GPU")
    for me in args.mass:
        if args.case == "prepare":
            prepare(out, me)
        elif args.case == "reference":
            reference(out, me, args.orders)
        else:
            default_grids = [0, 1] if args.case == "stage" else range(len(GRIDS))
            for i in args.grids or default_grids:
                grid = GRIDS[i]
                matrix = np.load(out / ("K_" + label(grid, me) + ".npy"))
                if args.case == "relax":
                    relax(out, grid, me, matrix)
                else:
                    for ns in args.ns:
                        if args.case == "wave":
                            wave(out, grid, me, matrix, ns)
                        else:
                            errors = check_stage(grid, me, ns, matrix)
                            np.save(out / f"stage_{label(grid, me)}_{ns}", errors)
                jax.clear_caches()


if __name__ == "__main__":
    main()
