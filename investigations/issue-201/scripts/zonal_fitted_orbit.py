"""Fixed-grid test of local orbit fitting and energy-compatible field coupling."""

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from zonal_reference import gyaradax_setup

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute

# Ordered pairs (velocity offset, periodic field-line offset).
OFFSETS = [
    (0, 0),
    (0, -2),
    (0, -1),
    (0, 1),
    (0, 2),
    (-2, 0),
    (-1, 0),
    (1, 0),
    (2, 0),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
]


def shifted(a, dv, ds):
    return np.roll(a, (-dv, -ds), axis=(1, 2))


def build(geom, pre, offsets, order, fit_rows, complete):
    def kinetic(key):
        return np.asarray(pre[key][..., 0, 0]).transpose(1, 0, 2)

    b, vel, mu = map(np.asarray, (geom["bn"], geom["vpgr"], geom["mugr"]))
    weight = (
        np.asarray(geom["intmu"])[:, None, None]
        * np.asarray(geom["intvp"])[None, :, None]
        * (b * np.asarray(geom["ints"]))
    )
    fm = kinetic("fmaxwl")
    root = np.sqrt(weight / fm)
    energy = vel[None, :, None] ** 2 + 2 * mu[:, None, None] * b
    dv, ds = float(geom["dvp"]), float(geom["sgr_dist"])
    speed, accel = kinetic("upar"), kinetic("utrap")
    v = np.broadcast_to(vel[None, :, None], energy.shape)
    weights = np.zeros((*energy.shape, len(offsets)))
    first = {-2: 1 / 12, -1: -2 / 3, 0: 0.0, 1: 2 / 3, 2: -1 / 12}
    if order == 6:
        first = dict(zip(range(-3, 4), np.array([-1, 9, -45, 0, 45, -9, 1]) / 60))
    for i, (k, j) in enumerate(offsets):
        weights[..., i] = first[k] * accel / dv + first[j] * speed / ds if not (k and j) else 0.0
        if k:
            outside = slice(-k, None) if k > 0 else slice(0, -k)
            weights[:, outside, :, i] = 0.0
    # Fit F_M times local polynomials in E. Center/scale coordinates before the SVD.
    # The unmodified outer rows on each side use the centered stencil with zero exterior.
    raw = weights.copy()
    width = order // 2
    interior = slice(width, -width)
    sl = np.s_[:, interior, :]
    for m in range(len(mu)) if fit_rows else ():
        dE = np.stack(
            [(shifted(energy[m : m + 1], k, j) - energy[m : m + 1])[sl][0] for k, j in offsets],
            axis=-1,
        )
        z = dE / np.max(abs(dE), axis=-1, keepdims=True)
        ratio = np.exp(-dE)
        # v = v_center + dv*k, so fitting v itself also exercises the zero-order term.
        vn = v[m, interior, :, None] + dv * np.array([k for k, j in offsets])
        tests = [ratio * z**n for n in range(5)] + [vn, ratio * np.array([j for k, j in offsets])]
        mat = np.stack(tests, axis=-2)
        rhs = np.zeros(mat.shape[:-1])
        rhs[..., -2] = accel[m]
        rhs[..., -1] = speed[0, interior] / ds
        original = raw[m, interior]
        delta = rhs - (mat @ original[..., None])[..., 0]
        raw[m, interior] += (np.linalg.pinv(mat, rcond=1e-12) @ delta[..., None])[..., 0]
        np.testing.assert_allclose((mat @ raw[m, interior, ..., None])[..., 0], rhs, atol=2e-10)

    # Work in Euclidean coordinates x = sqrt(phase-space weight / F_M) f.
    def whiten(coeff):
        return np.stack(
            [coeff[..., i] * root / shifted(root, k, j) for i, (k, j) in enumerate(offsets)], -1
        )

    raw = whiten(raw)
    adj = np.stack([shifted(raw[..., offsets.index((-k, -j))], k, j) for k, j in offsets], -1)
    paired = 0.5 * (raw - adj)
    matrices = {"native": whiten(weights), "local": raw, "paired": paired}
    if not complete:
        return energy, weight, root, matrices, None, None
    # Restore the moments lost on taking the skew part. Each magnetic moment is independent.
    # The velocity target at the outer rows is the native truncated derivative of v.
    # The low-rank constraint correction is dense within a (v,s) plane.
    bases, repairs = [], []
    target_v = sum(weights[..., i] * shifted(v, k, j) for i, (k, j) in enumerate(offsets))
    for m in range(len(mu)):
        e = energy[m] - 2 * mu[m] * b.mean()
        functions = [root[m] * fm[m] * e**n for n in range(5)] + [root[m] * v[m]]
        vectors = np.stack(functions, axis=-1).reshape(-1, len(functions))
        target = np.zeros_like(vectors)
        target[:, -1] = (root[m] * target_v[m]).ravel()
        norms = np.linalg.norm(vectors, axis=0)
        q, r = np.linalg.qr(vectors / norms)
        target = np.linalg.solve(r.T, (target / norms).T).T
        # Skew compatibility requires the velocity target to be orthogonal to the
        # five invariants and to velocity. Absorb the small geometry/quadrature
        # mismatch at the outermost velocity rows only (outside the mirror test).
        ends = np.zeros(e.shape, dtype=bool)
        ends[[0, -1]] = True
        edge = ends.ravel()
        target[edge, -1] -= np.linalg.lstsq(q[edge].T, q.T @ target[:, -1], rcond=1e-13)[0]
        q_grid = q.reshape(*e.shape, -1)
        aq = sum(
            paired[m, ..., i, None] * np.roll(q_grid, (-k, -j), axis=(0, 1))
            for i, (k, j) in enumerate(offsets)
        ).reshape(q.shape)
        defect = target - aq
        small = q.T @ defect
        np.testing.assert_allclose(small + small.T, 0.0, atol=2e-12)
        # C = Z Q^T - Q Z^T, with C Q = target - A Q for skew-compatible targets.
        z = defect - 0.5 * q @ small
        np.testing.assert_allclose(aq + z - q @ (z.T @ q), target, atol=2e-12)
        bases.append(q_grid)
        repairs.append(z.reshape(q_grid.shape))
    return energy, weight, root, matrices, np.array(bases), np.array(repairs)


def operator(coeff, offsets, basis=None, repair=None):
    coeff = [jnp.asarray(c) for c in np.moveaxis(coeff, -1, 0)]
    if basis is not None:
        q, z = jnp.asarray(basis), jnp.asarray(repair)

    def apply(x):
        y = sum(c * jnp.roll(x, (-k, -j), axis=(1, 2)) for c, (k, j) in zip(coeff, offsets))
        if basis is not None:

            def product(left, right):
                moments = jnp.einsum("mvsk,mvs->mk", right, x)
                return jnp.einsum("mvsk,mk->mvs", left, moments)

            y = y + product(z, q) - product(q, z)
        return y

    return apply


def run(folder, variant, dt, end):
    geom, params = gyaradax_setup("long", fine=True, strength=0.0)
    pre = linear_precompute(geom, params)
    order = 6 if variant.startswith("sixth-") else 4
    model = variant.removeprefix("sixth-")
    offsets = OFFSETS + ([(-3, 0), (3, 0), (0, -3), (0, 3)] if order == 6 else [])
    complete = model in ("completed", "unfitted")
    energy, weight, root, coeff, q, z = build(
        geom, pre, offsets, order, model in ("local", "paired", "completed"), complete
    )
    key = "paired" if complete else ("native" if model in ("production", "conjugate") else model)
    a = operator(coeff[key], offsets, q if complete else None, z if complete else None)
    ops = create_ops(pre, backend="jax", mixed_precision=False)

    def mode(x):
        return np.asarray(x[..., -1, 0]).transpose(1, 0, 2)

    fm = mode(pre["fmaxwl"])
    gyro = mode(pre["bessel"])
    radial = mode(pre["drift_x"]) * float(geom["kxrh"][-1])
    ints = np.asarray(geom["ints"])
    diagonal = 2 - mode(pre["phi_gamma"]).ravel()
    w = mode(pre["phi_weight"]) / root
    response = root * fm * gyro

    def phi(x):
        raw = jnp.sum(w * x, axis=(0, 1)) / diagonal
        return raw + jnp.sum(ints * raw) / ((1 - np.sum(ints / diagonal)) * diagonal)

    def conjugate(x):
        return x + response * phi(x)

    field_factor = root * mode(pre["term7_fac"]) / float(geom["sgr_dist"])

    def coupled(x):
        h = conjugate(x)
        if model == "production":
            potential = gyro * phi(x)
            axial = {1: 2 / 3, 2: -1 / 12} if order == 4 else {1: 0.75, 2: -0.15, 3: 1 / 60}
            diff = sum(
                c * (jnp.roll(potential, -j, axis=2) - jnp.roll(potential, j, axis=2))
                for j, c in axial.items()
            )
            return a(x) + field_factor * diff - 1j * radial * h
        return a(h) - 1j * radial * h

    def norm(x):
        return np.linalg.norm(np.ravel(x))

    # Verify the benchmark field and native field-free generator through production entry points.
    rng = np.random.default_rng(8642)
    rand = rng.normal(size=root.shape) + 1j * rng.normal(size=root.shape)
    state = jnp.zeros((*root.transpose(1, 0, 2).shape, 3, 1), dtype=jnp.complex128)
    state = state.at[..., -1, 0].set((rand / root).transpose(1, 0, 2))
    prodphi = ops.compute_fields(state, geom, params, pre)[0]
    np.testing.assert_allclose(prodphi[:, -1, 0], phi(rand), atol=1e-10)
    prod = mode(ops.linear_rhs(state, prodphi * 0, geom, params, pre)) * root
    if model == "production" and order == 4:
        np.testing.assert_allclose(
            coupled(rand),
            mode(ops.linear_rhs(state, prodphi, geom, params, pre)) * root,
            atol=8e-11,
        )
    if order == 4:
        np.testing.assert_allclose(
            prod, operator(coeff["native"], offsets)(rand) - 1j * radial * rand, atol=5e-12
        )
    # Sample coupled cross-form, actual launch energy drift, exact full stencil matrix symmetry defect.
    other = rng.normal(size=root.shape) + 1j * rng.normal(size=root.shape)
    hu, hv = np.asarray(conjugate(rand)), np.asarray(conjugate(other))
    lu, lv = np.asarray(coupled(rand)), np.asarray(coupled(other))
    cross = abs(np.vdot(hu, lv) + np.vdot(lu, hv)) / (norm(hu) * norm(lv) + norm(lu) * norm(hv))
    c = coeff[key]
    adj = np.stack([shifted(c[..., offsets.index((-k, -j))], k, j) for k, j in offsets], -1)
    stats = {"stencil_symmetry_defect": norm(c + adj) / norm(c), "coupled_cross_defect": cross}
    vel = np.asarray(geom["vpgr"])[None, :, None]
    accel = np.asarray(pre["utrap"][..., 0, 0]).transpose(1, 0, 2)
    stats["mirror_control_max_interior"] = np.max(
        abs(np.asarray(a(root * vel)) / root - accel)[:, order // 2 : -(order // 2)]
    )
    for n in range(5):
        f = fm * (energy - 2 * np.asarray(geom["mugr"])[:, None, None] * np.mean(geom["bn"])) ** n
        defect = np.asarray(a(root * f)) / root
        stats[f"fit_{n}_interior_relative_rhs"] = norm(
            (np.sqrt(weight) * defect)[:, order // 2 : -(order // 2)]
        ) / norm((np.sqrt(weight) * f)[:, order // 2 : -(order // 2)])

    def advance(fn, step, count):
        def once(i, old):
            return jax.lax.fori_loop(0, 4, lambda j, y: old + (step / (4 - j)) * fn(y), old)

        return jax.jit(lambda initial: jax.lax.fori_loop(0, count, once, initial))

    b = np.asarray(geom["bn"])
    mu = np.asarray(geom["mugr"])[:, None, None]
    boundary = energy - 2 * mu * b.max()
    eta = boundary / (2 * mu * np.ptp(b))
    thermal = np.where(energy < 12, np.exp(-energy - energy / np.maximum(12 - energy, 1e-10)), 0.0)
    evolve = advance(a, 8 / 512, 512)
    for label, probe in [
        ("thermal", thermal),
        ("transition", thermal * (1 + 0.5 * np.tanh(boundary / 0.05))),
    ]:
        evolved = np.asarray(evolve(root * probe)) / root
        for band, mask in [
            ("all", np.ones_like(eta, dtype=bool)),
            ("barely_trapped", (eta >= -0.25) & (eta < 0)),
            ("barely_passing", (eta >= 0) & (eta < 0.25)),
        ]:
            stats[f"{label}_{band}_t8"] = norm((np.sqrt(weight) * (evolved - probe))[mask]) / norm(
                (np.sqrt(weight) * probe)[mask]
            )
    print(variant, stats, flush=True)

    def total(x):
        return jnp.vdot(x, conjugate(x)).real

    x = jnp.asarray(response, dtype=jnp.complex128)
    y0 = jnp.sum(ints * phi(x))
    e0 = total(x)

    def output(x):
        return jnp.array([jnp.sum(ints * phi(x)) / y0, total(x) / e0])

    stepper = advance(coupled, dt, round(0.125 / dt))

    def sample(x, _):
        x = stepper(x)
        return x, output(x)

    chunk = jax.jit(lambda x: jax.lax.scan(sample, x, None, length=40))
    history = [np.array([[1.0, 1.0]])]
    for i in range(end // 5):
        x, y = chunk(x)
        history.append(np.asarray(y))
        if np.max(abs(history[-1])) > 1e8 or not np.isfinite(history[-1]).all():
            break
        if (i + 1) % 5 == 0:
            print(variant, "time", (i + 1) * 5, flush=True)
    y = np.concatenate(history)
    stats["max_energy_change"] = np.max(abs(y[:, 1] - 1))
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{variant}-dt{dt:g}"
    np.savez(str(path) + ".npz", t=np.arange(len(y)) * 0.125, y=y[:, 0], energy=y[:, 1].real)
    with open(str(path) + ".csv", "w", newline="") as out:
        wr = csv.writer(out)
        wr.writerow(["metric", "value"])
        wr.writerows(stats.items())
    print(path, stats["max_energy_change"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "variant",
        choices=[
            "local",
            "paired",
            "completed",
            "unfitted",
            "production",
            "conjugate",
            "sixth-production",
            "sixth-completed",
            "sixth-unfitted",
        ],
    )
    p.add_argument("--dt", type=float, default=0.0125)
    p.add_argument("--end", type=int, default=100)
    args = p.parse_args()
    if (
        args.end <= 0
        or args.end % 5
        or args.dt <= 0
        or abs(round(0.125 / args.dt) * args.dt - 0.125) > 1e-14
    ):
        p.error("end must be a positive multiple of 5 and dt must divide 0.125")
    run(args.folder, args.variant, args.dt, args.end)
