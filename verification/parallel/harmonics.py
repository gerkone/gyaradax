"""Full velocity-block checks and accuracy diagnostics for every parallel harmonic."""

from dataclasses import replace

import numpy as np
from scipy.linalg import eigvalsh, null_space, schur
from scipy.optimize import linear_sum_assignment

from . import dispersion, probe
from .response import Discrete


def acoustic(ref):
    """Mixture acoustic speed from the density, momentum and energy Rayleigh quotient."""
    ns, _nv, nm = ref.shape
    m, t = np.array(ref.slab.point.species)[:, [0, 2]].T
    v = ref.velocity.reshape(ref.shape)
    x2 = v * v * (m / t)[:, None, None]
    r2 = (np.arange(nm) + 0.5) ** 2 * (ref.vmax / nm) ** 2
    fm = np.broadcast_to(ref.fm, ref.shape)
    basis = np.stack(
        [
            *np.broadcast_to(np.eye(ns)[:, :, None, None], (ns, *ref.shape)),
            v * (m / t)[:, None, None],
            x2 + r2 - 1.5,
        ]
    )
    basis = basis.reshape(ns + 2, -1).T * (fm.ravel() * ref.mass)[:, None]
    q = np.linalg.svd(basis, full_matrices=False)
    span = q.U[:, q.S > q.S[0] * max(basis.shape) * np.finfo(float).eps]
    return np.max(
        abs(
            eigvalsh(
                span.T @ (ref.velocity[:, None] * span), span.T @ np.linalg.solve(ref.metric, span)
            )
        )
    ) / (2 * np.pi)


def loss_diagnostics(ref, loss):
    """Extreme work and charge/current production on the neutral, current-free subspace."""
    h = ref.metric
    work = h @ loss
    rates = eigvalsh((work + work.conj().T) / 2, h)
    moments = np.stack((ref.charge, ref.current))
    neutral = null_space(moments)
    induced = moments @ loss @ neutral
    return {
        "min_rate": rates[0],
        "max_rate": rates[-1],
        "charge_source": np.linalg.norm(induced[0]),
        "current_source": np.linalg.norm(induced[1]),
    }


def spectrum(matrix, field):
    """Complex frequencies, polarization and normalized residual of each right eigenpair."""
    # use a unitary basis to avoid ill-conditioned balancing of weakly coupled modes
    triangular, basis = schur(matrix, output="complex")
    values, vectors = np.linalg.eig(triangular)
    vectors = basis @ vectors
    error = np.linalg.norm(matrix @ vectors - vectors * values, axis=0) / (
        1 + np.linalg.norm(matrix, np.inf)
    )
    signals = field @ vectors
    return 1j * values, signals, error.max()


def match(w, z):
    row, col = linear_sum_assignment(abs(w[:, None] - z))
    return col[np.argsort(row)]


def compare(
    ref, block, j, n, spatial_damping, velocity_damping, speed, box, frequencies, tolerance
):
    target = ref.generator(j)
    d = -spatial_damping * speed * n * np.sin(np.pi * j / n) ** 8
    errors = {
        "field": np.max(abs(block.fields - ref.field)) / (1 + np.max(abs(ref.field))),
        "generator": np.max(abs(block.conservative - target)) / (1 + np.max(abs(target))),
        "leakage": block.leakage,
        "spatial": np.max(abs(block.spatial - d * np.eye(len(target)))) / (1 + abs(d)),
    }
    expected_velocity = velocity_damping * ref.velocity_loss(j)
    errors["velocity"] = np.max(abs(block.velocity - expected_velocity)) / (
        1 + np.max(abs(expected_velocity))
    )
    spatial = loss_diagnostics(ref, block.spatial)
    velocity = loss_diagnostics(ref, block.velocity)
    free, signals, err = spectrum(block.conservative, block.fields)
    total, damped_signals, err_total = spectrum(block.total, block.fields)
    predicted = np.linalg.eigvals(target) * 1j
    pairing = match(free, total)
    errors["eigenpair"] = max(err, err_total)
    errors["spectrum"] = np.max(abs(predicted - free[match(predicted, free)])) / (
        1 + np.max(abs(predicted))
    )
    response = [
        dispersion.frequency_response(ref, block, j, omega * max(1, j)) for omega in frequencies
    ]
    errors["forced"] = max(r["identity"] for r in response)
    errors["forced charge"] = max(r["charge_identity"] for r in response)
    checks = {k: v < 1e-10 for k, v in errors.items()}
    for key, loss in (("velocity", velocity), ("spatial", spatial)):
        checks[key + " nonpositive"] = loss["max_rate"] < 1.0e-10 * (1 + abs(loss["min_rate"]))
    checks["screening velocity"] = max(r["velocity_error"] for r in response) < tolerance
    checks["screening total"] = max(r["total_error"] for r in response) < tolerance
    for key in ("velocity", "total"):
        checks["charge " + key] = max(r["charge_" + key + "_error"] for r in response) < tolerance
    if not ref.drive.any():
        h = ref.metric @ block.conservative
        checks["conservative work"] = np.max(abs(h + h.conj().T)) < 1e-10 * (1 + np.max(abs(h)))
    row = {
        "harmonic": j,
        "errors": errors,
        "spatial": spatial,
        "velocity": velocity,
        "response": response,
        "discrete": predicted,
        "undamped": free,
        "polarization": signals.T,
        "damped": total[pairing],
        "damped_polarization": damped_signals[:, pairing].T,
        "delta_omega": total[pairing] - free,
        "checks": checks,
    }
    spectra = {"discrete": predicted, "undamped": free, "damped": total}
    for key, w in spectra.items():
        row[key + "_count"], outside = dispersion.coverage(w, j, box)
        row[key + "_excluded"] = outside
        checks[key + " coverage"] = len(outside) == 0
    try:
        count, root = dispersion.continuum(ref.slab, j, box)
    except ValueError as exc:
        checks["continuum resolved"] = False
        row["unresolved"] = str(exc)
        return row
    row["continuum_count"] = count
    if count > 1:
        checks["individual roots resolved"] = False
        row["unresolved"] = "Multiple growing roots require separate frequency windows"
    for key in spectra:
        checks[key + " count"] = row[key + "_count"] == count
    if root is not None:
        row["continuum_root"] = root
    for name, w, fields in (("undamped", free, signals), ("damped", total, damped_signals)):
        inside = box.contains(w / max(1, j))
        if root is not None and inside.sum() == 1:
            diff = w[inside][0] - root
            row[name + "_root_error"] = diff
            checks[name + " growth"] = abs(diff.imag) < tolerance * root.imag
            checks[name + " frequency"] = abs(diff.real) < tolerance * abs(root)
            if len(ref.slab.fields) == 1:
                continue
            a = fields[:, inside][:, 0]
            vector = np.linalg.svd(ref.slab.dielectric(j, root))[2][-1].conj()
            errors_by_field = dispersion.polarization_errors(ref, a, vector)
            row[name + "_polarization_errors"] = errors_by_field
            checks[name + " polarization"] = all(e < tolerance for e in errors_by_field.values())
    return row


def survey(slab, grid, spatial_damping, velocity_damping, box, frequencies, tolerance, margin):
    """Compare the continuum, finite velocity and measured spectra at fixed drive."""
    ref = Discrete(slab, grid["nvpar"], grid["nmu"], grid["vpmax"])
    op = probe.operator(slab, grid, spatial_damping, velocity_damping)
    speed = acoustic(ref)
    rows = []
    if slab.point.case == "K4":
        from verification.wave_theory import model

        base = replace(
            slab, point=model("K4", k=slab.point.k, te=1 / slab.point.adiabatic, drive=0.0)
        )
        no_drive = dict(probe.blocks(probe.operator(base, grid, 0.0, 0.0), ref))
        drive = (
            slab.point.species[0][-1]
            / model("K4", k=slab.point.k, te=1 / slab.point.adiabatic, drive=1.0).species[0][-1]
        )
        if drive <= 0:
            raise ValueError("K4 requires a positive drive for the threshold scan")
    for j, block in probe.blocks(op, ref):
        row = compare(
            ref,
            block,
            j,
            grid["ns"],
            spatial_damping,
            velocity_damping,
            speed,
            box,
            frequencies,
            tolerance,
        )
        if slab.point.case == "K4" and j:
            baseline = no_drive[j].conservative
            slope = (block.conservative - baseline) / drive
            row["drive_ratio"] = drive / j
            for key, loss in (("undamped", 0.0), ("damped", block.spatial + block.velocity)):
                onset = dispersion.boundary(slab, j, baseline, slope, loss, margin)
                row[key + "_boundary"] = onset
                row["checks"][key + " onset"] = (
                    "relative_shift" in onset and abs(onset["relative_shift"]) < tolerance
                )
        rows.append(row)
    return {
        "rows": rows,
        "acoustic": speed,
        "checks": {f"j={r['harmonic']} {k}": v for r in rows for k, v in r["checks"].items()},
    }
