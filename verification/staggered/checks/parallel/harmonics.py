"""Full velocity-block checks and accuracy diagnostics for every parallel harmonic."""

from dataclasses import replace

import numpy as np
from scipy.linalg import eigvalsh, null_space, schur
from scipy.optimize import linear_sum_assignment

from . import dispersion, probe
from .response import Discrete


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


def compare(ref, block, j, closure, box, frequencies, tolerance, spatial=0.0):
    target = ref.generator(j)
    expected = closure * ref.loss(j)
    if spatial:
        expected += spatial * ref.spatial_loss(block.ns, j)
    errors = {
        "field": np.max(abs(block.fields - ref.field)) / (1 + np.max(abs(ref.field))),
        "generator": np.max(abs(block.conservative - target)) / (1 + np.max(abs(target))),
        "leakage": block.leakage,
        "loss": np.max(abs(block.loss - expected)) / (1 + np.max(abs(expected))),
    }
    loss = loss_diagnostics(ref, block.loss)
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
    checks["loss nonpositive"] = loss["max_rate"] < 1.0e-10 * (1 + abs(loss["min_rate"]))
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
        "loss": loss,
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


def survey(slab, grid, closure, box, frequencies, tolerance, margin, spatial=0.0):
    """Compare the continuum, finite velocity and measured spectra at fixed drive."""
    ref = Discrete(slab, grid["nvpar"], grid["nmu"], grid["vpmax"])
    op = probe.operator(slab, grid, closure, spatial=spatial)
    rows = []
    if slab.point.case == "K4":
        from verification.wave_theory import model

        base = replace(
            slab, point=model("K4", k=slab.point.k, te=1 / slab.point.adiabatic, drive=0.0)
        )
        no_drive = dict(probe.blocks(probe.operator(base, grid, 0.0), ref))
        drive = (
            slab.point.species[0][-1]
            / model("K4", k=slab.point.k, te=1 / slab.point.adiabatic, drive=1.0).species[0][-1]
        )
        if drive <= 0:
            raise ValueError("K4 requires a positive drive for the threshold scan")
    for j, block in probe.blocks(op, ref):
        row = compare(ref, block, j, closure, box, frequencies, tolerance, spatial)
        if slab.point.case == "K4" and j:
            baseline = no_drive[j].conservative
            slope = (block.conservative - baseline) / drive
            row["drive_ratio"] = drive / j
            for key, loss in (("undamped", 0.0), ("damped", block.loss)):
                onset = dispersion.boundary(slab, j, baseline, slope, loss, margin)
                row[key + "_boundary"] = onset
                row["checks"][key + " onset"] = (
                    "relative_shift" in onset and abs(onset["relative_shift"]) < tolerance
                )
        rows.append(row)
    return {
        "rows": rows,
        "checks": {f"j={r['harmonic']} {k}": v for r in rows for k, v in r["checks"].items()},
    }
