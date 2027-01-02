"""Full velocity blocks of every parallel harmonic against the exact generator and the continuum."""

import numpy as np
from scipy.linalg import eigvalsh, null_space, schur
from scipy.optimize import brentq

from verification.checkerboard import observed

from . import dispersion, probe
from .response import Discrete, model


def block_errors(ref, block, operator, j):
    """Compare one measured block with the exact finite velocity matrices."""
    loss = operator.closure * ref.loss(j)
    if operator.spatial:
        loss += operator.spatial * ref.spatial_loss(block.ns, j)
    pairs = {
        "field": (block.fields, ref.field),
        "generator": (block.conservative, ref.generator(j)),
        "loss": (block.loss, loss),
    }
    errors = {k: np.max(abs(a - b)) / (1 + np.max(abs(b))) for k, (a, b) in pairs.items()}
    errors["leakage"] = block.leakage
    work = ref.metric @ block.loss
    rates = eigvalsh((work + work.conj().T) / 2, ref.metric)
    errors["loss_gain"] = max(0.0, rates[-1]) / (1 + abs(rates[0]))
    errors["fastest_loss"] = abs(rates[0])
    if not ref.drive.any():
        work = ref.metric @ block.conservative
        errors["conservative_work"] = np.max(abs(work + work.conj().T)) / (1 + np.max(abs(work)))
    # sources of a state without charge and current
    moments = np.stack((ref.charge, ref.current))
    induced = moments @ block.loss @ null_space(moments)
    errors["charge_source"], errors["current_source"] = np.linalg.norm(induced, axis=1)
    return errors


def root_errors(ref, block, j):
    """Compare the growing eigenvectors of one block with the roots of the continuum."""
    count, root = dispersion.continuum(ref.slab, j)
    # use a unitary basis to avoid ill-conditioned balancing of weakly coupled modes
    triangular, basis = schur(block.total, output="complex")
    values, vectors = np.linalg.eig(triangular)
    w = 1j * values
    growing = w.imag >= dispersion.FLOOR * max(1, j)
    errors = {"root_count": abs(int(growing.sum()) - count)}
    if root is None or growing.sum() != 1:
        return errors
    diff = w[growing][0] - root
    errors["growth"] = abs(diff.imag) / root.imag
    errors["frequency"] = abs(diff.real) / abs(root)
    if len(ref.slab.fields) > 1:
        fields = block.fields @ basis @ vectors[:, growing][:, 0]
        vector = np.linalg.svd(ref.slab.dielectric(j, root))[2][-1].conj()
        errors["polarization"] = max(dispersion.polarization_errors(ref, fields, vector).values())
    return errors


def harmonics(operator, ns, nvpar, nmu, vpmax, **physics):
    """Yield the largest error of every observable over the nonnegative harmonics.

    The first group compares with the exact finite velocity matrices and does not depend on
    the resolution. The second group compares with the Maxwellian continuum.
    """
    slab = model(physics.pop("model"), **physics)
    ref = Discrete(slab, nvpar, nmu, vpmax)
    grid = {"ns": ns, "nvpar": nvpar, "nmu": nmu, "vpmax": vpmax}
    largest, unresolved = {}, []
    for j, block in probe.blocks(probe.solver(operator, slab, grid), ref):
        groups = [block_errors(ref, block, operator, j)]
        for omega in dispersion.FREQUENCIES:
            groups.append(
                dispersion.frequency_response(ref, block.total, block.fields, j, omega * max(1, j))
            )
        try:
            groups.append(root_errors(ref, block, j))
        except ValueError as exc:
            unresolved.append(f"harmonic {j}: {exc}")
        for name, error in (item for group in groups for item in group.items()):
            # np.maximum keeps nonfinite values
            largest[name] = np.maximum(largest.get(name, 0.0), error)
    if unresolved:
        largest.pop("root_count", None)
        yield {"observable": "root_count", "unresolved": ", ".join(unresolved)}
    for name, error in largest.items():
        yield observed(name, error)


def onset(operator, ns, nvpar, nmu, vpmax, k, te, margin):
    """Find the drive at which a mode grows by ``margin`` per harmonic, relative to K4.

    A neutral finite spectrum has no negative growth to bracket, so the margin is positive.
    """
    grid = {"ns": ns, "nvpar": nvpar, "nmu": nmu, "vpmax": vpmax}
    blocks = []
    for drive in (0.0, 1.0):
        slab = model("K4", k=k, te=te, drive=drive)
        ref = Discrete(slab, nvpar, nmu, vpmax)
        blocks.append(dict(probe.blocks(probe.solver(operator, slab, grid), ref)))
    ratios = np.array([0.0, 0.5, 0.9, 0.97, 1.0, 1.03, 1.1, 1.5, 2.0])
    onsets = []
    for j in range(1, ns // 2 + 1):
        base, unit = (b[j].conservative for b in blocks)

        def growth(ratio, base=base, slope=unit - base, loss=blocks[0][j].loss, j=j):
            rate = base + j * ratio * slope + loss
            return np.linalg.eigvals(rate).real.max() / j - margin

        above = np.array([growth(r) for r in ratios]) > 0
        crossings = np.flatnonzero(np.diff(above))
        if len(crossings) != 1 or above[0]:
            raise ValueError(f"No unique onset of harmonic {j} up to twice the threshold")
        i = crossings[0]
        onsets.append(brentq(growth, ratios[i], ratios[i + 1], xtol=1e-8))
    yield observed("critical_drive", max(onsets, key=lambda r: abs(r - 1)), 1.0)
