"""Variable transit metric with unchanged physical streaming and field response."""

from dataclasses import replace

import numpy as np
from scipy.linalg import expm

from verification.checkerboard import observed
from verification.staggered.core.velocity import unfold

from . import probe
from .response import Discrete, Slab, model


def passive():
    """Equal and opposite perturbations on identical populations cancel in the field solve."""
    ion = (1.0, 1.0, 1.0, 0.5, 0.0, 0.0)
    point = replace(model("K2").point, species=(ion, ion, (1.0, -1.0, 1.0, 1.0, 0.0, 0.0)))
    return Slab(point, point.fields)


def transit(operator, ns, nvpar, nmu, vpmax, warp, coupled):
    """Compare the lossless rate with an exact wave at three transit phases.

    The wave is a passive characteristic or a self-consistent electromagnetic slab wave.
    """
    slab = model("A") if coupled else passive()
    n = ns
    ref = Discrete(slab, nvpar, nmu, vpmax)
    grid = {"ns": ns, "nvpar": nvpar, "nmu": nmu, "vpmax": vpmax}
    op = probe.solver(operator.undamped, slab, grid, warp=warp)
    coordinates = [(np.arange(n + face) + 0.5 - 0.5 * face) / n - 0.5 for face in range(2)]
    profiles = [np.exp(1j * (2 * np.pi * s + warp * np.sin(2 * np.pi * s))) for s in coordinates]

    def lift(x):
        g = (x / ref.mass).reshape(ref.shape)
        return tuple(
            ((g + (-1) ** i * g[:, ::-1]) / 2)[:, op.nv // 2 :, :, None, None, None]
            * u[:, None, None]
            for i, u in enumerate(profiles)
        )

    def scaled(pair):
        return np.stack(
            [
                np.asarray(unfold(x, sign, op.nv)).reshape(len(ref.mass), -1)[:, :n]
                * ref.mass[:, None]
                for x, sign in zip(pair, (1, -1), strict=True)
            ]
        )

    gen = ref.generator(1)
    if coupled:
        initial = ref.lift[:, 0] + 0.1j * ref.lift[:, 1]
    else:
        initial = ref.lift[:, 0].reshape(ref.shape).copy()
        initial[1] *= -1
        initial[2] = 0
        initial = initial.ravel()
    initial = initial / np.linalg.norm(initial)
    rows = []
    for time in (0.0, 0.5, 1.0):
        if coupled:
            x = expm(time * gen) @ initial
            derivative = gen @ x
        else:
            x = initial * np.exp(-1j * ref.velocity * time)
            derivative = -1j * ref.velocity * x
        state = lift(x)
        rate = op.rhs(state, dissipative=False)
        expected = scaled(lift(derivative))
        diff = scaled(rate) - expected
        reference = np.linalg.norm(expected)
        spectrum = np.fft.fft(diff, norm="ortho")
        high = np.abs(np.fft.fftfreq(n)) >= 0.375
        fields = op.fields(state)
        field_error = max(
            np.max(abs(np.asarray(f).ravel() - u * a))
            for f, u, a in zip(
                fields[: len(slab.fields)], profiles[: len(slab.fields)], ref.field @ x, strict=True
            )
        )
        dual = op.dual(state)
        work = sum(np.vdot(a, b).real for a, b in zip(dual, rate, strict=True))
        norm = sum(np.vdot(a, b).real for a, b in zip(dual, state, strict=True))
        rows.append(
            {
                "rate": np.linalg.norm(diff) / reference,
                "upper_band_rate": np.linalg.norm(spectrum[..., high]) / reference,
                "field": field_error,
                "work": abs(work) / norm,
            }
        )
    for name in rows[0]:
        yield observed(name, np.max([row[name] for row in rows]))
