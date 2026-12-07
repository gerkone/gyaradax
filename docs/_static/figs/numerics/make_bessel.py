"""Generate the gyroaverage figure with python -m docs._static.figs.numerics.make_bessel."""

from pathlib import Path

import jax
import matplotlib
import numpy as np
from scipy.special import jv

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from gyaradax.operators.bessel import j0, j1_hat

x = np.linspace(0, 65, 1301)
r = np.geomspace(1e-12, 1e8, 2401)
fig, (values, errors) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
for n, fn, label in ((0, j0, r"$J_0(x)$"), (1, j1_hat, r"$2J_1(x)/x$")):
    values.plot(x, fn(x), label=label)
    ref = jv(n, r)
    if n == 1:
        ref *= 2 / r
    scaled = abs(np.asarray(fn(r)) - ref) * np.maximum(1, r) ** (n + 0.5)
    errors.semilogx(r, scaled / np.finfo(float).eps, ".", ms=2, label=label)
values.axvline(60.22414810990433, color="0.5", ls=":", label="high-shear grid maximum")
values.set(xlabel="Bessel argument", ylabel="Gyroaverage")
errors.set(xlabel="Bessel argument", ylabel="Envelope-scaled error (FP64 epsilons)")
for axis in (values, errors):
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
fig.savefig(Path(__file__).with_name("bessel_gyroaverages.png"), dpi=150)
