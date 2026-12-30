"""Account for the energy of an open packet."""

import jax.numpy as jnp
import numpy as np
from scipy.integrate import simpson


def budgets(op, lines, state):
    """Return the packet budget of each requested (chain, line) pair."""
    h, _ = op.lift(state)
    z = tuple(x / t.fm for x, t in zip(h, op.grids, strict=True))
    weak, outward = op.stream(z)
    losses = op.numerical(state, z)[0]
    rows = []
    for chain, i in lines:
        k = op.chains.index(chain)
        rows.append(_budget(chain, state, z, weak[k], outward[k], losses)[i])
    return jnp.stack(rows)


def _budget(chain, state, lifted, weak, outward, losses):
    """Measure undriven energy, end loss and flux through interior cuts on every line."""
    x = [chain.gather(v, i) for i, v in enumerate(state)]
    z = [chain.gather(v, i) for i, v in enumerate(lifted)]
    energy = core = work = 0.0
    masks = []
    for v, h, scale, norm, rate in zip(x, z, chain.scale, chain.norm, weak, strict=True):
        density = (v.conj() * h * scale * norm).real.sum(axis=0) / 2
        mask = np.zeros(v.shape[-1])
        mask[4:-4] = 1.0
        masks.append(mask)
        energy += density.sum(axis=-1)
        core += density @ mask
        work += (h.conj() * rate).real.sum(axis=(0, 2))
    q = chain.grid.q
    cut = q(masks[0] * z[0]) - masks[1] * q(z[0])
    inward = ((chain.current * z[1]).conj() * cut).real.sum(axis=(0, 2))
    loss = jnp.zeros_like(energy)
    core_loss = jnp.zeros_like(core)
    for pair in losses.values():
        for i, rate in enumerate(pair):
            weak_rate = chain.gather(rate, i) * chain.scale[i] * chain.norm[i]
            power = (z[i].conj() * weak_rate).real.sum(axis=0)
            loss -= power.sum(axis=-1)
            core_loss -= power @ masks[i]
    return jnp.stack((energy, core, outward, inward, work + outward, loss, core_loss), axis=-1)


def summary(chain, history, dt, duration):
    total, core, outward, inward, defect, loss, core_loss = history.T
    numerical = simpson(loss, dx=dt) / total[0]
    outflow = simpson(outward, dx=dt) / total[0]
    return {
        "centres": len(chain.grid.x),
        "faces": len(chain.grid.y),
        "initial_energy": total[0],
        "residual_energy_fraction": total[-1] / total[0],
        "net_outflow_fraction": outflow,
        "numerical_loss_fraction": numerical,
        "energy_balance_defect": 1 - total[-1] / total[0] - outflow - numerical,
        "interior_balance_defect": (core[-1] - core[0] - simpson(inward - core_loss, dx=dt))
        / total[0],
        "max_work_defect": np.max(abs(defect)) * duration / total[0],
    }
