"""Propagate the kinetic, sampling, and reference errors through coarse zonal feedback."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from zonal_common_field import cubic_restriction, first_alias_weight, setup


def run(folder, ns):
    fine, f0, field, rhs = setup(ns, 1280)
    coarse, c0, coarse_field, coarse_rhs = setup(ns, 160)
    weight = first_alias_weight(fine["vpgr"])
    restrict = cubic_restriction(fine["vpgr"], coarse["vpgr"])
    # Independent coarse responses to alias, kinetic, remaining sampling,
    # reference refinement, and the complete defect (closure control).
    initial = (f0, c0, *(jnp.zeros_like(c0) for _ in range(5)))

    def potentials(state, prescribed):
        f, c, *responses = state
        alias = field(weight*f)
        sampled = coarse_field(restrict(f))
        resolved = field(f)
        native = coarse_field(c)
        kinetic = native - sampled
        sources = (alias, kinetic, sampled - resolved - alias,
                   resolved - prescribed, native - prescribed)
        return alias, kinetic, tuple(source + coarse_field(response)
                                     for source, response in zip(sources, responses))

    def sample(state, history):
        def step(old, stages):
            def stage(y, j):
                prescribed = stages[j]
                _, _, phis = potentials(y, prescribed)
                rates = (rhs(y[0], prescribed), coarse_rhs(y[1], prescribed),
                         *(coarse_rhs(response, phi) for response, phi in zip(y[2:], phis)))
                return tuple(o + (.00625/(4-j))*r for o, r in zip(old, rates)), None
            return jax.lax.scan(stage, old, jnp.arange(4))
        state, _ = jax.lax.scan(step, state, history)
        return state, observe(state)

    def observe(state):
        # Reference and total channels include the driver at output. Subtract
        # its archived field when scoring the corresponding excursions.
        direct, kinetic, phis = potentials(state, 0.)
        return jnp.stack([jnp.sum(coarse["ints"]*p[:, -1, 0]) for p in (direct, kinetic, *phis)])

    advance = jax.jit(lambda state, h: jax.lax.scan(sample, state, h))
    state = initial
    trace = []
    for chunk in range(10):
        state, obs = advance(state, np.load(folder/f"s{ns}-stage-{chunk}.npy"))
        trace.append(np.asarray(obs))
        print(f"{ns} poloidal cells, t={10*(chunk+1)}", flush=True)
    values = np.vstack((np.asarray(observe(initial)), *trace))
    names = ("direct", "kinetic_direct", "coupled", "kinetic", "other_sampling",
             "refined_field", "coarse")
    np.savez(folder/f"s{ns}-alias-feedback.npz", t=np.arange(801)/8, **dict(zip(names, values.T)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("ntheta", type=int, choices=[48, 96])
    args = parser.parse_args()
    run(args.folder, args.ntheta)
