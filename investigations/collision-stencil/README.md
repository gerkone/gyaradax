# Dissipative collision stencil (prototype)

This branch holds the prototype of a dissipative replacement for the bare velocity-space collision stencil. The production solver in `gyaradax/` is identical to master. The prototype builds the stencil coefficients and hands them to the unchanged solver `collision_term`, which applies them with its existing nine-point velocity shifts and the native Xu restoration.

- [derivations.md](derivations.md): why the native stencil admits positive work, the entropy-flux construction, the restoration, the coupling to fields, and the open gaps.
- [results.md](results.md): local velocity-space checks, the PR 43 benchmark rerun, the XCD C1 decay and the late-time behaviour.

The work came out of the PR 43 benchmark audit. It is independent of the issue 201 damping and orbit corrections on `investigate/issue-201-damping-orbit`. Deck 3559 of issue 201 is collisionless.

## Layout

| Path | Content |
|---|---|
| `prototype/collision_entropy.py` | entropy-flux rows `flux_rows` and the local work audit |
| `prototype/collision_packed.py` | packs the flux form into the solver's nine velocity shifts |
| `tests/test_entropy_stencil.py` | packed stencil through the solver against the sparse flux form, work sign, Maxwellian null, density |
| `scripts/plot_pr43_validation.py` | figure of the PR 43 rerun |
| `results/` | measured data cited in results.md |

## Running

From the repository root, with the project FP64 environment:

```bash
export PYTHONPATH=.:investigations/collision-stencil/prototype JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
py=/system/apps/userenv/volkmann/jax_env/bin/python
$py -m pytest -q investigations/collision-stencil/tests
$py investigations/collision-stencil/prototype/collision_entropy.py > audit.csv
```

The audit output reproduces `results/collision-entropy.csv` to a relative difference of $3\times10^{-15}$.

## Provenance

Assembled from master plus the collision commits `a72c433` to `c048cea` of the former branch `investigate/issue-201-collision-correction`, now tag `archive/issue-201-collision-correction`. The packing adapter comes from the archived follow-on at commit `0fedeb7`, the tip of that tag. That follow-on (an electrostatic Lorentz path acting on the nonadiabatic distribution, optional gyro-orbit diffusion and the one-cell midplane experiments) is not carried over; results.md records its two findings about the stencil.
