# Issue 201: parallel damping and orbit corrections (prototype)

This branch holds the prototype of the two corrections for the GKW issue 201 numerical instability. The production solver in `gyaradax/` is identical to master. Everything here runs through investigation drivers that call the solver's precompute and field solve and replace selected linear operators.

- [derivations.md](derivations.md): the discrete free-energy identity, the damping correction, the orbit correction, the zonal stationary moment, their assumptions and the open derivation gaps.
- [results.md](results.md): every measurement collected so far, with the operator variant, the reference, whether the comparison is matched, and the status.

## The two corrections in one paragraph each

**Parallel damping.** The native fourth-difference damping damps electrons and ions at different rates, so it creates charge. Where polarization is weak, the potential does positive work on that charge and drives the fast mode on deck 3559. The correction writes the damping as a negative square of the discrete curvature and applies the inverse free-energy weight $K^{-1}$ to its output, so its contribution to the total free energy is $-\|\Delta f\|_\Xi^2$. With a local field solve for $\phi$ alone, $K^{-1}$ scales the charge output in each cell by $L/(L+S)$. The open-chain drivers still keep native damping on the four end rows, where this bound fails; see derivations.md §4.5.

**Orbit.** Streaming, mirror trapping and the parallel field force do not cancel in the discrete free energy. The correction removes their net work on closed or phase-connected lines and keeps only the outgoing characteristic flux on open lines. On closed zonal lines a separate constraint preserves the stationary orbit moment that carries the collisionless residual, for both transport and damping.

## Layout

| Path | Content |
|---|---|
| `prototype/damping.py` | curvature square, inverse charge weight, periodic slab coefficients |
| `prototype/orbit.py` | weighted adjoint and the closed-line orbit symmetric part |
| `prototype/open_orbit.py` | open-line orbit with characteristic boundary flux |
| `prototype/zonal_moment.py` | stationary orbit moment on circular and shaped Miller surfaces |
| `scripts/` | benchmark drivers and scorers behind the results in results.md |
| `tests/` | identity and regression tests of the prototype operators |
| `configs/` | Waltz, strong-drive KBM, kinetic linear and Cyclone nonlinear decks |
| `results/` | measured data cited in results.md |

## Running

From the repository root, with the project FP64 environment:

```bash
export PYTHONPATH=.:investigations/issue-201/prototype:investigations/issue-201/scripts JAX_ENABLE_X64=1
py=/system/apps/userenv/volkmann/jax_env/bin/python
JAX_PLATFORMS=cpu $py -m pytest -q investigations/issue-201/tests
```

Driver commands for each result are in the reproduction section of results.md. Drivers that run deck 3559 need the restricted GKW exports on the shared work drive. `scripts/centered_square_3559.py` also needs the archived checkpoint solver (`compare.py`), as described in results.md. Long runs need a free GPU (`CUDA_VISIBLE_DEVICES=N XLA_PYTHON_CLIENT_PREALLOCATE=false`).

## Provenance

This branch was assembled from master plus the orbit and shaped-zonal work at commit `02b1ace` (tag `archive/issue-201-shaped-z3`). Superseded drivers, intermediate notes and the handover are not carried over; the earlier branches were deleted and their tips are kept as the tags `archive/issue-201`, `archive/issue-201-shaped-z3` and `archive/issue-201-collision-correction`. The collision stencil work lives on `investigate/issue-201-collision-stencil`.
