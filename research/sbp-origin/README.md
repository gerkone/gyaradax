# SBP constrained origin: prototypes and validation

Research material behind the constrained SBP Fourier origin (kx = ky = 0), for review. The derivation is in `docs/numerics/sbp-origin.md`. The implementation is the stack `feat/sbp-origin-adiabatic`, `feat/sbp-origin-collisions`, `feat/sbp-origin-kinetic` and `feat/sbp-origin-em`. This directory is tracked only on the branch `research/sbp-origin` and is ignored on the implementation branches.

## Mathematical derivations

The [constrained-origin derivation](../../docs/numerics/sbp-origin.md) covers the adiabatic, kinetic electrostatic, electromagnetic and collisional operators implemented on the SBP branches. The [original origin analysis](derivations/origin-analysis.md) and [charge-continuity audit](derivations/origin-audit.md) document the frozen-origin formulation that motivated the change.

The [probe-free RK4 bound](derivations/sbp-timestep.md) derives a sufficient modal step for the undriven electrostatic case and checks it on the high-shear benchmark. The [coupled spectral-radius derivation](derivations/linear-timestep.md) and [filtered Gaussian probe derivation](derivations/filtered-probe.md) record successive approaches to bounding the general linear stage. These archived notes retain the implementation descriptions and parameter choices from their respective experiments. The integration branch removed the Arnoldi pilot in `e28c736`.

The [multispecies Landau prototype](derivations/landau.md) derives the coupled operator, its RK stage cost, and the theory benchmarks. Run `validation/landau_rates.py` for the discrete spectrum, initial exchange and isotropization, and steady parallel transport.

The [speed and Legendre proposal](derivations/legendre-landau.md) considers changing the velocity representation of the constrained origin. It defines a comparison with the staggered cylindrical Landau operator on `feat/sbp-origin-landau`.

## Prototypes

Dense numpy models that check the exact discrete identities (skewness, continuity, Maxwellian stationarity, constraint invariance, energy rates) to roundoff. Most take their geometry and grids from gyaradax. Run from this directory with `PYTHONPATH=<repo>:. JAX_PLATFORMS=cpu python <script>`. Each script writes its results (`.json`/`.jsonl`) next to itself; the committed results are from the runs quoted in the doc.

| Script | Topic | Doc section |
|---|---|---|
| `check.py` | Mixed-flux orbit, fixed-V box against energy box (one species, one mu) | Phase-space structure, energy box |
| `constrained.py` | Kinetic electrostatic origin, E_par multiplier, checkerboard current for even ns | Kinetic constraint, ns must be odd |
| `damping.py` | Cost of removing the checkerboard current three ways (rejected options) | ns must be odd |
| `dissipation.py` | Charge-exact damping P^T D0 P and v_par dissipation L^T K L | Dissipation and collisions |
| `em.py` | Electromagnetic origin: local multiplier, B_par pressure balance, M H metric | Electromagnetic constraint |
| `prod.py` | All identities on the benchmark grid (circular, 32 x 12, ns 18/19) | Verification |
| `matfree_check.py` | Matrix-free orbit equals the pairwise construction | Implementation |
| `real_orbit.py` | Defects of the production SBP orbit at the origin (continuity, Maxwellian) | Why the default origin is frozen |
| `adiabatic.py` | Adiabatic-electron origin, cut-weighted field, ion-electron collision pair | Adiabatic electrons |
| `collisions_spike.py`, `cut_collisions.py` | GKW stencil audit and the closed weak form (rejected: axis mass bias) | Collisions on the energy box |
| `axis_test.py` | Analytic Legendre-mode test near the velocity axis | Collisions on the energy box |
| `corner.py`, `corner_collisions.py` | Corner-quadrature collisions (chosen), local, coupled and accuracy runs | Collisions on the energy box |

## Validation

Runs of the implementation in cases where the origin carries the physics, judged against theory or, where it is valid, the native closure. Scripts need `PYTHONPATH=<repo>:<repo>/scripts/validation`. On the 128-core GPU nodes set `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8`, otherwise the SBP precompute oversubscribes OpenBLAS and takes hours. Results are in `validation/results/`.

| Script | Case | Result |
|---|---|---|
| `iaw_origin.py` | Ion acoustic wave, adiabatic electrons, tau 1 to 10 | omega within 0.19%, gamma within 1.5% of theory |
| `iaw_kinetic.py` | Ion acoustic wave, kinetic electrons (mass ratio 0.1, 0.04), electrostatic and with A_par / B_par (environment `IAW_BETA`, `IAW_BPAR`) | omega within 0.51%, gamma within 1.6% (2.0% with B_par at beta 0.01); native closure unstable at the kinetic origin |
| `mirror_origin.py` | Collisionless relaxation at eps 0.19, adiabatic electrons | SBP converges onto native (rms m = 1 difference 0.0045 to 0.0012) |
| `mirror_kinetic.py` | Same with kinetic electrons, electrostatic and electromagnetic (`MIRROR_BETA`, `MIRROR_BPAR`) | Grid convergence 0.038 to 0.0058; closures agree to 3e-4 |
| `current_relax.py` | Electron drift relaxation by electron-ion collisions (`RELAX_OPS` full, tp, pitch) | Electron drag at t = 0 within 0.02% of Landau theory; no ion recoil (no interspecies field-particle term, same in native) |
| `run_validation.py` | Collision drivers S1 and S2 from `scripts/validation/collisions.py` | S1 slowing within 0.13% of native; S2 moments conserved to 1e-9 |

Notes:

1. Light electrons need a fine v_par grid. The recurrence time 2 pi / (k_par v_te dv) must exceed the fit window, which limits the realistic mass ratio to about 1.5 wave periods at 1024 points.
2. The native closure is not a reference at the kinetic origin (its regularized field is unstable there), so the kinetic current relaxation uses native at kx = 0.02.
3. The collision operator lacks the interspecies field-particle response, so momentum and energy leave each species instead of passing to the other. The replacement is the linearized Landau operator in conservative weak form (in progress).
