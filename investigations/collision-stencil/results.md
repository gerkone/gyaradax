# Entropy-flux collision stencil: results

Measurements for the stencil derived in [derivations.md](derivations.md), with the same notation. "Native" is the production `collision_differential_numu` stencil. "Repaired" is the entropy-flux stencil $C_0f=-W^{-1}A^*A(F^{-1}f)$, applied through [prototype/collision_packed.py](prototype/collision_packed.py). Both keep the native Xu restoration where the deck enables it. The production solver still uses the native stencil.

## 1. Summary

| Check | Kind | Outcome |
|---|---|---|
| Native bare stencil admits positive work | local audit, S1 and S2 grids | yes, both cutoffs; the defect shrinks under refinement |
| Repaired bare work equals $-\lVert Aq\rVert^2$ | unit tests, audit | holds to roundoff |
| Repaired closed-grid Maxwellian null and density | unit tests, audit | holds to roundoff |
| Slowing-down identity and Lorentz quadrupole rate | local audit | within 0.15% and 0.25% on the base grids |
| Spurious damping of isotropic $q=s^4$ | local audit | nonzero, falls by 4 per grid doubling |
| PR 43 nine-family suite, repaired stencil | 27 GPU jobs | 123/123 scored comparisons pass; native also passes 123/123, so the suite does not separate the stencils |
| XCD C1 decay time, production orbit and damping | GPU, matched native control at one point | all four base-grid points within tolerance |
| C1 late kinetic regrowth | GPU, matched native control to $\nu t=16$ | present for both stencils at comparable rates; cause undetermined |
| Collision work in the field-coupled free energy | archived follow-on | positive cross term, open |

## 2. Local velocity-space checks

All rows come from [results/collision-entropy.csv](results/collision-entropy.csv), produced by [prototype/collision_entropy.py](prototype/collision_entropy.py). Rerunning the audit on this branch reproduces the CSV to $3\times10^{-15}$.

**Witness construction.** For each case the audit builds an $H$-orthonormal basis of the 10 polynomials $x^{2a+p}r^{2b}$ with $a+b\le3$ and parity $p$, times $F$. "Native max" is the largest eigenvalue of the native Hermitian part in that subspace, in units of $\nu$, normalized by $\lVert f\rVert_H^2$. Its eigenvector is the native witness. "Repaired on witness" is the repaired work on that same vector. "Repaired max" is the largest eigenvalue of the repaired Hermitian part in the subspace. The subspace maximum is a lower bound on the full-space maximum. The full-space sign of the bare repaired operator follows from the identity, not from this audit.

### 2.1 Bare operators, no restoration

| Case | Grid | Cutoff | Parity | Native max | Repaired on witness | Repaired max |
|---|---|---|---|---:|---:|---:|
| S2 pitch | 64 x 32 | open | even | +0.005650 | -0.005572 | $-2\times10^{-10}$ |
| S2 pitch | 64 x 32 | closed | even | +0.006609 | -0.005533 | $6\times10^{-16}$ |
| S2 pitch | 128 x 64 | open | even | +0.000973 | -0.000800 | $-3\times10^{-10}$ |
| S2 pitch | 128 x 64 | closed | even | +0.001559 | -0.001279 | $8\times10^{-16}$ |
| S2 test particle | 64 x 32 | open | even | $+4.069\times10^{-5}$ | $-4.135\times10^{-5}$ | $-9\times10^{-8}$ |
| S2 test particle | 64 x 32 | closed | even | $+4.071\times10^{-5}$ | $-4.135\times10^{-5}$ | $-6\times10^{-31}$ |
| S1 test particle | 288 x 72 | open | even | $+1.560\times10^{-6}$ | $-1.566\times10^{-6}$ | $-2\times10^{-9}$ |
| S1 test particle | 384 x 96 | open | even | $+4.921\times10^{-7}$ | $-4.975\times10^{-7}$ | $-3\times10^{-9}$ |

All odd-parity native maxima for these cases are negative. The repaired maximum is nonpositive to roundoff in every bare row, as the identity requires.

### 2.2 With native Xu restoration

| Case | Grid | Cutoff | Native max | Repaired on witness | Repaired max |
|---|---|---|---:|---:|---:|
| S2 conserving, even | 64 x 32 | open | +0.035435 | +0.036615 | +0.036683 |
| C1 ion-ion pitch, $\epsilon=0.1$ | 96 x 16 | open | +0.046687 | +0.045829 | +0.046101 |
| C1 ion-ion pitch, $\epsilon=0.1$ | 144 x 24 | open | +0.046936 | +0.046707 | +0.046748 |
| C1 full operator, ion-ion, $\epsilon=0.1$ | 96 x 16 | closed | +0.018709 | +0.018835 | +0.018981 |

Here $\epsilon$ is the inverse aspect ratio of the C1 geometry. With restoration both operators have positive instantaneous work, as derived in [derivations.md Section 5.3](derivations.md#53-the-restored-operator-cannot-be-dissipative-for-every-input). The repaired value is sometimes below and sometimes above the native one. These rows say nothing about growth; they show that the restored operator is not a dissipation test. The adjoint null residuals of the conserved moments are below $3\times10^{-14}$ in every row where they apply.

### 2.3 Maxwellian residual of the native bare stencil

$\lVert C_{\rm n}F\rVert_H/(\nu\lVert F\rVert_H)$ on cells at least two away from every velocity boundary. The values are identical for both cutoffs.

| Case | Grid | Residual |
|---|---|---:|
| S2 pitch | 64 x 32 | 0.007752 |
| S2 pitch | 128 x 64 | 0.001953 |
| S2 test particle | 64 x 32 | 0.007404 |
| S1 test particle | 288 x 72 | 0.001507 |
| S1 test particle | 384 x 96 | 0.000845 |
| C1 pitch, $\epsilon=0.1$ | 96 x 16 | 0.015699 |
| C1 pitch, $\epsilon=0.1$ | 144 x 24 | 0.006893 |

The repaired closed-grid residual $\lVert C_0F\rVert$ and the density moment are zero to roundoff in [tests/test_entropy_stencil.py](tests/test_entropy_stencil.py).

### 2.4 Physics identities

- **Slowing down (S1).** The initial parallel-momentum loss of the S1 beam under the repaired operator, divided by the integral of the continuum drift $-2\nu x[\operatorname{erf}(s)-2se^{-s^2}/\sqrt\pi]/s^3$ over the same beam, is 1.00145 at 288 x 72 and 1.00082 at 384 x 96.
- **Lorentz quadrupole (S2 pitch, closed).** For $q=x^2-r^2/2$ the continuum angular eigenvalue is $-6D_{\theta\theta}/s^2$. Discrete work divided by the quadrature of the continuum work is 0.99755 at 64 x 32 and 0.99939 at 128 x 64.
- **Isotropic $q=s^4$ (S2 pitch, closed).** The continuum work is zero. The repaired work, normalized by $\nu\lVert f\rVert_H^2$ without subtracting the mean, is $-5.066\times10^{-4}$ at 64 x 32 and $-1.267\times10^{-4}$ at 128 x 64, a ratio of 4.00. This matches the closed form of [derivations.md Section 4.5](derivations.md#45-what-the-pitch-rows-annihilate).

## 3. PR 43 nine-family rerun

On 3 December 2026, 27 GPU jobs reran the nine PR 43 benchmark families with the repaired stencil, native Xu restoration and production orbit and damping, at issue-201 commit `4e205e3`. Native gyaradax and CGYRO values are the saved outputs of the PR 43 validation notebooks at `5daeeb6`. [Per-point table](results/pr43-validation.csv) · [S2 checks](results/pr43-s2.csv) · [Grid and background controls](results/pr43-grid-controls.txt) · [Figure](results/pr43-validation.png) · [Rerun archive](/system/user/publicwork/volkmann/pr43-stencil-rerun.nzu4eJNh)

| Solver | Scored pass | Scored fail | Not judged |
|---|---:|---:|---:|
| Repaired rerun | 123 | 0 | 20 |
| Native gyaradax | 123 | 0 | 20 |
| CGYRO (archived) | 56 | 10 | 13 |

The repaired and native results pass the same 123 comparisons. The suite therefore does not discriminate between the stencils and is not evidence for the repair beyond showing that it does not break these observables. C1, S1 and S2 are the PR 43 collision families; the other six test collisionless zonal-flow, GAM and wave physics with production transport. Panel C of the figure is a shaped Z3 orbit control that belongs to the issue-201 orbit work.

Collision families:

- **C1.** All four base-grid decay times pass (Section 4). Native notebook values at the same points are 0.243, 0.271, 0.442 and 0.474. At $\epsilon=0.1$, $\nu=0.001$, refinement moves the rerun from 0.243 to 0.232. The full-operator rows have no XCD threshold and are not judged.
- **S1.** All 24 slowing-down comparisons pass. The largest momentum-loss identity error is 0.134% on the base grid and 0.076% on the fine grid. The initial drag differs from the narrow-beam ODE by -0.040% and +0.025%.
- **S2.** Both solvers pass all six scored conservation checks and the test-particle relaxation check:

| S2 observable | Repaired | Native | Tolerance |
|---|---:|---:|---:|
| Pitch density change | $-2.854\times10^{-6}$ | $-1.112\times10^{-6}$ | $10^{-4}$ |
| Pitch energy change | $-1.982\times10^{-5}$ | $+2.777\times10^{-4}$ | $10^{-3}$ |
| Test-particle density change | $-5.285\times10^{-6}$ | $-1.497\times10^{-6}$ | $10^{-4}$ |
| Conserving density change | $-3.679\times10^{-5}$ | $-1.728\times10^{-5}$ | $10^{-4}$ |
| Conserving momentum change | $-3.748\times10^{-10}$ | $-3.787\times10^{-10}$ | $10^{-8}$ |
| Conserving energy change | $-1.479\times10^{-16}$ | $-2.515\times10^{-15}$ | $10^{-8}$ |
| Test-particle distance to Maxwellian | 0.00117 | 0.00685 | 0.01 |
| Conserving distance to shifted Maxwellian | 0.302 | 0.300 | not judged |

The S2 evolution uses the open cutoff, so density is not exactly conserved by either stencil.

## 4. XCD C1 decay

Deck: circular, ion-ion pitch scattering with native Xu momentum restoration, $q=1.4$, $k_x=0.01$. The observable is the first time the GAM-smoothed potential, normalized to its launch value, stays below the one-e-fold level of Xiao, Catto and Dorland, Eq. (26) ([doi:10.1063/1.2718519](https://doi.org/10.1063/1.2718519)). Tolerances are 15% at $\epsilon=0.1$ and 25% at $\epsilon=0.2$. Base grid $(N_s,N_{v_\parallel},N_\mu)=(64,96,16)$, fine grid $(96,144,24)$, $\Delta t=0.01$. [results/xcd-c1-decay.csv](results/xcd-c1-decay.csv) · [Traces and driver](/system/user/publicwork/volkmann/pr43-shaped-runs-ymj6g8oo/xcd-native-restoration)

$\epsilon=0.1$, XCD $\nu t_d=0.26324$:

| Grid, $\nu$ | Repaired, production orbit and damping | Repaired, investigation orbit and damping |
|---|---:|---:|
| Base, 0.001 | 0.243 (-7.7%) | 0.151 (-42.6%) |
| Base, 0.002 | 0.263 (-0.1%) | 0.170 (-35.4%) |
| Fine, 0.002 | 0.262 (-0.5%) | 0.155 (-41.1%) |

Matched native controls at base grid, $\nu=0.002$: 0.271 (+2.9%) with production orbit and damping, 0.171 (-35.0%) with investigation orbit and damping. Within each transport configuration the stencil changes the decay time by at most 0.008. The 35 to 43% shift tracks the combined orbit and damping change, and these runs do not apportion it between the two.

$\epsilon=0.2$, XCD $\nu t_d=0.51501$, base grid, repaired, production orbit and damping: 0.4435 (-13.9%) at $\nu=0.001$ and 0.4760 (-7.6%) at $\nu=0.002$. These runs end at $\nu t=1.8$ and have no matched native rerun; the native notebook gives 0.442 and 0.474.

## 5. Late-time regrowth

Two launches on the base grid at $\epsilon=0.1$, $\nu=0.002$, repaired stencil, production orbit and damping: the smooth benchmark launch and a broadband launch (Maxwellian envelope times complex Gaussian noise in velocity and along the field line, seed 201). The kinetic diagnostic is the norm of the distribution at the positive radial mode with weights $w_{v_\parallel}w_\mu/(\lvert\mathtt{ffun}\rvert F)$. The field diagnostic is the modulus of the unnormalized flux-surface-averaged potential. The two sample different parts of the state.

To $\nu t=6$: the smooth kinetic norm reaches its minimum at $\nu t=2.04$ and rises 5.5% by $\nu t=6$; the broadband norm reaches its minimum at 2.28 and rises 4.3%. The smooth mean normalized potential over $5\le\nu t\le6$ is 0.00401 (base) and 0.00402 (fine), against 0.00508 from XCD, about 21% low. [results/xcd-c1-late.csv](results/xcd-c1-late.csv)

Matched control: the identical broadband launch with both stencils to $\nu t=16$. Both reach their minimum at $\nu t=2.28$. [results/xcd-c1-stability.csv](results/xcd-c1-stability.csv) · [Figure](results/xcd-c1-stability.png)

| Window in $\nu t$ | Repaired kinetic slope | Native kinetic slope | Repaired potential slope | Native potential slope |
|---|---:|---:|---:|---:|
| [2, 4] | +0.00931 | +0.00978 | -0.1397 | -0.1387 |
| [4, 6] | +0.01216 | +0.01331 | -0.0435 | -0.0438 |
| [6, 8] | +0.00917 | +0.01047 | -0.0202 | -0.0207 |
| [8, 12] | +0.00629 | +0.00768 | -0.0091 | -0.0097 |
| [12, 14] | +0.00461 | +0.00616 | -0.0048 | -0.0055 |
| [14, 16] | +0.00390 | +0.00558 | -0.0035 | -0.0041 |

Slopes are fitted logarithmic slopes per unit $\nu t$. At $\nu t=16$ the repaired norm is 10.8% above its minimum and 4.98% of its first sample; the native norm is 12.8% above its minimum and 5.10% of its first sample.

Both stencils show comparable slow kinetic regrowth while the potential amplitude decays in every window. The positive kinetic slope declines with time for both. These traces cannot distinguish a growing eigenmode from a transient approaching a residual, and no component budget was measured. The cause is undetermined.

## 6. Withdrawn follow-on and two findings

A later experiment applied the stencil to the nonadiabatic $h$ in a production electrostatic Lorentz path, added optional gyro-orbit diffusion, and ran a one-cell "midplane pitch" deck against CGYRO. It was withdrawn. The GKW and gyaradax input had one open parallel cell while CGYRO had eight points on a closed line, the launches were independent, gyro-orbit diffusion changed the collision model, and the full operator still grew through parallel streaming and the parallel field term. It is not part of this prototype and lives only in local commit `0fedeb7` on branch `investigate/issue-201-collision-correction`. Two of its results concern the stencil itself.

**(a) Field-coupled cross term.** With the potential responding to $f$, the free-energy rate pairs $C_0f$ with $h$ and leaves the cross term of [derivations.md Section 6](derivations.md#6-coupling-to-fields). On the 16 x 8 velocity grid of that deck, the largest instantaneous amplitude growth rate of the full free energy due to $C_0f$ was $+2.20004\times10^{-5}$ per GKW time unit. The negative-square proof covers collisions in the kinetic norm only. The two constructions that remove the term are untested here.

**(b) Damping of isotropic functions.** With closed velocity cutoffs and no gyro-orbit diffusion, the discrete pitch operator in that path gave work consistent with zero for the $v^2$ (here $s^2$) probe but not for $v^4$. With the discrete Maxwellian-weighted mean subtracted, the normalized $v^4$ work was $-0.81028$ on 16 x 8 and $-0.20333$ on 32 x 16, in inverse GKW time units. The velocity matrix had exactly two numerical null directions on both grids, at a threshold of $10^{-12}$ of its spectral radius. These numbers use a different deck, normalization and mean subtraction from the $s^4$ rows of Section 2.4 and are not directly comparable to them; both fall by a factor of four per doubling, consistent with the $O(\Delta^2)$ closed form.

The same archive reports a manufactured-solution check of the pitch operator: for $h=F(1+x)E(s^2)$ with $E(z)=[1-((z-2.5)/2)^2]_+^5$, the global relative error of the angular term in the $W/F$ norm was 3.515, 1.131, 0.3056, 0.07809 and 0.01964 from 32 x 16 to 512 x 256, with observed orders 1.97 and 1.99 on the last two refinements. The operator converges at second order, with relative error above 1 on 32 x 16 and 64 x 32 even though the work identity holds on every grid. The script and data for this check are not on this branch.

## 7. Proposed next measurements

None of these have been run.

1. Build one reproducible entry point from the archived [packed adapter](/system/user/publicwork/volkmann/pr43-stencil-rerun.nzu4eJNh/suite/corrected.py) and the [trace driver](/system/user/publicwork/volkmann/pr43-shaped-runs-ymj6g8oo/xcd-native-restoration/run.py), with explicit stencil, transport and output directory. On GPU, compare the packed action with the sparse flux action on identical inputs, including a complex grid-scale probe on the first, central and last parallel planes, the bare work against $-\lVert Aq\rVert^2$, the Xu increment against native restoration of the repaired self contribution, and an ion plus electron-background probe.
2. S2 open cutoff, bare pitch, 64 x 32 and 128 x 64: feed each grid's native witness to both stencils through `collision_term` and check the launch rates (+0.005650 and -0.005572 on 64 x 32) against the short-time decay of $\log\lVert f\rVert$ at two timesteps.
3. S2 closed cutoff: packed Maxwellian residual and density moment, quadrupole ratio and $s^4$ work under refinement; then the PR S2 relaxation on the fine grid for all three variants and both stencils.
4. C1 broadband, base grid, $\epsilon=0.1$, $\nu=0.002$, seed 201: replay the native and repaired pair to $\nu t=16$ with checkpoints and a component budget (bare collisions, restoration, streaming and drifts, numerical damping, field response) summed against the measured change of the diagnostic. Repeat the late windows at half timestep. If a positive slope survives, rerun both stencils on the fine grid from a common restricted perturbation, then extract a candidate mode and measure its residual under the full linear operator.
5. Only if the stencil is to be combined with the investigation transport: two smooth C1 hybrids (investigation orbit with production damping, and the reverse) to separate the orbit and damping contributions to the decay-time shift.

Findings (a) and (b) have no queued measurement.

## 8. Reproduction

From the worktree root, on CPU:

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=4 \
  PYTHONPATH=.:investigations/collision-stencil/prototype \
  /system/apps/userenv/volkmann/jax_env/bin/python \
  investigations/collision-stencil/prototype/collision_entropy.py > /tmp/collision-entropy.csv
JAX_PLATFORMS=cpu PYTHONPATH=. /system/apps/userenv/volkmann/jax_env/bin/python \
  -m pytest -q investigations/collision-stencil/tests
```

The first command writes the audit to standard output; compare it with [results/collision-entropy.csv](results/collision-entropy.csv). The tests in [tests/test_entropy_stencil.py](tests/test_entropy_stencil.py) check the packed stencil against the sparse flux form, the work identity for open and closed cutoffs with and without speed diffusion, and the closed-grid Maxwellian null and density conservation. [scripts/plot_pr43_validation.py](scripts/plot_pr43_validation.py) rebuilds [results/pr43-validation.png](results/pr43-validation.png) in place from the CSVs in `results/`. The GPU runs are archived at the absolute paths linked above and are not reproducible from this directory alone.
