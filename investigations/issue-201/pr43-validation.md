# PR 43 benchmark rerun and shaped Z3 control

On 3 December 2026, 27 Gyaradax jobs reproduced the nine PR 43 benchmark families using the repaired bare collision stencil, native Xu restoration, and production orbit and damping. All 123 scored comparisons passed. The suite also reported 20 measurements outside its scoring criteria. S2 separately passed its six conservation checks and its test-particle relaxation check. The collisionless families exercise production transport. The shaped stationary-moment correction was exercised in three additional Z3 runs.

![Nine benchmark families compared with native Gyaradax and CGYRO, C1 decay times, and the shaped Z3 residual](results/pr43-validation.png)

**Reading the figure.** Panel A shows the largest error divided by its tolerance within each family, using only points scored by every solver shown for that family. An error ratio of one is the acceptance limit. S1 and S2 have Gyaradax measurements only. The per-point table includes the additional points measured on each solver's own grid. Panel B shows all four standard C1 decay times, with the XCD acceptance intervals shaded. Panel C uses a separate unit-damping Z3 experiment. The dashed line is its independently calculated stationary residual. [Per-point measurements](results/pr43-validation.csv) · [S2 conservation and relaxation](results/pr43-s2.csv) · [Grid, velocity-domain and collision-background controls](results/pr43-grid-controls.txt)

## Results against theory and the archived solvers

| Family | What the rerun established |
|---|---|
| C1 | All four base-grid decay times passed, as did all four native Gyaradax and CGYRO values. At inverse aspect ratio 0.1 and collision frequency 0.001, refinement moved the rerun from 0.243 to 0.232 against 0.26324 from XCD. At 0.002 it moved from 0.263 to 0.262. The full-operator measurements have no XCD acceptance threshold. |
| S1 | All 24 slowing-down and momentum-loss measurements passed. The maximum absolute momentum-loss identity error was 0.134% on the base grid and 0.076% on the fine grid. |
| S2 | The test-particle distance to the Maxwellian fell to 0.00117, compared with 0.00685 in native Gyaradax and a limit of 0.01. The conserving operator's distance to the shifted Maxwellian was 0.302, compared with 0.300 for native Gyaradax. That distance has no specified tolerance. |
| Z1, Z2, Z3 | All 16 scored residuals passed across the aspect-ratio, radial-wavenumber and elongation scans. Five additional Z1 and Z2 points lay outside the scored range. |
| Z4 | All five frequencies and five damping rates passed. The largest rerun damping error was 38.6% at safety factor 3.5, within the 50% tolerance. |
| K1 | All 20 frequency and damping measurements passed. Archived CGYRO exceeded the 5% damping tolerance at the temperature ratio 10, with a 5.6% error. |
| E1 | All 30 scored frequencies and 19 scored damping rates passed. Eleven weak-damping points were unscored. For example, at the lower beta and perpendicular wavenumber times electron skin depth of 0.03, fine-grid damping was −0.00148 against −0.00030 from theory. |

The native Gyaradax notebook also passed all 123 scored comparisons. Archived CGYRO passed 56 of its 66 scored comparisons. Its ten misses comprised one K1 damping rate, four E1 frequencies and five E1 damping rates. The solvers have different scan coverage and resolutions. Each error in the CSV uses the theory and tolerance reported for that solver. The previous combined correction missed all four standard C1 decay times. That comparison changed orbit and damping as well as the collision treatment, so it cannot isolate the effect of the collision stencil. [Earlier comparison](/system/user/publicwork/volkmann/pr43-shaped-runs-ymj6g8oo/pr43-comparison.csv) · [C1 operator controls and long-time kinetic regrowth](collision-entropy.md)

## Shaped stationary-moment test

The standard Z3 scan tested the elongation dependence of the residual with production transport. To reproduce the loss of the stationary moment, three collisionless investigation runs used elongation 2, parallel damping 1, the gyroaveraged density launch, and the shaped orbit driver at commit `02b1ace`. Only the stationary-moment constraint changed in the matched pair. The refined constrained run increased parallel cells from 48 to 64 and parallel velocities from 160 to 320. Each trace ran through time 150.

| Constraint | Maximum relative moment drift | Mean potential over 80–150 |
|---|---:|---:|
| Disabled | 0.168881 | 0.156150 |
| Enabled | 1.17 × 10⁻¹⁴ | 0.182678 |
| Enabled, refined | 6.10 × 10⁻¹⁵ | 0.180983 |

The independent orbit calculation gives 0.180692. The refined residual is 0.16% higher. This matched test identifies the loss of the field-carrying moment when its constraint is disabled. Native Gyaradax and CGYRO comparisons in the figure cover the standard Z3 deck. The unit-damping experiment has no matching archived run from either solver. [Control measurements](results/pr43-shaped-control.csv) · [Z3 traces and logs](/system/user/publicwork/volkmann/issue201-z3-control-rerun.7ss4qSnc)

## Provenance

The suite reran on the issue-201 collision branch at `4e205e3` using the archived validation decks and an investigation-time replacement for collision precomputation. Native Gyaradax and CGYRO measurements come from the saved outputs of the four PR 43 validation notebooks at `5daeeb6`. Values retain notebook reporting precision. The CGYRO comparisons use those archived runs. The 27-job archive contains the per-case inputs, raw arrays and scoring driver. The figure can be rebuilt with `python investigations/issue-201/scripts/plot_pr43_validation.py`. [Rerun archive](/system/user/publicwork/volkmann/pr43-stencil-rerun.nzu4eJNh) · [PR 43 validation notebooks](https://github.com/gerkone/gyaradax/tree/5daeeb684da2bb5f67433d201067f379e9903796/notebooks/validation)
