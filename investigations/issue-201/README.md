# Issue 201 investigation

**Parallel artificial damping drives the fast numerical mode on deck 3559.** Gyaradax and GKW reproduce the same fast mode. The damping stencil acts at different rates on ions and electrons, breaking a cancellation in their charge. Where polarization is weak, the resulting potential does positive work. On the unstable checkpoint, the damping contributes −0.345 to growth through kinetic work and +2.639 through electric work, accounting for +2.294 of the observed +2.607 in GKW units. Removing just 6% of the charge generated from neutral perturbations at the four weakest-polarization cells makes both tracked fast branches decay. [Work budget](results/3559-checkpoint-work.csv) · [Local intervention](results/3559-sensitivity-controls.csv)

## Selected correction

In the investigation drivers, form the raw parallel damping of the physical distribution as a quadrature-weighted negative square of its discrete curvature. On centered rows, multiply the **entire charge moment** of that update by $L/(L+S)$, where $L$ is the polarization diagonal and $S$ is the charge response to a unit potential. The field solve determines this factor. On the same fast-mode restart, the square alone leaves growth at 2.586. Charge weighting alone selects the slow branch at 0.07655. Together they give 0.07560. [Equations and restart controls](e1-weak-polarization.md#restart-from-the-original-3559-fast-mode)

The candidate also takes the weighted skew-adjoint part of streaming, trapping and the parallel electric force. This makes their net discrete orbit work zero on the phase-connected grid. For the open-chain experiments we apply this subtraction only between centered interior cells, retaining the native couplings to the ends. Adding it changes the open 3559 restart growth from 0.07560 to 0.07559. Halving the timestep changes the latter rate by less than $10^{-12}$. The circular zonal benchmark additionally protects the stationary orbit moment that carries the potential. [Operator, derivation and replay](skew-orbit.md) · [Open-chain measurements](results/open-orbit-restarts.csv)

## Matched 3559 slow mode

Both codes predict a slowly growing mode on a field line spanning poloidal angle $\Delta\theta=6\pi$, with phase-connected ends, matched radial upwinding, and matched perpendicular wavenumber and magnetic drift profiles. Rates below use GKW time units. [Gyaradax candidate](results/3559-skew-orbit.csv) · [Stock CGYRO and operator controls](results/3559-equation-slow.csv)

| Parallel cells over $6\pi$ | Gyaradax growth | CGYRO growth | Gyaradax frequency | CGYRO frequency |
|---:|---:|---:|---:|---:|
| 96 | 0.14231 | 0.14609 | −0.38322 | −0.39446 |
| 144 | 0.14430 | 0.14621 | −0.38051 | −0.39321 |

At 144 cells, growth is 1.3% lower and frequency magnitude is 3.2% lower in Gyaradax. The residual frequency difference is unresolved. The earlier open-end comparison on the same grid gave growth 0.07544. Matching the domain operator and geometry accounts for most of that gap. On the matched smooth-packet test at 96 cells per $2\pi$, the potential and parallel magnetic-potential histories agree within 1.1% and 1.3%, respectively, over one CGYRO time unit. [Boundary and packet controls](../../docs/issue-201.md)

At $\Delta\theta=14\pi$ with 224 cells and phase-connected ends, candidate growth is 0.10205 on the tracked branch. At $18\pi$ and $30\pi$, fits to a separate branch near frequency −0.10 still have substantial kinetic residuals. The physical long-domain rate remains open. [Length scan, fits and residuals](/system/user/publicwork/volkmann/issue201-skew-validation.9l1I26Jr)

## Independent checks

| Case | Finding |
|---|---|
| Weak Alfvén wave and electrostatic slab | At 64 cells per wavelength the corrected fourth-harmonic Alfvén damping is 1.02 times the analytic value, versus 19.43 for native damping. At 64 parallel cells the slab ITG threshold is 2.00209, versus 2.00125 analytically. [Alfvén waves](analytical-crosscode.md) · [Slab benchmarks](three-analytical-checks.md) |
| Waltz electromagnetic scan | At 32 cells per $2\pi$, growth and frequency with the interior skew correction stay within 0.8% of native Gyaradax at all three tested beta values (0.001, 0.005, 0.010). [Paired runs](results/open-orbit-restarts.csv) |
| Strong-drive kinetic ballooning mode | At $k_y\rho_s=0.05$ both corrected restarts recover the smooth growing branch. At 0.1 the skew candidate changes smooth growth by less than 0.01% from native, yet the absolute growth in $c_s/R$ units is 9.25 in Gyaradax and 4.33 in stock CGYRO under the 1.5% total-beta assumption. Matching ion gyroaveraging alone closes 23% of that gap. [Paired runs in driver units](results/open-orbit-restarts.csv) · [Cross-code controls and normalization](strong-drive-kbm.md) |
| Circular zonal residual | With the stationary-moment constraint and 320 parallel velocities, the mean potential over times 80–200 is 0.070455, versus 0.070419 from independent orbit integration. The skew change alone has negligible effect on the late mean. [Constraint and resolution controls](skew-orbit.md#measurements) |

These results establish a linear benchmark correction. The shaped-surface zonal constraint and saturated nonlinear transport with this candidate remain unvalidated. Earlier nonlinear variants prolonged the electromagnetic Cyclone run while its heat flux was still rising. [Earlier nonlinear controls](handover-2026-11-27.md#7-nonlinear-results) · [Shaped and compressive field checks](em-shaped-and-compressive.md)
