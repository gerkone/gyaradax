# Issue 201 investigation

**Parallel artificial damping drives the fast numerical mode on deck 3559.** Gyaradax and GKW reproduce the same fast mode. The damping stencil acts at different rates on ions and electrons, breaking a cancellation in their charge. Where polarization is weak, the resulting potential does positive work. On the unstable checkpoint, the damping contributes −0.345 to growth through kinetic work and +2.639 through electric work, accounting for +2.294 of the observed +2.607 in GKW units. Removing just 6% of the charge generated from neutral perturbations at the four weakest-polarization cells makes both tracked fast branches decay. [Work budget](results/3559-checkpoint-work.csv) · [Local intervention](results/3559-sensitivity-controls.csv)

## Selected correction

In the investigation drivers, form the raw parallel damping of the physical distribution as a quadrature-weighted negative square of its discrete curvature. On centered rows, multiply the **entire charge moment** of that update by $L/(L+S)$, where $L$ is the polarization diagonal and $S$ is the charge response to a unit potential. The field solve determines this factor. On the same fast-mode restart, the square alone leaves growth at 2.586. Charge weighting alone selects the slow branch at 0.07655. Together they give 0.07560. [Equations and restart controls](e1-weak-polarization.md#restart-from-the-original-3559-fast-mode)

The orbit correction balances streaming, trapping and the parallel field force in the discrete free energy. On a phase-connected line their net work vanishes. On an open line with zero incoming characteristic data, the orbit removes the outgoing energy and weakly penalizes incoming components of the numerical trace. This replaces the earlier interior-only skew subtraction. On the driven three-turn Cyclone deck, the two tracked fast growth rates change from +1.12391 and +0.80041 to −0.76322 and −5.49563. A low-frequency growing branch survives at +0.30286, compared with +0.29777 native. An independent two-mode fit to GX gives growth 0.29667 and frequency 1.28559 for this branch. The corrected Gyaradax values agree to 2.1% and 0.25%, respectively. The circular zonal benchmark additionally protects its stationary field-carrying orbit moment. [GX comparison and fit limits](open-orbit-flux.md#independent-gx-check-of-the-slow-mode) · [Open-line derivation and Cyclone budgets](open-orbit-flux.md) · [Cyclic and zonal derivation](skew-orbit.md)

The repaired collision stencil passed the nine-family PR 43 rerun. A separate shaped Z3 control reproduced the stationary-moment loss and its suppression at elongation 2. [Measurements and cross-code figure](pr43-validation.md)

## Correction scope after the PR 43 audit

As of 2026-12-03, the audited production RHS uses the native operators. “Covered” below means that an investigation driver demonstrates the correction. The audit added the nonlinear linked-chain extension in item 1 and the collision requirements in items 4 and 5. The shaped-surface extension in item 3 was already open.

| Requirement | Status | Evidence and remaining work |
|---|---|---|
| 1. Balance parallel streaming and mirror trapping | Covered for periodic and linear zero-inflow chains. Extend to nonlinear linked chains. | Linear Cyclone with adiabatic or kinetic electrons requires the same interior and boundary balance. In the nonlinear box, verify cancellation across internal links between radial Fourier modes and account for outgoing power at the radial cutoff. [Open-chain balance](open-orbit-flux.md) · [Native orbit work](/system/user/publicwork/volkmann/pr43-work-audit.kdppaL/orbit_results.txt) |
| 2. Make artificial parallel damping dissipate total free energy with the correct weak-polarization limit | Covered. | The same correction removes positive damping work on the tested 3559 states, including the open-end probe, and eliminates the artificial damping floor for the resolved E1 shear-Alfvén wave as polarization tends to zero. [Damping checks](skew-orbit.md#deriving-a-single-dissipation-form-from-free-energy-and-orbit-invariants) |
| 3. Preserve the stationary orbit moment that carries the collisionless zonal residual | Covered for circular geometry. Extend to shaped Z3. | Both collisionless transport and artificial damping preserve the circular moment to roundoff. Derive the moment for Z3’s shaped Miller surface and verify both operators against it. In C1 this constraint applies to the collisionless baseline. Physical collisions can relax the flow. [Circular invariant test](skew-orbit.md#measurements) |
| 4. Make the bare velocity-space collision operator dissipative | Derived and tested for the equal-temperature audit cases. | With restoration disabled, S2 admits positive work for pitch scattering and for the test-particle operator. S1 shows a smaller test-particle defect under refinement. A Maxwellian-weighted discrete flux removes both defects. [Derivation and rate checks](collision-entropy.md) [Bare-operator controls](/system/user/publicwork/volkmann/pr43-work-audit.kdppaL/collision_results.txt) |
| 5. Preserve the native collision restoration | Verified in the local stencil audit. | The Xu term restores the original self-collision moments with Maxwellian-polynomial shapes. The assembled continuum model admits positive instantaneous work for some inputs. [Derivation and checks](collision-entropy.md#preserve-the-native-restoration) |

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
| Waltz electromagnetic scan | In the earlier interior-only run at 32 cells per $2\pi$, growth and frequency stay within 0.8% of native Gyaradax at all three tested beta values (0.001, 0.005, 0.010). [Paired runs](results/open-orbit-restarts.csv) |
| Strong-drive kinetic ballooning mode | In the earlier interior-only comparison at $k_y\rho_s=0.05$ both corrected restarts recover the smooth growing branch. At 0.1 the skew candidate changes smooth growth by less than 0.01% from native, yet the absolute growth in $c_s/R$ units is 9.25 in Gyaradax and 4.33 in stock CGYRO under the 1.5% total-beta assumption. Matching ion gyroaveraging alone closes 23% of that gap. [Paired runs in driver units](results/open-orbit-restarts.csv) · [Cross-code controls and normalization](strong-drive-kbm.md) |
| Circular zonal residual | With the stationary-moment constraint and 320 parallel velocities, the mean potential over times 80–200 is 0.070455, versus 0.070419 from independent orbit integration. The skew change alone has negligible effect on the late mean. [Constraint and resolution controls](skew-orbit.md#measurements) |

These results establish a linear benchmark correction. The shaped-surface zonal constraint and saturated nonlinear transport with this candidate remain unvalidated. Earlier nonlinear variants prolonged the electromagnetic Cyclone run while its heat flux was still rising. [Earlier nonlinear controls](handover-2026-11-27.md#7-nonlinear-results) · [Shaped and compressive field checks](em-shaped-and-compressive.md)
