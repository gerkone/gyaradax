# Issue 201 investigation

**Parallel artificial damping drives the fast numerical mode on deck 3559.** Ion and electron perturbations can cancel in charge before a damping step. The stencil damps the species at different rates and breaks that cancellation. Where polarization is weakest, the resulting charge produces a large potential and the electric field does positive work. GKW and native Gyaradax reproduce the same fast mode (growth +2.607, frequency −56.61 in GKW units). Stock CGYRO selects a slow mode. Removing just 6% of the charge generated from neutral perturbations at the four weakest-polarization cells makes both fast branches decay. [Discrete equations](../../docs/issue-201.md#how-the-parallel-stencil-drives-the-instability) · [Four-cell control](results/3559-sensitivity-controls.csv)

## Selected correction

On centered rows, scale the entire charge moment of the damping update by $L/(L+S)$, where $L$ is polarization and $S$ is the charge response from the field solve. A separate change writes the scalar fourth difference as a quadrature-weighted negative square. Restarting from the same 3559 fast-mode checkpoint isolates what each change does. [Derivation](e1-weak-polarization.md#first-nonzero-terms) · [Restart data and timestep check](e1-weak-polarization.md#restart-from-the-original-3559-fast-mode)

| Centered-row damping | Late growth | Late frequency | Mode selected |
|---|---:|---:|---|
| Native | +2.60704 | −56.6131 | Fast |
| Weighted square alone | +2.58589 | −56.6554 | Fast |
| Charge weighting alone | +0.07655 | −0.4910 | Slow |
| Both changes | +0.07560 | −0.4899 | Slow |

Charge weighting suppresses the observed fast mode. The square supplies a free-energy bound for perturbations that vanish on the four native end cells. With free end amplitudes, the maximum damping work divided by twice the free energy is still **+37.45** in the tested subspace. Whole-chain energy stability and saturated nonlinear transport with this correction remain open. [Work measurements and proof](e1-weak-polarization.md#centered-row-free-energy-test) · [Earlier nonlinear controls](handover-2026-11-27.md#7-nonlinear-results)

## Independent checks

| Test | Result |
|---|---|
| Strongly driven kinetic ballooning mode | At $k_y\rho_s=0.05$, charge weighting suppresses a grid-scale mode and recovers the smooth growing branch. At 64 points per turn the correction changes smooth-branch growth by less than 0.01% across three wavenumbers. [Branch tracking and restarts](strong-drive-kbm.md) |
| Absolute ballooning growth | At $k_y\rho_s=0.1$, assuming 1.5% total beta, $\gamma R/c_s$ is **4.33 in stock CGYRO, about 7 in the published GENE figure, and 9.25 in corrected Gyaradax**. CGYRO refinement shifts growth by 0.034%, and its potential envelope overlaps Gyaradax’s by 0.996. The midplane ion gyroaveraging coefficient differs (0.013924 versus 0.010000). Its contribution to the rate gap remains unmeasured. [Inputs, normalization and beta control](strong-drive-kbm.md#stock-cgyro-at-the-fig-2-parameters) |
| Shear-Alfvén damping | On the weakest periodic slab wave, native damping is 19.43 times the CGYRO value. Charge weighting brings the early fitted damping within 1.97%, and adding the square reproduces both corrected field traces within $2.6\times10^{-13}$ of peak. [Slab comparison](e1-weak-polarization.md#cgyro-in-the-straight-field-limit) |
| Electromagnetic waves | On the refined Waltz grids, all six growth and frequency shifts are below 1%. The shaped and compressive benchmarks pass 74 checks across 14 runs, including the elongation splitting of the Alfvén continuum and the magnetic pressure response. [Waltz scan](e1-weak-polarization.md#waltz-electromagnetic-beta-scan) · [Analytic checks](em-shaped-and-compressive.md) |

On the separate **3559 slow-mode comparison**, matching CGYRO’s cyclic boundary phase, radial upwind damping and geometry gives growth 0.14419 versus CGYRO’s 0.14609. A frequency difference and open-chain length dependence remain. For short-wave packets, electron velocity resolution also controls late-time field errors. [Matched operators, packet controls and replay](../../docs/issue-201.md) · [Original decks and lab archives](handover-2026-11-27.md#11-material-that-stays-on-the-lab-hosts)
