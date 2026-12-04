# Issue 201: intermediate results

This document records the measurements of the issue 201 investigation as of 2026-12-04. The theory behind each operator is in [derivations.md](derivations.md). All corrections below live in investigation drivers and prototype operators (`prototype/`). The production solver still uses its native operators. No result here validates the current candidate in nonlinear transport.

## 1. Summary

Variant labels are defined in section 2. "Matched" means same terms, domain, boundary, resolution and initial state unless the column says otherwise.

| Result | Variant | Reference | Matched? | Value vs reference | Status |
|---|---|---|---|---|---|
| Fast mode on 3559 | N | GKW develop 785a215 | yes (same deck and grid) | 2.607035-56.613099i vs 2.60712-56.6134i | current |
| Damping work on the unstable checkpoint | N | own total rate | n/a | damping supplies +2.294 of +2.607 | current |
| 6% charge removal at cells 56-59 | N with local NC | native | same state | fast +2.607 to -2.309, second +1.922 to -1.521 | current |
| Fast-checkpoint restart, four-way | DC (native end rows) | native | same state | fast mode suppressed; slow 0.075600-0.489910i | current |
| Centered-row damping work bound | DC | sign condition | n/a | zero-end max -8.4e-7; free-end max +37.45 (native end rows +36.09) | current, open at ends |
| E1 Alfvén m=4, 64 points per wavelength | DC (periodic) | theory | yes | 1.020 x theory; native 19.43 x | current |
| E1 weakest wave, straight slab | DC (periodic) | theory; CGYRO | theory yes; CGYRO different numerics | -0.000304862 vs -0.000298965 (theory) and -0.0003027 (CGYRO, same window) | current |
| Slab ITG threshold, 64 cells | DC (periodic) | theory 2.00125 | yes | 2.00209 | current |
| Waltz beta scan, 32 points per turn | DC (native end rows) | native Gyaradax | same grid and launch | growth within 0.87%, profiles within 3.2% | current |
| Strong-drive KBM, kyρs=0.1 | DC with $K$ missing $B_\parallel$ (not the identity operator) | stock CGYRO | no (ion FLR convention differs) | 9.25 vs 4.33 c_s/R | open |
| 3559 slow mode, 144 cells over 6π | DC + OC-cyclic | stock CGYRO | partly (closure, radial upwind, kperp, drift matched; velocity grid and parallel dissipation differ) | 0.14430-0.38051i vs 0.14621-0.39321i | current |
| Cyclone three-turn slow branch | OC-open, no damping | GX two-mode fit | no (different velocity representation and dissipation) | growth +2.09%, frequency +0.25% (native: +0.37%, -1.06%) | current |
| Circular zonal residual, 320 velocities | DC + OC-cyclic + ZC | stationary orbit integral 0.07041913 | yes (same surface and launch) | 0.070455 vs 0.070419; native 0.058034 | current |
| Shaped Z3 residual, κ = 1 to 3 | DC + OC-cyclic + ZC | Miller orbit integral | yes | within 0.64% (Z3 deck); unprotected κ=2 control 13.6% low | current |
| Nonlinear transport | none of the current candidate | | | no runs | open |

## 2. Decks and conventions

**Units.** GKW units ($v_{th,ref}/R$, $v_{th}=\sqrt{2T/m}$) and GKW frequency sign ($\omega<0$ electron direction) unless a table says otherwise. CGYRO rates on 3559 are converted with the factor $1.9732662/\sqrt2$ and a sign reversal. The strong-drive KBM uses $c_s/R$ (driver units times $\sqrt2$). E1 rates use E1 units ($v_{thi}/R$). Work rates are $\mathrm{Re}\langle h,\dot g\rangle/(2W)$, a contribution to amplitude growth.

**Fast mode.** The grid-scale numerical mode of issue 201: the largest growth among modes whose $\phi$ centroid along $s$ lies above 0.3 of the Nyquist wavenumber. **Production grid** is the grid a production run would use; any other grid is a test grid.

**Operator variants.**

| Label | Definition |
|---|---|
| N | Native parallel damping (fourth difference, `disp_par`, `idisp` 2) and native streaming, end rows one-sided |
| DC | Damping correction: charge-weighted curvature square $K^{-1}D_0f$ on centered rows. On a uniform periodic grid it equals scaling the entire charge output of the native fourth difference by $t=L/(L+S)$. On open 3559 chains the four end rows stay native unless stated |
| DC-whole | Single curvature square on the whole open chain with internal triples only (zero artificial face work) |
| OC-cyclic | Orbit correction on phase-connected lines: skew-adjoint streaming, trapping and parallel field force in the free-energy metric |
| OC-open | Orbit correction on open lines: same volume operator, summation-by-parts derivative and penalty on incoming characteristic amplitudes |
| ZC | Zonal stationary orbit-moment constraint (two-sided projection of transport, curvature projection of damping) |
| NC | Superseded: full removal of the neutral-to-charge block, $D-PD(I-P)$, on centered rows |
| IR, CR | Superseded: inverse weight $t$ on the neutral-to-charge block only (IR); native fourth difference with entire charge output scaled by $t$ (CR) |

**Decks.**

| Deck | Definition |
|---|---|
| 3559 | Restricted GKW deck: circular, $q=3.1962$, $\hat s=2.357$, $\epsilon=0.2534$, `kxrh` -0.304404 (finite $\theta_0$), $k_\theta\rho=0.07$, 3 poloidal turns, 32 points per turn (96 cells), $32\times8$ velocities, $\beta=0.0035$, $A_\parallel$ only, collisionless, kinetic electrons ($m_e=2.7232\times10^{-4}$), `disp_par` 2, `idisp` 2, `disp_x`=`disp_y`=0. Linear, one binormal mode |
| base4_01 | Restricted ITER hybrid deck, Miller, $q=3/2$, $\beta_{ref}=0.0122$, $k_\theta\rho=0.075$. Reduced form `base4red` ($32\times8$, collisions off) |
| i201 | Miller-circle analogue of 3559 for CGYRO, run at $(48, 64\times12)$ on 31 turns |
| Waltz | Waltz standard case ($q=2$, $\hat s=1$, $\epsilon=1/6$, $R/L_T=9$, $R/L_n=3$, kinetic electrons). The beta scan uses the `beta_bench` inputs at $k_\theta\rho=0.5$ on a seven-turn open chain |
| Cyclone three-turn | `cbc_ke` deck at its highest harmonic $k_\theta\rho=0.846076$, ion and electron gradients, three fields, zero artificial damping |
| Circular zonal | Unshifted Miller circle, $q=1.3$, $\epsilon=0.05$, $k_r\rho_{thi}=0.025$, adiabatic electrons, $J_0$ density launch, $(N_\theta,N_{v_\parallel},N_\mu)=(48,160,24)$, unit damping |
| Z3 | PR 43 shaped family: $q=1.4$, $\epsilon=0.1$, $k_r\rho_{thi}=0.01$, $\hat s=0.1592$, $\kappa=1$ to 3, zero triangularity, adiabatic electrons, $128\times128\times16$, cutoff 3, damping 0.01, Maxwellian launch |
| E1 / slab | Inertial Alfvén wave, $\beta_i=2.7244\times10^{-5}$ and $2.7244\times10^{-4}$, $k_\perp d_e=0.03$ to 3 (15 points), 64 parallel cells, $256\times32$ velocities; circular geometry ($\epsilon=10^{-3}$) or straight uniform slab |

## 3. Reproduction and diagnosis

### 3.1 The fast mode

| Code, route | Eigenvalue |
|---|---|
| GKW develop 785a215, 3559 | 2.60712-56.6134i |
| Gyaradax N, GKW run directory | 2.607035-56.613099i |
| Gyaradax N, $\theta_0=0$ | no fast mode (0.0893-0.470i) |
| GKW base4_01 full / reduced | 2.75874-6.94744i / 2.79146-6.77309i (Gyaradax 2.791) |
| 3559 physical mode, GKW 64 per turn | 0.0784-0.500i (Gyaradax 0.0764) |

Parameter dependence of the native fast mode on 3559 (Gyaradax eigen-solves):

| Change | Fast mode growth | Physical growth |
|---|---|---|
| base | 2.6117 | 0.0756 |
| `disp_par` 0.5 / 1 / 4 / 8 | 10.71 / 8.11 / none / none | 0.0357 / 0.0593 / 0.0848 / 0.0905 |
| 24 / 48 / 64 points per turn | 5.73 / none / none | 0.0733 / 0.0774 / 0.0764 |
| $\beta$ 0 / 0.001 / 0.01 | none / none / 4.74 | |
| `idisp` 1 | 10.13 | |
| $k_\theta\rho\ge0.14$ ($\beta\le0.01$) | none | |

Resolution does not remove the mode in general: on Waltz $k_\theta\rho=0.05$, $\beta=0.005$, 21 turns, the leading growth is 0.95 to 1.0 at 16 to 48 points per turn and 0.54 at 64, against about 0.03 for the physical mode. Tracking the native branch at fixed velocity resolution gives +0.254 at 38 points per turn and -0.132 at 39. CGYRO with its per-species number projection removed grows at 9.3 on the 3559 analogue, but that mode has a different frequency and appears at $\theta_0=0$, so it is not shown to be the same mode.

### 3.2 Work budget on the checkpoint

The electron fourth-difference decay rate is 57.49 times the ion rate on this deck. On the step-8000 native checkpoint (32 points per turn), splitting the work of $D$ ([results/3559-checkpoint-work.csv](results/3559-checkpoint-work.csv)):

| Parallel operator | Kinetic work | Electric work | Net damping work | Other terms | Total rate |
|---|---:|---:|---:|---:|---:|
| N | -0.34469 | +2.63886 | +2.29417 | +0.31285 | +2.60702 |
| Charge weighting alone (native stencil) | -0.35043 | +0.00574 | -0.34469 | +0.31285 | -0.03184 |
| DC | -0.35248 | +0.00582 | -0.34667 | +0.31285 | -0.03382 |

The corrected rows are instantaneous rates at the switch. An earlier budget on a test grid (5 turns, 24 per turn, $8\times2$ velocities, $\lambda=3.62-49.6i$) gave electron field work +6.87, ion field work -3.26, damping -0.32, gradient drive +0.33.

### 3.3 Local sensitivity

Adjoint sensitivities of the native eigenvalues to removal fraction $\alpha$ of the neutral-to-charge output on receiving rows ([results/3559-native-sensitivity.csv](results/3559-native-sensitivity.csv), [results/3559-sensitivity-controls.csv](results/3559-sensitivity-controls.csv), [results/3559-sensitivity-rows.csv](results/3559-sensitivity-rows.csv)):

| Native branch | $d\gamma/d\alpha$ | Growth, native | 6% removal on cells 56-59 | 6% removal on all other centered rows |
|---|---:|---:|---:|---:|
| Primary fast | -80.949 | +2.60704 | -2.30888 | +2.60597 |
| Secondary fast | -52.448 | +1.92177 | -1.52057 | +2.06407 |
| Slow | -0.010305 | +0.07561 | +0.07589 | +0.07497 |

Cells 56-59 (angle 1.42 to 2.03 rad) are the four smallest polarization coefficients and hold 99.5% and 92.9% of the summed absolute growth sensitivity of the two fast branches.

### 3.4 Domain length of the physical mode

The physical 3559 mode is not converged in domain length. Values on the three-turn deck are numerical references, not the growth rate of the case.

| Turns | GKW, 64 per turn | Gyaradax DC, native end rows, 32 per turn | Gyaradax DC-whole, 32 per turn |
|---:|---:|---:|---:|
| 3 | 0.0784-0.500i | 0.075603-0.489909i | -0.032292-0.360402i |
| 5 | | 0.064717-0.413496i | -0.028760-0.362661i |
| 7 | | 0.062656-0.386612i | -0.025720-0.359008i |
| 9 | 0.0581-0.36i | 0.063204-0.367995i | -0.023823-0.365031i |
| 11 | | 0.061261-0.353708i | -0.017825-0.363269i |
| 15 | 0.0441-0.322i | | |

Gyaradax columns: [results/3559-single-square-ends.csv](results/3559-single-square-ends.csv), [results/3559-single-square-length.png](results/3559-single-square-length.png). The fast mode is identical on 3 and 9 turns in GKW. The two Gyaradax end treatments keep opposite growth signs at every tested length.

## 4. Damping correction

### 4.1 Centered-row work test on 3559

DC on the 92 centered rows, native end rows, 32 points per turn. Maxima are over independent real envelopes on the species charge-response shapes, divided by $2W$ ([results/3559-centered-square-work.csv](results/3559-centered-square-work.csv), [results/3559-charge-row-work.csv](results/3559-charge-row-work.csv), [results/3559-single-square-work.csv](results/3559-single-square-work.csv)):

| Witness | CR (superseded) | DC | DC-whole |
|---|---:|---:|---:|
| Saved CR witness, zero end amplitudes | +0.000209976 | -0.001793804 | -0.001793804 |
| Saved CR witness, free ends | +37.403997 | +37.450713 | -6.907881 |
| Maximum, zero end amplitudes | +0.000209976 | -8.41e-7 | |
| Maximum, free ends | +37.403997 | +37.451260 | -6.894496 (DC maximizer) |
| Native end rows' share of the free-end maximum | +36.101039 | +36.089673 | |
| Fast checkpoint | | -0.346665 | -0.346665 |

The nonpositive bound of DC holds for zero end amplitudes. With free ends the native end rows supply positive work. DC-whole removes it but changes the slow branch (section 4.3).

### 4.2 Fast-checkpoint restart, four-way

Step-8000 native checkpoint, same state, field solve, drive, native end rows and RK4 step 0.002. Only the centered-row damping changes ([results/3559-centered-square-restarts.csv](results/3559-centered-square-restarts.csv)):

| Scalar stencil | Charge weighting | $\|\phi\|$ at t=16 / initial | Late time | Growth | Frequency |
|---|---|---:|---:|---:|---:|
| Native | off | 1.304e18 | 16 | +2.607035 | -56.61310 |
| Weighted square | off | 9.282e17 | 16 | +2.585886 | -56.65544 |
| Native | on (CR) | 8.440e-5 | 128 | +0.076550 | -0.491031 |
| Weighted square | on (DC) | 8.173e-5 | 128 | +0.075600 | -0.489910 |

The DC eigenvalue from continuation is +0.075603-0.489909i. Halving the step changes the final rates by less than $10^{-12}$.

### 4.3 Branch continuation on 3559

Full kinetic eigenpairs, residuals below $10^{-10}$, adjacent overlaps above 0.98 ([results/3559-centered-square-branches.csv](results/3559-centered-square-branches.csv), [results/3559-charge-row-branches.csv](results/3559-charge-row-branches.csv), [results/3559-single-square-ends.csv](results/3559-single-square-ends.csv)):

| Branch | Points per turn | N | IR | CR | DC | DC-whole |
|---|---:|---:|---:|---:|---:|---:|
| Primary fast | 32 | +2.60704 | -19.41167 | -20.01131 | -19.48206 | |
| Secondary fast | 32 | +1.92177 | -12.97469 | -12.01107 | -12.10426 | |
| Slow | 32 | +0.07561 | +0.07711 | +0.07655 | +0.07560 | -0.03229 |
| Slow | 48 | +0.07738 | +0.07527 | +0.07516 | +0.07508 | -0.03410 |

The DC-whole change is entirely in the four end rows. An exact finite-defect split ([results/3559-slow-mode-defect.csv](results/3559-slow-mode-defect.csv)) attributes -0.10013+0.11904i (32 points) of the slow displacement to the native end rows' response to a locally constant trace.

### 4.4 E1 Alfvén harmonics and weak polarization

Higher harmonics of the inertial wave, uniform slab, $\beta_i=2.7244\times10^{-5}$, $k_\perp d_e=0.03$, first fit window ([results/inertial-harmonics.csv](results/inertial-harmonics.csv)). DC here is the periodic square with charge weight. CGYRO is stock, straight-field limit, with its own projected upwind dissipation:

| Harmonic | Points per wavelength | Theory damping | N | DC | Stock CGYRO |
|---:|---:|---:|---:|---:|---:|
| 2 | 32 | 0.00059793 | 0.088356 | 0.00069691 | 0.00059722 |
| 4 | 16 | 0.00119586 | 1.378479 | 0.00275820 | 0.00120261 |
| 4 | 32 | 0.00119586 | 0.176711 | 0.00139383 | 0.00119445 |
| 4 | 64 | 0.00119586 | 0.023240 | 0.00121937 | n/a |

At m=4 DC goes from 2.306 to 1.166 to 1.020 times theory. Native at 64 points is 19.43 times theory.

Weakest wave ($k_\perp d_e=0.03$, lower beta), refined step, $A_\parallel$ envelope ([results/e1-uniform-controls.csv](results/e1-uniform-controls.csv), [results/e1-uniform-native-controls.csv](results/e1-uniform-native-controls.csv), [results/e1-slab-poles.csv](results/e1-slab-poles.csv)):

| Geometry | Damping | Measured $\gamma$ | Discrete slab pole | Limit as $k_\perp\to0$ |
|---|---|---:|---:|---:|
| Slab | N | -0.005810009 | -0.005810384 | -0.00550625 |
| Slab | IR | -0.003103546 | -0.003103923 | -0.00279918 |
| Slab | CR = DC | -0.000304862 | -0.000305240 | 0 |
| Slab | zero | -0.000298595 | -0.000298965 (continuum) | |
| Circular E1 | CR | -0.000965772 | n/a | |

Native damps this wave 19.43 times faster than collisionless theory. DC replays CR to $2.5\times10^{-13}$ of peak in the slab ([results/e1-centered-square-slab.csv](results/e1-centered-square-slab.csv)) and to $2\times10^{-8}$ in circular E1 ([results/e1-centered-square-circular.csv](results/e1-centered-square-circular.csv)). The circular excess over the slab (0.000661) comes from radial magnetic drift, not damping. Stock CGYRO (64 energy, 128 pitch, 64 angle) gives -0.0002989645 in the early window and -0.0003027230 in the late window, 0.71% from CR in the same window ([results/e1-cgyro-slab-controls.csv](results/e1-cgyro-slab-controls.csv)).

Scans over all 30 E1 points (19 scored damping rates, 11 weak) ([results/e1-charge-row-scan.csv](results/e1-charge-row-scan.csv), [results/e1-uniform-scan.csv](results/e1-uniform-scan.csv), [results/e1-uniform-native-scan.csv](results/e1-uniform-native-scan.csv), [results/e1-cgyro-slab-scan.csv](results/e1-cgyro-slab-scan.csv)):

| Geometry, operator | Max frequency error | Worst scored damping error | Median weak damping error |
|---|---:|---:|---:|
| Circular, N | | 6.16% | 67.5% |
| Circular, IR | | 3.73% | 40.5% |
| Circular, CR | 0.0611% | 1.19% | 11.4% |
| Slab, N | 0.0282% | 4.90% | 10 of 11 above 10% |
| Slab, CR | 0.0267% | 0.372% | 1.73% (max 3.29%) |
| Slab, stock CGYRO | 0.00315% | 0.00627% | max 0.1122% |

The PR 43 rerun with production (native) operators reports weakest-wave damping -0.00148 against -0.00030 theory (unscored point).

### 4.5 Analytical slab checks

Slab ITG threshold, periodic electrostatic slab, Boltzmann electrons, $k_y\rho_i=0.05$, theory $A_c=2.00125234$ ([results/electrostatic-itg.csv](results/electrostatic-itg.csv)):

| Parallel cells | Damping off | N | DC | DC growth at $A=4$ (theory 0.3635109) |
|---:|---:|---:|---:|---:|
| 16 | 1.99970 | 2.07037 | 2.05301 | 0.350472 |
| 32 | 2.00116 | 2.01006 | 2.00789 | 0.361839 |
| 64 | 2.00125 | 2.00237 | 2.00209 | 0.363300 |

Neutral-pair streaming (equal-mass, opposite-charge species, no damping): maximum density error $5.73\times10^{-4}$, $3.63\times10^{-5}$, $2.28\times10^{-6}$ at 16, 32, 64 cells; peak potential $\le2.6\times10^{-13}$ ([results/neutral-streaming.csv](results/neutral-streaming.csv)). Finite-gyroradius ion acoustic transient at 64 cells: DC reduces the maximum potential error by 33-38% against N; damping off and stock CGYRO are smaller ([results/acoustic-transient.csv](results/acoustic-transient.csv)).

### 4.6 Waltz beta scan

`beta_bench` decks at $k_\theta\rho=0.5$, seven-turn open chain, `disp_par` 0.5, same cosine launch, DC with native end rows. Changes are relative to native Gyaradax on the same grid, not to a physical reference ([results/waltz-centered-beta.csv](results/waltz-centered-beta.csv)):

| $\beta$ | Points per turn | Growth change | Frequency change | $\phi$ profile difference | $A_\parallel$ profile difference |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 16 (test grid) | -0.87% | +3.15% | 9.50% | 21.29% |
| 0.005 | 16 (test grid) | -7.03% | +2.98% | 13.91% | 21.06% |
| 0.010 | 16 (test grid) | +0.79% | +1.47% | 2.95% | 10.30% |
| 0.001 | 32 | +0.02% | +0.55% | 1.98% | 3.01% |
| 0.005 | 32 | -0.87% | +0.60% | 3.04% | 3.16% |
| 0.010 | 32 | +0.14% | +0.18% | 0.48% | 1.54% |

At $\beta=0.005$, 16 points: square alone +0.16%, charge weighting alone -5.60%.

### 4.7 Strong-drive KBM and ion polarization

Reconstruction of Aleynikova and Zocco Fig. 2 (total beta 0.015 assumed), five-turn chain, native end rows, $c_s/R$ ([results/strong-drive-kbm.csv](results/strong-drive-kbm.csv)). This deck has $B_\parallel$ on, but [scripts/strong_drive_kbm.py](scripts/strong_drive_kbm.py) builds $K^{-1}$ from the Poisson row before $B_\parallel$ elimination. Its "DC" is therefore not the operator of the dissipation identity ([derivations.md §4.5](derivations.md#45-what-is-general-what-the-prototypes-implement-and-the-boundary-gap)), and the KBM rows below and in section 5.5 do not test it:

| $k_y\rho_s$ | N growth, 64 | DC growth, 64 | DC $\omega_r/(\omega_{*pi}/2)$, 64 | Reduced-model growth |
|---:|---:|---:|---:|---:|
| 0.05 | 9.4036 | 9.4029 | 1.0413 | 10.1020 |
| 0.10 | 9.2506 | 9.2499 | 1.0363 | 9.9726 |
| 0.20 | 8.6476 | 8.6469 | 1.0185 | 9.4373 |

At $k_y\rho_s=0.05$ and 64 points a native short-wave mode (12.261-17.876i) dominates; restarts from it with charge weighting (with or without the square) select the smooth branch (9.4029+0.9689i); the square alone follows the fast mode (12.2539).

Against stock CGYRO at $k_y\rho_s=0.1$ the comparison is **unmatched**: CGYRO uses $b_i=k^2(1+h^2)/(B/B_0)^2$, the reconstruction uses $b_i=k^2(1+h^2)$ ([results/kbm-ion-polarization.csv](results/kbm-ion-polarization.csv)):

| Case | Growth | $\omega_r$ |
|---|---:|---:|
| Gyaradax DC, original ion gyroaverages | 9.24991 | 1.92854 |
| Gyaradax DC, local-field ion gyroaverages | 8.10888 | 1.90984 |
| Stock CGYRO, 64 points per turn | 4.33037 | 2.08742 |

The ion substitution closes 23.2% of the growth gap. The published GENE curve reads about 7 by graphical interpolation; the original inputs are unavailable.

### 4.8 Shaped and compressive EM benchmarks

These check the field solve and RK4 with damping disabled ([results/em-shaped-and-compressive.csv](results/em-shaped-and-compressive.csv)). All 74 measurements pass. Elongation splitting of the Alfvén continuum at $\kappa=1.2$ (refined): 0.91147 and 1.09356 against 0.90984 and 1.09016. The kinetic Alfvén wave ($\beta_i=0.02$, $k_\perp\rho=1$): 9.64874-0.362806i against 9.65267-0.363878i. Switching on the experimental centered stencil with the $A_\parallel$-only charge weight at $\kappa=1.2$ moves the two frequencies by $7\times10^{-6}$ and $3\times10^{-6}$, with trace differences of 0.45% ($\phi$) and 0.43% ($A_\parallel$).

## 5. Orbit correction

### 5.1 3559 cyclic skew orbit

Phase-connected three-turn chain with CGYRO's radial upwind, imported CGYRO $k_\perp^2$ and drift profiles, DC on every triple. Seeds are normalized slow modes; "skew" rates are after 80 further time units ([results/3559-skew-orbit.csv](results/3559-skew-orbit.csv)):

| Cells over 6π | Original orbit | OC-cyclic | $\phi$ overlap | Original orbit work / 2W |
|---:|---:|---:|---:|---:|
| 96 | 0.14229501-0.38330520i | 0.14231007-0.38322152i | 0.9999986 | -0.000527 |
| 144 | 0.14428220-0.38061362i | 0.14429719-0.38051180i | 0.9999981 | +0.000333 |

Work budget of the original-orbit mode ([results/3559-pre-skew-work.csv](results/3559-pre-skew-work.csv)):

| Cells | Gradient drive | Orbit | Radial upwind | Damping square | Total |
|---:|---:|---:|---:|---:|---:|
| 96 | +0.31364 | -0.00053 | -0.13251 | -0.03830 | +0.14230 |
| 144 | +0.29148 | +0.00033 | -0.12592 | -0.02162 | +0.14428 |

### 5.2 Matched 3559 slow mode against CGYRO

Each row adds one matching step. The rows marked NC used the superseded neutral-to-charge correction ([results/3559-equation-slow.csv](results/3559-equation-slow.csv), [results/3559-equation-overlaps.csv](results/3559-equation-overlaps.csv)):

| Operator | 96 cells | 144 cells |
|---|---:|---:|
| Gyaradax NC, open ends (unmatched closure) | 0.07748-0.49081i | 0.07544-0.49675i |
| Gyaradax NC, cyclic, no radial upwind | 0.22317-0.24273i | 0.22003-0.23707i |
| CGYRO, cyclic, radial upwind disabled | 0.19493-0.22384i | |
| Gyaradax NC, cyclic with radial upwind | 0.15615-0.39242i | 0.15576-0.38861i |
| Gyaradax NC, plus both geometry profiles | 0.14419-0.38521i | 0.14451-0.38167i |
| Gyaradax DC + OC-cyclic, plus both profiles | 0.14231-0.38322i | 0.14430-0.38051i |
| Stock CGYRO | 0.14609-0.39446i | 0.14621-0.39321i |

At 144 cells growth is 1.3% and frequency magnitude 3.2% below CGYRO; the frequency difference is unresolved. Field overlaps (NC, matched, 144 cells): 0.9965 ($\phi$), 0.99999 ($A_\parallel$). Not matched: velocity quadrature (Gyaradax $32\times8$ in $v_\parallel,\mu$; CGYRO pitch and energy) and parallel dissipation.

CGYRO velocity sensitivity at fixed cutoff ([results/3559-cgyro-velocity.csv](results/3559-cgyro-velocity.csv)): 32×8: 0.14609, 64×8: 0.14557, 32×16: 0.14774, 64×16: 0.14732 (96 cells). The largest growth shift is 0.00165.

Long cyclic domains (DC + OC-cyclic): at 14π with 224 cells the tracked growth is 0.10205. At 18π and 30π fits to a branch near frequency -0.10 have substantial kinetic residuals. Raw data only in `/system/user/publicwork/volkmann/issue201-skew-validation.9l1I26Jr`.

### 5.3 Smooth-packet transients (NC, open ends)

Prescribed Gaussian packet (centre 1.7 rad, width 0.85 rad), same kinetic launch in both codes, history error over 100 profiles up to one CGYRO time unit, no fitted amplitude ([results/3559-equation-packets.csv](results/3559-equation-packets.csv), [results/3559-packet-agreement.csv](results/3559-packet-agreement.csv), [results/3559-packet-geometry.csv](results/3559-packet-geometry.csv)). These used NC with nominal dissipation, so they test geometry coefficients, not the current candidate:

| Points per turn | Imported CGYRO profiles | $\phi$ history error | $A_\parallel$ history error |
|---:|---|---:|---:|
| 48 | none | 15.8% | 31.4% |
| 48 | $\omega_d$ and $k_\perp^2$ | 4.06% | 4.04% |
| 96 | none | 15.3% | 30.4% |
| 96 | $\omega_d$ and $k_\perp^2$ | 1.07% | 1.30% |

For the 8-cycle packet at 96 points against a 192-point CGYRO reference, history errors are 43.1%/36.0% at nominal dissipation and 11.6%/17.5% at zero. Quarter-strength dissipation lowers the open slow growth from 0.07748 to 0.03640 ([results/3559-dissipation-scan.csv](results/3559-dissipation-scan.csv)), so short-wave fidelity and slow growth trade off on this deck.

### 5.4 Cyclone three-turn open chain

Orbit work of the native fast eigenvectors under OC-open, zero artificial damping ([results/cyclone-open-orbit-work.csv](results/cyclone-open-orbit-work.csv)):

| Native checkpoint | Native orbit work | OC-open orbit work | Outgoing flux | Weak inflow loss |
|---|---:|---:|---:|---:|
| Dominant | +1.123914 | -96.889888 | 0.005916 | 96.883972 |
| Second | +0.800407 | -49.427600 | 0.022094 | 49.405506 |

Driven eigenvalues of the full generator, absolute kinetic defect at most $2.35\times10^{-9}$ ([results/cyclone-open-poles.csv](results/cyclone-open-poles.csv)):

| Branch | N | OC-open |
|---|---:|---:|
| Fast, dominant | +1.123914+1675.05897i | -0.763223+1679.89497i |
| Fast, second | +0.800408+1714.64833i | -5.495625+1722.70371i |
| Low-frequency | +0.297773+1.27201i | +0.302865+1.28885i |

The two slow modes have potential overlap 0.99958. The rest of the spectrum is unmeasured.

GX comparison (**not matched**: GX 32 points per turn, 48 Hermite and 16 Laguerre moments, hypercollisions; Gyaradax OC-open without artificial damping). GX rates times $C=1.964187074644368$ give GKW units. Two-exponential fit of the GX complex rate on $11\le t\le18$, held-out RMS 0.00680 on $18<t\le20.36$; start times 9 to 15 give $\gamma$ 0.29593 to 0.29742 and $\omega$ 1.28500 to 1.28593 ([results/cyclone-gx-ky07.csv](results/cyclone-gx-ky07.csv)):

| Quantity | GX fit | OC-open | Difference | N | Difference |
|---|---:|---:|---:|---:|---:|
| $\gamma$ | 0.296670 | 0.302865 | +2.09% | 0.297773 | +0.37% |
| $\omega$ | 1.285593 | 1.288853 | +0.25% | 1.27201 | -1.06% |

Manufactured open-face test of the two-field parallel subsystem, analytic circular geometry, 3559 $k_x$ ([results/3559-characteristic-refinement.csv](results/3559-characteristic-refinement.csv)): the coupled characteristic rows have end error 0.05413, 0.02440, 0.01205, 0.005918, 0.002925 at 32 to 512 points per turn and relative flux error falling from 0.02397 to $2.4\times10^{-6}$. Native end rows give end errors growing from 1.252 to 19.08.

### 5.5 Interior-only skew on open chains (superseded by OC-open)

Last sampled rates in driver units ([results/open-orbit-restarts.csv](results/open-orbit-restarts.csv)). OC-open on these three decks has only been exercised by one-step RK4 runs:

| Case | N | DC | DC + interior skew |
|---|---:|---:|---:|
| 3559 fast restart | 2.607035-56.6131i | 0.075600-0.489910i | 0.075588-0.488017i |
| Waltz $\beta=0.001$ | 0.476362+0.843696i | 0.476470+0.848297i | 0.476620+0.848313i |
| Waltz $\beta=0.005$ | 0.274632+0.875852i | 0.272241+0.881140i | 0.272507+0.881156i |
| Waltz $\beta=0.010$ | 0.834230+2.160525i | 0.835415+2.164503i | 0.835297+2.164559i |
| KBM fast restart, $k_y\rho_s=0.05$ | 8.66984-12.6406i | 6.64882+0.68514i | 6.64897+0.68510i |
| KBM smooth launch, $k_y\rho_s=0.1$ | 6.54119+1.36459i | 6.54067+1.36369i | 6.54081+1.36361i |

## 6. Zonal residual

### 6.1 Circular

Before the constraint, cross-code residuals (fine grids, mean over $t=80$ to 100). "Corrected" is the electrostatic zonal DC without ZC. GKW uses a Maxwellian launch, so it compares only within code ([results/zonal-transient.csv](results/zonal-transient.csv)):

| $q$ | $\epsilon$ | $k_r\rho_i$ | Orbit theory ($J_0$ launch) | N | DC | CGYRO | GKW |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.3 | 0.050 | 0.025 | 0.07024 | 0.06048 | 0.06042 | 0.07149 | 0.06526 |
| 1.3 | 0.050 | 0.250 | 0.09490 | 0.08472 | 0.08471 | 0.09254 | 0.08788 |
| 1.0 | 0.033 | 0.025 | 0.09513 | 0.08047 | 0.08041 | 0.09696 | n/a |
| 1.5 | 0.033 | 0.025 | 0.04489 | 0.04322 | 0.04321 | 0.04895 | n/a |

On the circular deck, turning damping off closes 90% of the DC deficit (0.06927 at 48×160); GKW loses a comparable 0.00980 from damping 0 to 1. The matched stationary reference on the actual Miller surface is **0.07041913**. The undamped $192\times640\times48$ run averages 0.070412 over 80 to 200.

With the constraint ([results/zonal-skew-orbit.csv](results/zonal-skew-orbit.csv), [results/zonal-native-corrected.csv](results/zonal-native-corrected.csv), [results/zonal-orbit-moment.csv](results/zonal-orbit-moment.csv)):

| Velocities | Operator | Window | Mean potential | Max moment drift |
|---:|---|---|---:|---:|
| 160 | N | 80-200 | 0.057418 | |
| 160 | DC + OC-cyclic, ZC off | 80-100 | 0.060419 | 14.8% |
| 160 | DC + original orbit + ZC | 80-100 | 0.069837 | 3.1e-15 |
| 160 | DC + OC-cyclic + ZC | 80-100 | 0.069837 | 2.3e-15 |
| 160 | DC + OC-cyclic + ZC | 80-200 | 0.069462 | 2.3e-15 |
| 320 | N | 80-200 | 0.058034 | |
| 320 | DC + original orbit + ZC | 80-200 | 0.07045454932 | 2.0e-15 |
| 320 | DC + OC-cyclic + ZC | 80-200 | 0.07045454882 | 1.1e-15 |

The skew change moves the 320-velocity mean by $-4.9\times10^{-10}$. Other launches on the earlier two-sided trial: ten times the radial wavenumber 0.09449 against 0.09557; $q=1.5$, $\epsilon=0.033$ broad mean 0.04516 against 0.04495.

Elongated circular-family surface ($\kappa=1.6$, before the constraint): shaped theory 0.11683; CGYRO 0.11882, GKW 0.12237, N 0.10224, DC 0.10215, damping off 0.11684.

### 6.2 Shaped Z3

DC + OC-cyclic + ZC, mean potential over 80 to 150 against the separate Miller orbit calculation ([results/shaped-zonal.csv](results/shaped-zonal.csv)). "Unit damping" runs use the investigation grid ($48\times160\times24$, cutoff 4, $J_0$ launch, damping 1):

| $\kappa$ | Z3 deck | Orbit reference | Error | Unit damping | Error |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.082954 | 0.082893 | +0.07% | 0.083122 | +0.28% |
| 1.5 | 0.127896 | 0.127085 | +0.64% | 0.128017 | +0.73% |
| 2.0 | 0.181621 | 0.180692 | +0.51% | 0.182678 | +1.10% |
| 2.5 | 0.239607 | 0.238380 | +0.51% | 0.241738 | +1.41% |
| 3.0 | 0.297355 | 0.295862 | +0.51% | 0.296747 | +0.30% |

Elongation-2 controls (unit damping, matched pair differs only in ZC):

| Run | Max moment drift | Mean potential | Error |
|---|---:|---:|---:|
| ZC off | 0.16888 | 0.156150 | -13.6% |
| ZC on | 1.17e-14 | 0.182678 | +1.10% |
| ZC on, 64 cells, 320 velocities | 6.10e-15 | 0.180983 | +0.16% |

Moment drift on all Z3 deck runs is at most $5.7\times10^{-15}$. The standard PR 43 Z1 to Z3 families (production native transport) passed all 16 scored residuals; they do not test ZC.

### 6.3 GAM

$q=2.5$, $k_r\rho_i=0.055$, $\epsilon=0.05$, first fit window $[8,40]$ ([results/zonal-transient.csv](results/zonal-transient.csv)). The constraint was not active:

| Case | Frequency | Growth |
|---|---:|---:|
| Sugama-Watanabe | 1.75637 | -0.009449 |
| N, fine | 1.76116 | -0.010973 |
| DC (electrostatic zonal), fine | 1.76117 | -0.010941 |
| CGYRO, fine | 1.76119 | -0.010917 |
| GKW | 1.76137 | -0.010917 |

The second window gives -0.011076 (DC) and -0.011281 (CGYRO).

## 7. Nonlinear results so far

None of these runs uses the current candidate (DC with OC). The current candidate has no nonlinear validation.

| Run | Variant | Result |
|---|---|---|
| Kinetic electrostatic validation decks, production grid | F2 (superseded) vs native | $Q_i$ changes +9.5% (itg_collisionless), -20% (tem_high_flux), -72% (tem_low_flux); itg_mid_flux unsaturated at $t=350$. Native controls spread -4.5% to +18% against stored references |
| Cyclone EM, $\beta=0.005$, kinetic electrons, $(18,32\times12,192\times32)$ | native | blew up by $t\approx1.0$ at $k_\theta\rho=0.048$, $\theta_0\approx\pm2.5$ |
| Same | skin gate step300, smooth100 (superseded) | ran at constant dt 0.0026; still growing at $t\approx55$ to 59 ($Q_i\approx128$); stopped, not saturated |
| Cyclone EM, adiabatic electrons, mean over 420 to 600 | native / step300 / smooth100 | $Q_i$ 21.19 / 21.19 (bitwise) / 20.89 (-1.4%, inside window scatter) |

## 8. Superseded candidates and unmatched comparisons

| Candidate or comparison | Result | Why superseded or not used |
|---|---|---|
| Finer parallel grid, stronger `disp_par` | removes 3559 fast mode at 48-64 per turn or `disp_par` 4 (physical +12%) | Waltz 0.05 keeps 0.54 at 64 per turn |
| June fix (input projection, $k_y$ gate 0.15) | 3559 physical mode 0.246 (3.3x) | wrong physical mode, hidden $k_y$ cut |
| CGYRO 2016 form (input $J_0$ density) / eb8884c1 form (output, per species) | physical 0.246 / frees an odd-even TEM mode (0.240 vs 0.469) | rejected |
| F1, F2 (total-charge projection everywhere) | linear EM fine; nonlinear kinetic fluxes -72% to +21% | rejected by the maintainer 2026-11-26 |
| Skin gate (step $\alpha_c$ 100 to 300, smooth 30 to 100) | removes fast mode; physical shifts up to 1.5-2.4% ([results/acc_table.txt](results/acc_table.txt), [results/e1-alfven.csv](results/e1-alfven.csv)) | threshold-based; superseded by DC |
| Characteristic parallel damping | slow growth -0.05204, $\phi$ overlap 0.180 | reverses the slow mode |
| Sixth difference at 0.25 | 0.114% slow shift | empirical, admits positive work |
| NC on centered rows | 3559 slow 0.07748; used in matched-profile and packet tables | not a free-energy dissipation; replaced by DC |
| IR | positive work +37.2012 (free ends), +0.22966 (zero ends) ([results/3559-inverse-r-work-states.csv](results/3559-inverse-r-work-states.csv), [results/3559-inverse-r-branches.csv](results/3559-inverse-r-branches.csv)) | positive work on centered rows; E1 floor 0.00279918 |
| CR | zero-end positive work +0.000209976 | replaced by DC, same slab action |
| Whole-chain square with interior $1/r$ ($D_*$) | slow -0.03247 (32), -0.03445 (48) ([results/3559-square-branches.csv](results/3559-square-branches.csv), [results/3559-square-boundary-controls.csv](results/3559-square-boundary-controls.csv)) | end rows reverse slow mode |
| Zero-inflow particle-trace streaming ends | slow -0.03183 (32) ([results/3559-characteristic-branches.csv](results/3559-characteristic-branches.csv), [results/3559-characteristic-budget.csv](results/3559-characteristic-budget.csv)) | fails growing-slow-mode test |
| Coupled characteristic ends on 3559 open chain | slow +0.001902 (32), -0.000394 (48), -0.001505 (64) ([results/3559-coupled-branches.csv](results/3559-coupled-branches.csv)) | open-end eigenvalue, not comparable to cyclic CGYRO |
| Characteristic ends, 3 to 11 turns | slow -0.03183 to -0.01651 ([results/3559-exterior-return.csv](results/3559-exterior-return.csv)) | limiting rate and sign unresolved |
| Orbit-aligned curvature on $f$ / on $h$ (3559 restart) | slow 0.06329 (16.3% below DC) / 0.07657 ([results/3559-orbit-restarts.csv](results/3559-orbit-restarts.csv), [results/3559-orbit-work.csv](results/3559-orbit-work.csv)) | $h$ input damps inertial wave at 0.976 vs 0.0012 at 512 points per wavelength, KAW +51.5% at 32 ([results/orbit-alfven-harmonic.csv](results/orbit-alfven-harmonic.csv), [results/orbit-kinetic-alfven.csv](results/orbit-kinetic-alfven.csv)) |
| Local five-function orbit fit (zonal) | free energy above $10^{14}$ by $t=25$ ([results/zonal-fitted-orbit.csv](results/zonal-fitted-orbit.csv)) | unstable; skew-completed variant mixed |
| Orbit-face jump penalty (zonal) | stationary loss 2.6x native at matched alternating rate ([results/zonal-face-penalty.csv](results/zonal-face-penalty.csv)) | fails selectivity |
| Interior-only skew on open chains | section 5.5 | replaced by OC-open |
| Open-end NC slow mode vs cyclic CGYRO (0.07748 vs 0.14609) | listed in the earlier "matched runs" table ([results/3559-charge-branches.csv](results/3559-charge-branches.csv)) | unmatched closure and radial damping |
| Open 3559 slow-mode budget (NC): drive +0.60392, transport -0.50953, damping -0.01691 ([results/3559-slow-budget.csv](results/3559-slow-budget.csv)) | | open-end operator, superseded |
| KBM DC vs stock CGYRO; KBM vs GENE figure | 9.25 vs 4.33; 9.25 vs about 7 | ion FLR convention differs; GENE inputs unavailable |
| Unprojected CGYRO growth 9.3 on the 3559 analogue | | different frequency, present at $\theta_0=0$ |
| PR 43 C1 with the earlier combined correction | missed all four C1 decay times | changed orbit, damping and collisions together; not attributable |

## 9. Known gaps and open measurements

1. **Nonlinear transport.** No run of DC with OC. The only kinetic EM nonlinear evidence is native blow-up at $t\approx1.0$ and unsaturated skin-gate runs ($Q_i\approx128$, rising).
2. **OC-open on the real open decks.** 3559 open chain, Waltz and KBM have only interior-skew results (e.g. 3559 0.075588) and one-step smoke runs of OC-open.
3. **Nonlinear linked chains.** Cancellation across internal $k_x$ links and outgoing power at the radial cutoff are untested.
4. **Free-end damping work.** DC keeps native end rows, which supply +36.09 of the +37.45 free-end maximum. DC-whole removes it but turns the slow mode from +0.0756 to -0.0323.
5. **3559 slow frequency.** At 144 cells the frequency magnitude is 3.2% below CGYRO; CGYRO velocity refinement moves growth by at most 0.00165. Gyaradax velocity convergence of this mode is untested.
6. **Domain length.** Cyclic 14π gives 0.10205; 18π and 30π fits unresolved. Open chains with native ends drift from 0.0756 (3 turns) to 0.0613 (11); GKW gives 0.0784, 0.0581, 0.0441 at 3, 9, 15 turns.
7. **Cyclone vs GX.** OC-open growth is 2.09% above the GX fit, native 0.37%. The GX comparison is unmatched and the fast-mode damping rates have no cross-code check.
8. **KBM absolute growth.** 9.25 vs 4.33 in CGYRO; the ion FLR substitution closes 23.2%. Other coefficient differences are unidentified.
9. **Stationary subspace beyond Z3.** ZC is shown for circular and symmetric single-well electrostatic Z3 surfaces with adiabatic electrons. Electromagnetic, kinetic-electron and nonzonal stationary subspaces are open. The GAM has not been measured with ZC.
10. **Unit-damping Z3 accuracy.** Unit-damping errors reach +1.41% ($\kappa=2.5$); the κ=2 refinement brings 1.10% to 0.16%. No resolution study at other elongations.
11. **Collisions.** In C1 the constraint applies only to the collisionless baseline. The earlier combined correction missed all four C1 decay times in a confounded comparison.
12. **Dissipation coefficient.** At quarter strength the open 3559 slow growth falls from 0.07748 to 0.03640 while the short packet error falls from 43.1% to 19.5%. No production coefficient is calibrated.
13. **Cost.** Factored DC took 62.6 µs vs 44.4 µs native per FP64 RK4 step for one harmonic (H200). Nonlinear and CUDA cost are unmeasured.

## 10. Reproduction

Run from the repository root unless stated:

```bash
export PYTHONPATH=.:investigations/issue-201/prototype:investigations/issue-201/scripts JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1
s=investigations/issue-201/scripts
lab=/system/user/publicwork/volkmann
python -m pytest -q investigations/issue-201/tests
```

GPU runs need `CUDA_VISIBLE_DEVICES=N`. CPU runs on wasp need `XLA_FLAGS=--xla_cpu_max_isa=SSE4_2`. **R** marks commands that need the restricted 3559 exports under `$lab/issue201.I85RLq`; **A** marks commands that need an archived solver or a driver at commit `02b1ace` or `3d10586` (https://github.com/gerkone/gyaradax/blob/02b1ace/investigations/issue-201/scripts/NAME.py).

**Section 3 (R, A).** Reproduction eigenvalues and parameter scans: `gyx_eig_p4.py` at `3d10586` (handover section 10). Sensitivity and masked controls: `bash $lab/issue201-operator.DUBY9I/run.sh sensitivity 32 .001`, then `localized 32 .001`. Checkpoint budget (native and DC rows; the charge-weighting-alone row needs `centered_square_3559.py` at `3d10586`):

```bash
repo=$PWD; cd "$lab/issue201-refinement.GUo30C"
export PYTHONPATH="$PWD:$lab/issue201.I85RLq/issue201/src-3559:$repo/investigations/issue-201/prototype:$repo/investigations/issue-201/scripts"
out=$(mktemp -d "$lab/issue201-centered-restart.XXXXXXXX")
python -B "$repo/$s/centered_square_3559.py" 32 .002 "$out" checkpoint-work
```

Length scan of section 3.4: `$s/single_square_ends.py` with `$s/exterior_return.py` as its operator module (R), as in the source commands with `--turns 5 7 9 11`, `--native-ends-control` and `--points 48`.

**Section 4.** Restarts (R, A), from the same directory and `PYTHONPATH` as above, for `MODEL` in `native square-only centered-square` (the CR row needs the `3d10586` driver):

```bash
python -B "$repo/$s/centered_square_3559.py" 32 .002 "$out" restart MODEL
```

Work table and branch continuation (R, A): `bash $lab/issue201-centered-square.CZIk36Oz/run.sh 32 .001 "$out" work`, `... slow fast second`, `... 48 .001 "$out" slow`, and `... end-work`. E1 slab poles: `python $s/e1_slab_pole.py`. E1 time-stepper controls need `e1_charge_control.py` at `3d10586` with the archive `$lab/issue201-analytic-inverse-r.wh1nrd8s` (A); scores with `python $s/e1_uniform_analysis.py ARCHIVE TRACES RESULTS [--native]`. Alfvén harmonics and cross-code zonal, GAM and acoustic runs (GPU):

```bash
bash $s/run_crosscode_initial_values.sh NEW_ARCHIVE GPU
PYTHONPATH="$lab/issue201-zonal.6h7vn5IK/validation/scripts/validation:$PYTHONPATH" \
  python -B $s/crosscode_initial_value_score.py $lab/issue201-zonal.6h7vn5IK investigations/issue-201/results
```

Slab ITG and streaming: `python -B $s/electrostatic_slab.py streaming|itg N OUT.npz [--twice-from SCAN.npz]` for N in 16 32 64, then `python -B $s/electrostatic_slab_score.py OUT OUT`. Waltz: `bash $lab/issue201-waltz-beta.YtaCSzgL/matched/replay.sh`, or `python $s/waltz_orbit.py DECK native|corrected|open-flux OUT`. KBM: `python -B $s/strong_drive_kbm.py corrected 64 .05 OUT.npz`, `native 64 .05 OUT.npz --resolve --end 12`, and `--ion-flr local-B` for the polarization run; reduced model `python $s/strong_drive_score.py DATA OUT`. The KBM polarization scorer and the EM shaped drivers (`kbm_polarization_score.py`, `em_geometry_benchmark.py`, `em_geometry_score.py`) are at `02b1ace` (A).

**Section 5.** Matched cyclic slow mode (R), for n in 32 48:

```bash
python $s/benchmark_3559.py $lab/issue201.I85RLq/issue201/out_3559/config.yaml \
    $lab/issue201-refinement.GUo30C/grid$n $lab/issue201-packet-scan.qK5taU/base$n \
    $lab/issue201-slow-conservation.xX6JNqbV/mode-$n.npz --skew-orbit --dt .002 --steps 40000
```

Drop `--skew-orbit` for the original orbit; `--closure open` selects open ends. The NC rows of section 5.2 need `scripts/issue201_charge_filter.py` at `3d10586` (A). CGYRO velocity scan: `python $s/cgyro_velocity_scan.py REFERENCE_RUN REFINED_RUNS...`. Packets: `bash reproduce.sh` in `$lab/issue201-packets.8Vd5Na` and `$lab/issue201-packet-scan.qK5taU`, and `repro.sh` in `$lab/issue201-end-return.8Bh1PG` (R, A). Cyclone budget, restart and GX fit (CPU):

```bash
deck=/system/user/publicwork/galletti/xcode/runs/cbc_ke/gyx_conv/dp0_s64/config.yaml
st=$lab/issue201-overnight-20261202/outputs
python $s/open_orbit_budget.py --check-undriven "$deck" "$st/review-0700-dominant-pole-0.npz" "$st/review-0700-second-pole-0.npz"
python $s/cyclone_open_restart.py "$deck" STATE.npz --times T...
python $s/fit_cyclone_gx.py
```

Driven Cyclone eigenpairs: kinetic states and scripts in `$lab/issue201-paired.8aMQfHGl`. Interior-skew replays: `./run.sh 3559|waltz|kbm GPU` in `$lab/issue201-open-skew.X9g1bKSl` (A).

**Section 6.** Circular zonal with the constraint (GPU):

```bash
out=$(mktemp -d)
python $s/zonal_reference.py corrected long "$out" --fine --orbit-control curvature --skew-orbit --nvpar 320 --end 200
python $s/zonal_reference.py corrected long "$out" --fine --orbit-control observe --skew-orbit --end 100
python $s/zonal_miller_orbit.py --energy 80 --pitch 640 --angle 128 --harmonics 12
```

Shaped Z3, for k in 1 1.5 2 2.5 3, then the κ=2 controls and the scorer:

```bash
out=$(mktemp -d $lab/issue201-shaped-z3.XXXXXXXX)
python $s/zonal_reference.py corrected z3-k$k "$out" --z3-deck --step .00625 --end 150 --skew-orbit --orbit-control curvature
python $s/zonal_reference.py corrected z3-k$k "$out" --fine --end 150 --skew-orbit --orbit-control curvature
python $s/zonal_reference.py corrected z3-k2 "$out" --fine --end 150 --skew-orbit --orbit-control observe
python $s/zonal_reference.py corrected z3-k2 "$out" --fine --end 150 --skew-orbit --orbit-control curvature --ntheta 64 --nvpar 320
JAX_PLATFORMS=cpu python $s/score_shaped_zonal.py "$out"
```

**Section 7 (A).** The two native nonlinear configs are in `configs/cbc_em_nonlinear/`, and the kinetic electrostatic validation decks in `configs/kinetic_linear/`. The skin-gate patch and the gated configs are at `3d10586` (`patch/disp_par_neutral.patch`, `scripts/launch.sh`). Run outputs are under `/restricteddata/ukaea/gyrokinetics/cgyro/gyaradax_cgyro_em/nl_skin/` and `gapcheck/gyx/nlk/`.
