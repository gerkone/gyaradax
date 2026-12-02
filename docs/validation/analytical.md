# Analytical benchmarks

Test cases with an analytic answer, run in gyaradax and in three reference codes: GKW (which gyaradax reimplements), CGYRO and GENE. Each code is compared with the theory on its own, against a tolerance fixed per case before the comparison. A code that cannot run a case is listed as not run. The notebooks in [`notebooks/validation/`](https://github.com/gerkone/gyaradax/tree/master/notebooks/validation) hold every number, the per-point tables and the convergence checks; the runs are in `scripts/validation/`. How to rerun them is in `notebooks/validation/README.md`.

The tables below give, per case and code, the number of judged points, the largest relative error with the point where it occurs, the tolerance and the verdict. "gyaradax - GKW" is the largest difference of the two codes' relative errors over the points both ran.

All quantities are in GKW units: lengths in $R_\mathrm{ref}$, velocities in $v_\mathrm{th} = \sqrt{2T_\mathrm{ref}/m_\mathrm{ref}}$, time in $R_\mathrm{ref}/v_\mathrm{th}$, wavenumbers in $1/\rho_\mathrm{ref}$; the papers' $\rho_i = \sqrt{T_i/m_i}/\Omega_i$ gives $k_r\rho_i = k_x\rho_\mathrm{ref}/\sqrt2$. CGYRO runs with $a = R_\mathrm{ref}$ and GENE with $L_\mathrm{ref} = R_\mathrm{ref}$; the conversions are stated in the notebooks.

| Code | Version | Notes |
|---|---|---|
| gyaradax | master | JAX backend, FP64 |
| GKW | d3c02d8a (0.4-b1-1250) | CPU |
| CGYRO | gacode 1df9cdc | CPU and GPU builds; Miller circle for the circular cases |
| GENE | 3.1 | CPU; slab geometry for the ion acoustic and Alfven waves |

## Zonal flows and the GAM

Electrostatic, collisionless, adiabatic electrons with the flux-surface-average correction, $T_e = T_i$, $k_y = 0$.

- **Residual against $\varepsilon$** (circular, $q = 1.3$, $k_x\rho_\mathrm{ref} = 0.025$). Xiao, Catto and Dorland, PoP 14, 055910 (2007), eq. (24): $\phi(\infty)/\phi(0) = 1/(1 + q^2\Theta/\varepsilon^2)$, $\Theta = 1.635\varepsilon^{3/2} + 0.5\varepsilon^2 + 0.36\varepsilon^{5/2}$. The judged value is Monreal et al., PPCF 58, 045018 (2016), eqs. (44)-(45), the same model at the run's $k_r$ and initial condition. Tolerance 5 % for $\varepsilon \le 0.2$; larger $\varepsilon$ is outside the large-aspect-ratio expansion and not judged.
- **Residual against $k_r\rho_i$** (circular, $q = 1.4$, $\varepsilon = 0.1$). Monreal et al. (2016) eqs. (44)-(45) for each code's start: $f(0) = nF_0$ (gyaradax, GKW), $J_0F_0$ (CGYRO), $(1-\Gamma_0)/\Gamma_0\,J_0F_0$ (GENE). Tolerance 5 % for $k_r\rho_i \le 0.5$.
- **Residual against elongation** (Miller, $q = 1.4$, $\varepsilon = 0.1$, $\delta = s_\kappa = \partial_rR_0 = 0$). Xiao and Catto, PoP 13, 082307 (2006), as XCD (2007) eqs. (22)-(23). Tolerance 5 %.
- **GAM frequency and damping against $q$** (circular, $\varepsilon = 0.1$, $k_x\rho_\mathrm{ref} = 0.055$). Sugama and Watanabe, JPP 72, 825 (2006), eq. (2.9), and the corrected damping of the erratum, JPP 74, 139 (2008), eq. (3). Tolerance 5 % on the frequency and 50 % on the damping, which the theory gives without trapped ions and finite-$\varepsilon$ terms.

The residual is fitted as a constant plus a damped oscillation on $40 \le t \le 75$; the GAM as one damped oscillation before the velocity-grid recurrence. CGYRO's GAM damping is judged with E_MAX 16: its default energy box (E_MAX 8, $v \le 2.83\,v_\mathrm{th}$) ends below the resonance $v_\parallel \approx 3\,v_\mathrm{th}$ at $q = 1.5$ and 3.5 and gives 4-8 times weaker damping there. GENE's Miller geometry at $\kappa = 1$ gives 0.0864 on its finest grid ($n_z = 64$), against 0.0835-0.0839 in the other codes; at $\kappa = 2$ GENE agrees with them to 0.3 %. GENE's small offset in the circular cases (+0.8 % at $\varepsilon = 0.1$ on its test grid) goes away with resolution along the field line: 0.0957 at $n_z = 48$ and 64, against 0.0954 in gyaradax and GKW.

```{figure} ../_static/figs/validation/zonal_residual_eps.png
:width: 90%

Zonal potential at $\varepsilon = 0.1$ in every code (a) and residual against $\varepsilon$ (b), with the theory curves.
```

| Case | Code | Points | Largest error | Tolerance | Verdict |
|---|---|---|---|---|---|
| Z1 | gyaradax | 4 | +3.5% (eps=0.20) | 5 % | pass |
| Z1 | GKW | 4 | +3.5% (eps=0.20) | 5 % | pass |
| Z1 | CGYRO | 4 | +3.6% (eps=0.20) | 5 % | pass |
| Z1 | GENE | 4 | +4.4% (eps=0.20) | 5 % | pass |
| Z2 | gyaradax | 7 | +1.8% (krho_i=0.0354) | 5 % | pass |
| Z2 | GKW | 7 | +1.7% (krho_i=0.0088) | 5 % | pass |
| Z2 | CGYRO | 7 | +2.2% (krho_i=0.0088) | 5 % | pass |
| Z2 | GENE | 7 | +3.2% (krho_i=0.0088) | 5 % | pass |
| Z3 | gyaradax | 5 | +3.2% (kappa=1.50) | 5 % | pass |
| Z3 | GKW | 5 | +3.2% (kappa=1.50) | 5 % | pass |
| Z3 | CGYRO | 5 | +3.5% (kappa=1.00) | 5 % | pass |
| Z3 | GENE | 5 | +5.2% (kappa=1.00) | 5 % | 1 of 5 fail |
| Z4 omega | gyaradax | 5 | +2.5% (q=1.50) | 5 % | pass |
| Z4 omega | GKW | 5 | +2.5% (q=1.50) | 5 % | pass |
| Z4 omega | CGYRO | 5 | +2.1% (q=1.50) | 5 % | pass |
| Z4 omega | GENE | 5 | +2.2% (q=1.50) | 5 % | pass |
| Z4 gamma | gyaradax | 5 | -38.6% (q=3.50) | 50 % | pass |
| Z4 gamma | GKW | 5 | -38.6% (q=3.50) | 50 % | pass |
| Z4 gamma | CGYRO | 5 | -36.5% (q=2.00) | 50 % | pass |
| Z4 gamma | GENE | 5 | -31.1% (q=2.00) | 50 % | pass |

gyaradax - GKW (largest difference of the relative errors, percentage points): Z1 0.00, Z2 0.20, Z3 0.00, Z4 omega 0.00, Z4 gamma 0.00.

## Collisions

- **Collisional decay of the residual** (as above with $k_x\rho_\mathrm{ref} = 0.01$, $\varepsilon = 0.1$ and 0.2, $\nu = 10^{-3}$ and $2\times10^{-3}$ in $v_\mathrm{th}/R$, where GKW's `coll_freq` $= R/(v_\mathrm{th}\tau_{ii})$ with $\tau_{ii} = m_i^{1/2}(2T_i)^{3/2}/(4\pi ne^4\ln\Lambda)$). Xiao, Catto and Molvig, PoP 14, 032302 (2007), as XCD (2007) eq. (26), pitch-angle scattering with momentum restoring; decay time $\tau_{ii}(\Theta + \varepsilon^2/q^2)/((1 + \varepsilon^2/q^2)\Gamma)$, $\Gamma = 0.585\varepsilon^{1/2} + 0.529\varepsilon$. Tolerance 15 % at $\varepsilon = 0.1$ and 25 % at 0.2, as the authors state the formula is less accurate there. Operators: gyaradax and GKW pitch-angle scattering with the Xu momentum term; CGYRO COLLISION_MODEL 4 without energy terms; GENE `pitch-only-intra` with Xu-Rosenbluth restoring, whose deflection frequency is $\propto (v_\mathrm{th}/v)^3$ without the Chandrasekhar factor. GKW also has the adiabatic electrons as a collision background. The same cases with each code's full operator are in the notebook (not judged, since the theory has pitch-angle scattering only).
- **Slowing down of a fast pulse** (GKW manual, collisions chapter): a pulse at $v_\parallel = 3\,v_\mathrm{th}$ under the test-particle operator, against $dU/dt = -\nu_sU$, $\nu_s = (1 + m_a/m_b)\psi(x)\nu_0$ (NRL formulary), and the first-moment identity $d\langle v_\parallel\rangle/dt = -\langle\nu_s(v)v_\parallel\rangle$ at all times. Tolerance 1 % on the initial rate and 2 % on the identity. GKW runs it from a restart file and includes the electron background in its theory value.
- **Conservation** (gyaradax): density, momentum and energy over 20 collision times, and relaxation of the test-particle operator to $nF_M$ (see the notebook).

```{figure} ../_static/figs/validation/coll_zonal_decay.png
:width: 90%

Smoothed zonal potential at $\varepsilon = 0.1$, $\nu = 2\times10^{-3}$ (a) and the decay time against $\varepsilon$ (b).
```

| Case | Code | Points | Largest error | Tolerance | Verdict |
|---|---|---|---|---|---|
| C1 | gyaradax | 4 | -14.2% (eps=0.2 nu=0.001) | 15 % / 25 % | pass |
| C1 | GKW | 4 | -16.0% (eps=0.2 nu=0.001) | 15 % / 25 % | pass |
| C1 | CGYRO | 4 | -11.7% (eps=0.2 nu=0.001) | 15 % / 25 % | pass |
| C1 | GENE | 4 | -37.4% (eps=0.2 nu=0.001) | 15 % / 25 % | 4 of 4 fail |
| S1 | gyaradax | 24 | -0.726% (base: dU/dt(0)) | 1 % / 2 % | pass |
| S1 | GKW | 12 | +0.724% (base: dU/dt(0)) | 1 % / 2 % | pass |
| S1 | CGYRO | 0 | | 1 % / 2 % | not run |
| S1 | GENE | 0 | | 1 % / 2 % | not run |

gyaradax - GKW (largest difference of the relative errors, percentage points): C1 4.10, S1 1.45. In C1 gyaradax runs ion-ion collisions only (the theory's model) while GKW also scatters off the adiabatic electrons; gyaradax with the same background reproduces GKW's decay times to the printed digits. With each code's full operator (not judged) the four codes give decay times within 4 % of each other at $\varepsilon = 0.1$ and within 5 % at 0.2, 3 % to 21 % shorter than eq. (26). GENE's pitch-angle-only operator gives the shorter decay times in the table above; with its full operator GENE agrees with the other codes.

## Ion acoustic wave

Kinetic ions, adiabatic electrons, electrostatic, a near-uniform plasma: $k_y = 0$, one $k_x = k_\perp$, an $m = 1$ density start. The theory is the uniform-plasma dispersion relation $1/\tau + \Gamma_0(b)[1 + \xi Z(\xi)] + 1 - \Gamma_0(b) = 0$, $\xi = \omega/(k_\parallel v_{Ti})$, $b = k_\perp^2\rho_\mathrm{ref}^2/2$, $\tau = T_e/T_i$. gyaradax, GKW and CGYRO run a circular flux tube with $\varepsilon = 10^{-3}$ and $q = 0.05$: at $k_y = 0$ the radial drift couples the wave to the zonal potential, and $k_\parallel R = 20$ keeps that below $10^{-2}$. GENE runs its slab. Scans in $k_x\rho_\mathrm{ref}$ (0.05-1.5, $\tau = 1$) and in $\tau$ (1-10, $k_x\rho_\mathrm{ref} = 0.05$). Tolerance 2 % on $\omega$ and 5 % on $\gamma$.

```{figure} ../_static/figs/validation/iaw_dispersion.png
:width: 90%

Frequency and damping of the ion acoustic wave against $k_\perp\rho_i$ (a) and $T_e/T_i$ (b).
```

| Case | Code | Points | Largest error | Tolerance | Verdict |
|---|---|---|---|---|---|
| K1 k_x, omega | gyaradax | 5 | +1.3% (kx=1.5) | 2 % | pass |
| K1 k_x, omega | GKW | 5 | +0.992% (kx=1.5) | 2 % | pass |
| K1 k_x, omega | CGYRO | 5 | -0.740% (kx=0.6) | 2 % | pass |
| K1 k_x, omega | GENE | 5 | -0.329% (kx=1.5) | 2 % | pass |
| K1 k_x, gamma | gyaradax | 5 | +2.1% (kx=1.5) | 5 % | pass |
| K1 k_x, gamma | GKW | 5 | +2.0% (kx=1.5) | 5 % | pass |
| K1 k_x, gamma | CGYRO | 5 | +2.9% (kx=1.5) | 5 % | pass |
| K1 k_x, gamma | GENE | 5 | -0.284% (kx=0.6) | 5 % | pass |
| K1 tau, omega | gyaradax | 5 | +0.286% (tau=1.0) | 2 % | pass |
| K1 tau, omega | GKW | 5 | +0.210% (tau=1.0) | 2 % | pass |
| K1 tau, omega | CGYRO | 5 | -0.555% (tau=1.0) | 2 % | pass |
| K1 tau, omega | GENE | 5 | +0.025% (tau=2.0) | 2 % | pass |
| K1 tau, gamma | gyaradax | 5 | -1.9% (tau=10.0) | 5 % | pass |
| K1 tau, gamma | GKW | 5 | -2.0% (tau=10.0) | 5 % | pass |
| K1 tau, gamma | CGYRO | 5 | +5.6% (tau=10.0) | 5 % | 1 of 5 fail |
| K1 tau, gamma | GENE | 5 | +0.529% (tau=10.0) | 5 % | pass |

gyaradax - GKW (largest difference of the relative errors, percentage points): k_x omega 0.31, k_x gamma 0.10, tau omega 0.08, tau gamma 0.37.

## Kinetic shear Alfven wave

Kinetic ions and electrons ($m_e/m_i = 2.7244\times10^{-4}$), $A_\parallel$ only, the same near-uniform setup at $q = 1$ (GENE slab), $\beta = m_e/m_i$ and $0.1\,m_e/m_i$, $k_\perp d_e = 0.03$-3. The theory is the uniform-plasma gyrokinetic relation $2\beta\omega^2PQ = k_\perp^2k_\parallel^2(P + Q)$, with $P = \sum_s(Z_s^2n_s/T_s)\Gamma_0(b_s)[1 + \xi_sZ(\xi_s)]$ and $Q = \sum_s(Z_s^2n_s/T_s)[1 - \Gamma_0(b_s)]$, derived in the notebook; it reduces to $\omega = k_\parallel v_A$ and to the inertial Alfven wave. Tolerance 0.2 % on $\omega$; 10 % on $\gamma$ where $|\gamma|/\omega \ge 10^{-3}$, below which the numerical parallel dissipation sets the damping. gyaradax and GKW are judged on $N_s = 64$, $N_{v_\parallel} = 256$, $N_\mu = 32$.

```{figure} ../_static/figs/validation/kaw_dispersion.png
:width: 90%

Frequency and damping of the shear Alfven wave against $k_\perp d_e$ at $\beta = m_e/m_i$ (a) and $0.1\,m_e/m_i$ (b), in units of $k_\parallel v_A$.
```

| Case | Code | Points | Largest error | Tolerance | Verdict |
|---|---|---|---|---|---|
| E1 omega | gyaradax | 30 | +0.064% (beta=2.72e-04 kde=3.000) | 0.2 % | pass |
| E1 omega | GKW | 10 | +0.052% (beta=2.72e-04 kde=3.000) | 0.2 % | pass |
| E1 omega | CGYRO | 10 | +6.0% (beta=2.72e-04 kde=1.000) | 0.2 % | 4 of 10 fail |
| E1 omega | GENE | 10 | -0.018% (beta=2.72e-05 kde=3.000) | 0.2 % | pass |
| E1 gamma | gyaradax | 19 | -6.2% (beta=2.72e-04 kde=0.069) | 10 % | pass |
| E1 gamma | GKW | 6 | -2.9% (beta=2.72e-04 kde=0.100) | 10 % | pass |
| E1 gamma | CGYRO | 6 | +101.4% (beta=2.72e-05 kde=3.000) | 10 % | 5 of 6 fail |
| E1 gamma | GENE | 6 | -0.300% (beta=2.72e-04 kde=3.000) | 10 % | pass |

gyaradax - GKW (largest difference of the relative errors, percentage points): E1 omega 0.02, E1 gamma 1.30. CGYRO's damping and, at large $k_\perp d_e$, frequency are not converged on the grids run (N_XI 64 and 128, N_ENERGY 12 and 16): the fitted damping moves by 10-50 % between them, and the traces show a velocity-grid recurrence; its row is a test-grid result.

## Known limitations of master

- Adiabatic electrons take the ion temperature and density (`gyaradax/operators/poisson.py`), and the GKW import drops the electron block, so $T_e \ne T_i$ runs at $T_e = T_i$. The ion acoustic $\tau$ scan uses ion charge $Z = \tau$ and $k_xZ$, an exact mapping for this Boltzmann term.
- Ion species with $|Z| \ne 1$ or several ions count the density twice (fix not merged). The error goes with the ion density, which is 1 here, so no case is affected; the $Z = \tau$ points agree with GKW, which sets $T_e$ directly, to 0.2 % in the frequency.
