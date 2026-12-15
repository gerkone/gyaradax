# Theory-based validation suite

The unit of comparison is an **observable**. A case can have an exact initial rate, an approximate late-time value and no closed-form trajectory. For a cross-code test, each code should compare the same observable with a value computed from the specified inputs alone. A fit to a simulated trace can measure that observable.

A reference belongs here if it can be obtained independently of a gyrokinetic simulation. Section A gives exact solutions and identities for specified models. Section B groups physics benchmarks by how the reference is evaluated. Section C covers checks specific to a numerical implementation.

## Running the suite

Run these commands from the repository root with the project environment active. The CLI writes JSON to standard output. Each row identifies the case, section, reference method, observable, inputs, prediction, measurement and absolute error. Zero targets and weak damping remain visible. The reports have no universal pass threshold. The regression tests below enforce specific numerical identities.

```sh
python -m verification.orbit_scan suite /tmp/orbits
python -m verification.theory orbit P4 --ns 64 --substeps 32 --save /tmp/p4.npz
python -m verification.theory score P4 /tmp/p4.npz
python -m verification.theory slab --ns 36 --strength 0.1
python -m verification.theory wave K1 --ns 32 --nvpar 128 --nmu 16 --save /tmp/k1.npz
python -m verification.theory wave E1 --kperp 1 --strength 0.1 --save /tmp/e1.npz
python -m verification.theory score E1 /tmp/e1.npz
```

See [collisionless orbit verification](orbits.md) for all 12 orbit experiments, the fixed-step refinement driver and trace definitions.

See [transport, nonlinear interactions and time integration](coupling.md) for signed fluxes, N2–N4, rotation, pressure drift, the finite kinetic spectrum and adaptive RK4.

See [wave experiments](waves.md) for all 13 cases, the K4 threshold scan, complex polarization, the collision reference and nonlinear mode transfer. The live driver now uses an exactly uniform periodic slab with a prescribed parallel harmonic. The archived notebook scans below use near-uniform circular geometry and their original scalar fit windows.

Use `score CASE PATH` on NPZ files produced by the [existing drivers](analytical.md) or equivalent traces in the same units. The scorer uses the scan coordinates, metadata and time series, without reading archived scores.

| Case | Trace inputs |
|---|---|
| K1, E1 | Complex `y` with `t`, wave coordinates `te_ti` or `kx` for K1 and `kde` for E1. Supply `kpar` or `q` in metadata (GENE slab uses unit parallel wavenumber). E1 requires `beta` and uses the electron-to-deuterium mass ratio unless `me` is supplied. |
| Z1, Z2, Z3, Z4 | Normalized potential `y` with `t` and the scan axis `eps`, `kx`, `kappa` or `q` respectively. Use the documented scan constants and code-specific start. Z1 and Z4 report both theories for each trace. |
| C1 | Ion-only pitch scattering with momentum restoration. Supply `eps`, `nu`, `t`, `y` and the driver’s collision metadata. The e-folding measurement uses the XCD threshold. |
| P1–P4, D1–D3, M1–M4, T1 | Complex orbit snapshots with grid, experiment and time-stepping metadata. See [orbit traces](orbits.md#running-and-scoring). |
| S1 | `t` and mean velocity `u` from zero. Compare the first forward difference and every sample of the cold-beam trajectory, including the electron background when specified. |
| S2 | The three operator-specific moment and distance arrays. Compare maximum absolute moment drift over the trace. Require changing pitch momentum and decreasing distance to the null space for the other operators. |

For the scan format, `y` has one row per point. Time can be shared or per point. Use uniformly sampled waves and pad only at the end. S1 and S2 retain the native collision models. The constrained origin on this branch evolves a different linearized Landau operator. Test its invariants and drag separately.

```sh
python -m pytest -q tests/unit/test_orbit_validation.py
python -m pytest -q tests/unit/test_theory_validation.py tests/unit/test_wave_validation.py tests/regression/test_sbp_slab.py
python -m pytest -q tests/unit/test_sbp_parallel.py tests/unit/test_sbp_origin.py tests/unit/test_landau_operator.py tests/unit/test_collisions.py
python -m pytest -q tests/integration/test_sbp_solver.py
python -m pytest -q tests/unit/test_bessel.py tests/unit/test_em.py::TestAmpereCandyMoment
```

## A. Exact model results

| Case | Observable and expected value | Coverage and conditions |
|---|---|---|
| Electromagnetic slab wave | Signed speeds $c=\pm1.35914217,\ \pm9.29540435$ and the corresponding complex distribution, $\phi$ and $A_\parallel$ amplitudes | Streaming in both directions, gyroaveraging, quasineutrality, parallel Ampère response and conversion between $g$ and $f$. Periodic unit slab, masses $(1,0.04)$, $k_x=0.3$, $\beta=0.01$. |
| Nonlinear slab recurrence | Neutral sideband energy fractions $J_m^2(z(t))$ and complex amplitudes. The carrier vanishes at $T/2$. The full neutral state returns at $T=0.38718501\ldots$, with zero energy loss in the ideal problem. | Nonlinear electromagnetic advection, parallel phase, perpendicular Fourier coupling and reversible transfer. Equal masses, $k_x=1$ pump and the first zero of $J_0$. Only the neutral component recurs. |
| S2 collision invariants | Zero change in density for all three operators, energy for pitch scattering, momentum and energy for the conserving operator. The test-particle equilibrium is $nF_M$. | Homogeneous self collisions. Check a changing non-equilibrium distribution as well as the conserved moments. The equilibrium specifies a limit, with no prescribed finite-time relaxation rate. |
| Pitch scattering on Legendre modes | The local rate on mode $\ell$ is $-\ell(\ell+1)D_{\theta\theta}(v)/v^2$ times the input, for the test's diffusion convention. Degrees 0, 1 and 2 give factors 0, $-2$ and $-6$. | Velocity-space angular diffusion on a known input. The bare-polynomial test checks interior rates under refinement. The finite-time test evolves Maxwellian-weighted flow, stress and the isotropic mode $(E^2-5E+15/4)F_M$ for $t=1/\Gamma$ and compares with the exponential of the local rate over the whole closed grid. |

The [two slab tests](../numerics/sbp-upwind.md#two-analytic-slab-checks) use **two parallel velocities and four magnetic moments per species**. Their exact solutions have continuous space and time with that fixed velocity rule. The numerical speeds depend on its nodes, weights and field conventions. A code using a different velocity rule cannot use the quoted speeds or return time unchanged. The recurrence also assumes untruncated radial harmonics. Compare complex amplitudes as well as energies, since the latter discard phase.

The slab driver is `verification/sbp_slab.py`, with regression tests in `tests/regression/test_sbp_slab.py`. S2 has a gyaradax driver in `verification/collisions.py`. The native pitch checks are in `tests/unit/test_collisions.py`. The separate Landau checks are in `tests/unit/test_landau_operator.py` (`test_landau_invariants` and `test_landau_drag_refinement`). These are existing gyaradax checks. Running them in other codes requires matching the initial states and operators.

### Collisionless orbits

| Cases | Independent checks |
|---|---|
| [P1–P4](orbits.md#parallel-propagation) | Periodic phase mixing and recurrence, transmission across twisted links, outgoing energy and electromagnetic reflection. |
| [D1–D3](orbits.md#magnetic-drift) | Separate velocity coefficients, signed phase, density decay and streaming with variable drift. |
| [M1–M4](orbits.md#mirrors-and-toroidal-orbits) | Stationary energy profiles, harmonic rotation, trapped and passing elliptic periods and velocity truncation. M3 distribution snapshots use numerical characteristic integration. |

## B. Physics benchmarks

### B.1 Direct formulas

These formulas give the reference directly from the inputs. The value is exact for the stated formula, but the formula may describe only a physical limit. Section A lists the cases with exact model solutions.

The numbers below are rounded evaluations of existing reference functions in `verification/`, in the units of {doc}`analytical`. They illustrate individual scan points. A discrepancy includes the error of the limiting model.

| Case and reference function | Example target | What the comparison can establish |
|---|---|---|
| [K4 marginal slab ITG](waves.md#instability-threshold) | At $k_y=0.5$ and equal temperatures, $a_c=2.1445980552$ and $\omega_c=1.0526308382$. | Measure the zero of the growth rate and its shift as dissipation changes. |
| [N1 Alfvén collisions](waves.md#nonlinear-transfer) | Primary, secondary and tertiary amplitudes scale as powers 1, 2 and 3 of the launch amplitude. | Weak, long-wavelength reduced MHD limit. Compare complex fields through a period. |
| Z1 long-wavelength zonal residual, `zonal_gam.residual_long` | $\phi_\infty/\phi_0=0.09280535$ at $q=1.3$, $\varepsilon=0.1$ | Circular geometry, flux-surface response and orbit polarization in the long-wavelength, large-aspect-ratio limit. The archived Z1 score uses a different, finite-wavelength reference. |
| Z3 shaped residual, `zonal_gam.residual_shaping` | $0.17654013$ at $q=1.4$, $\varepsilon=0.1$, $\kappa=2$ | Miller elongation dependence, with zero triangularity and shift derivative in the scan. |
| Z4 geodesic acoustic mode, `zonal_gam.gam_explicit` | $(\omega,\gamma)=(1.79962117,-0.00975448)$ at $q=2$, $T_e/T_i=1$, $k_r v_{Ti}/\Omega_i=0.055$ | Geodesic restoring force and collisionless damping. Score frequency and damping separately. The damping formula omits trapped-ion and finite-aspect-ratio corrections. |
| C1 collisional zonal decay, `collisions.tau_xcd` | $\tau_d/\tau_{ii}=0.26324493$ at $q=1.4$, $\varepsilon=0.1$ | Pitch scattering with momentum restoration in the banana regime. Match collision backgrounds, frequency conventions and the definition of the e-folding time. |
| S1 fast pulse, `collisions.nu_s_sum` | Initial $dU/dt=-0.002221245$ for $U_0=3$, self background only, collision coefficient $0.01$ | Test-particle drag. The cold-beam slope approximates the width-0.2 start. Adding an electron background changes the target. |

The [archived campaign](analytical.md) has gyaradax, GKW, CGYRO and GENE results for the zonal and C1 scans. S1 has gyaradax and GKW results. The current repository provides gyaradax and GKW drivers for those scans. The raw archived traces are unavailable here.

The zonal and collision notebooks also plot Hinton–Rosenbluth limits. Keep the formula name with each result. In particular, the single zonal test in `tests/regression/test_gk_cases.py` uses a leading coefficient of 1.6 and a late-time RMS amplitude. The Z1 function above uses 1.635 and the scan fits the flux-surface-averaged potential. Their scores are not interchangeable.

### B.2 Numerically evaluated theory

The reference comes from solving a dispersion relation, evaluating an orbit integral or integrating a reduced equation. The simulation supplies only the measured observable. Where a case appears in both subsections, record which reference was used.

| Case and reference function | Reference calculation | Observable and conditions |
|---|---|---|
| [K2 and K3](waves.md) | Kinetic electron and multi-ion acoustic dispersion roots. | Frequency, damping and complex species moments. |
| [K4–K7](waves.md) | Slab temperature and density gradients, and constant magnetic drift. | Signed phase velocity, growth and distribution eigenfunctions of unstable branches. |
| [E2–E4](waves.md) | Compressive and shear roots of the full electromagnetic response and the high-frequency electrostatic root. | Three-field polarization, parallel electric field and electron inertia. |
| [C2](waves.md#collisional-acoustic-wave) | Legendre expansion and causal field integral with ion pitch scattering. | Time-dependent potential and velocity moments. |
| K1 ion acoustic wave, `kinetic.iaw_root` | Follow the least-damped ion acoustic root from high $T_e/T_i$ with kinetic ions and adiabatic electrons. | At $k_x=0.1$, $T_e/T_i=1$ and $k_\parallel=1$, $(\omega,\gamma)=(1.44373917,-0.60488613)$. Tests ion Landau damping and finite gyroradius effects. |
| E1 kinetic shear Alfvén wave, `electromagnetic.kaw_theory_curve` | Follow the shear Alfvén branch from small $k_\perp d_e$ with kinetic ions and electrons, $\phi$ and $A_\parallel$. | At $k_\perp d_e=1$, $\beta=m_e/m_i=0.0002724486$ and $k_\parallel=1$, $(\omega,\gamma)=(66.26901843,-14.12715247)$ in solver units, before division by $k_\parallel v_A$. |
| Z1 and Z2 finite-wavelength zonal residual, `zonal_gam.residual_orbit` | Integrate over particle orbits for the specified initial perturbation. | Compare $\phi_\infty/\phi_0$ across inverse aspect ratio (Z1) and radial wavenumber (Z2). This is the archived Z1 reference. |
| Z4 implicit GAM, `zonal_gam.gam_implicit` | Solve the complex GAM dispersion relation at the same parameters as B.1. | $(\omega,\gamma)=(1.81661263,-0.00993531)$. Keep the implicit and explicit predictions separate when reporting errors. |
| [T1](orbits.md#mirrors-and-toroidal-orbits) | Independent circular and elongated Miller surface calculations, orbit quadrature and backward characteristic integration. | Complex distribution, bounce or transit period, separatrix leakage and drift phase. |
| S1 fast pulse, `collisions.slowing_down_ode` | Integrate the cold-beam drag equation with the specified initial speed and collision backgrounds. | Compare the velocity history $U(t)$ beyond the initial slope. Finite pulse width and spreading limit the cold-beam approximation. |

For K1 and E1, compare frequency and signed damping separately. The [archived E1 scan](analytical.md) scored damping only for $|\gamma|/\omega\ge 10^{-3}$. Retain weaker roots as diagnostics of numerical dissipation. Report the absolute damping error while varying parallel resolution, velocity resolution and stabilization strength independently.

## C. Exact implementation checks

These isolate errors within a solver. Only codes implementing the same discrete operator should share a target for its numerical damping.

| Existing check | Target and scope |
|---|---|
| Scalar SBP pair and coupled wave | One constant stationary direction per closed scalar chain for nonzero speed and positive upwinding. For the slab harmonic, the initial fractional energy loss per transit is $2\epsilon n\sin^6(\pi m/n)$, or $9.87015\times10^{-5}$ at $n=18$, $m=1$, $\epsilon=0.1$. The finite-transit loss depends on the evolving profile. |
| SBP work and constraints | Polynomial exactness through degree two at the boundary, skewness on closed lines, open-face and volume work, zero net bracket work, and charge preservation at the [constrained origin](../numerics/sbp-origin.md). See `test_sbp_parallel.py` and `test_sbp_origin.py` for operator identities, and `tests/integration/test_sbp_solver.py` for sampled geometry, face and full-box work. |
| Geometry and links | Recovery of prescribed face metrics from sampled profiles and agreement of per-mode and full open-face lifts. See `tests/integration/test_sbp_solver.py`. |
| Gyroaveraging and field conversion | $J_0$, $2J_1(x)/x$, their limits at zero, and convergence of the numerical Ampère moment to $e^{-b}I_0(b)$ with velocity refinement. The mixed-variable solve uses the discrete moment on a finite grid. See `test_bessel.py` and `test_em.py`. |
| Collision identities | The closed pitch operator has exactly two independent stationary states $F_M$ and $E F_M$ before momentum restoration. Tests check the weighted spectrum, restored moments, and the S1 first-moment balance. S1 evaluates the balance on the evolving distribution, so it checks consistency without prescribing the trace. See `test_collisions.py` and the collisions notebook. |

The [recurrence loss estimate](../numerics/sbp-upwind.md#a-prediction-for-artificial-loss) is **asymptotic**. At 36 cells and $\epsilon=0.1$ it predicts a neutral energy loss of $5.399\times10^{-5}$, compared with $5.392\times10^{-5}$ measured with SBP 4–2. The predicted fifth-order scaling concerns artificial loss. The exact undamped return remains the shared physics target.

## What stays outside the theory-based set

| Existing material | Reason |
|---|---|
| C1 full collision operator | The decay formula in B.1 assumes a different collision model. |
| Drift-wave example in `notebooks/kinetic_analytical.ipynb` | The diamagnetic frequency is a limiting scale. The finite-geometry scan lacks a validated closed-form eigenfrequency for its parameters. |
| Checkpoint replays, code-to-code reference runs, matrix exponentials of a measured generator and turbulent statistics | Their target comes from a numerical solution. Keep these in separate regression and convergence studies. |

## Open coverage

| Solver area | Missing independent target |
|---|---|
| Parallel boundaries and geometry | Electromagnetic transmission across links with changing polarization and variable face metrics. P4 keeps the polarization fixed. Quantify the native open-boundary reflection under refinement. |
| Magnetic drift and mirror force | Convergence of the distribution and drift phase near the separatrix, and pressure-induced changes to the equilibrium itself. The pressure test isolates the explicit drift at fixed shape. |
| Gradient drive and rotation | Finite-rotation equilibria and centrifugal effects beyond the low-flow Coriolis and velocity-gradient terms. |
| Fields and electrons | Convergence of weak damping and field cancellation at physical mass ratio across the E1–E3 range. |
| [Collisions and species](relaxation.md) | C3–C7 cover finite-time test-particle diffusion, interspecies exchange, mixed relaxation and acoustic transients. Weakly collisional acoustic poles, unequal backgrounds and nonuniform magnetic fields need further checks. |
| Nonlinear dynamics | Secondary instability growth and saturation beyond the isolated N3 triad and N4 passive carrier. |
| Diagnostics | Dimensional transport normalization and turbulent statistics beyond the prescribed waves in species units. |
| Time integration and mode extraction | Long-time adaptive accuracy in broadband turbulence and mode separation for closely spaced branches. |

## Comparing codes

Use the [validation notebook conventions](https://github.com/gerkone/gyaradax/blob/master/notebooks/validation/README.md) for units, trace files and scan coordinates. Record the initial distribution, geometry, velocity weights, field definitions, collision backgrounds, grid, actual timestep, fit window and every numerical sink. Report the reference value and measured error separately. Use absolute errors for zero targets.

The older scan drivers use the native parallel solver. An SBP run needs an explicit closure choice. For S1 and S2 the only mode is $k_x=k_y=0$. The default SBP origin is frozen, so a conservation check alone could pass without any evolution. The constrained adiabatic origin projects out the net charge. Check the projected initial moments and a nonzero relaxation or drag signal before comparing those runs with the original starts.
