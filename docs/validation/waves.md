# Wave reference cases

The live driver runs the production JAX field solve, SBP 4–2 parallel operator and RK4 stages in FP64. The references in `verification/wave_theory.py` use only the specified model and SciPy. All measurements are initial-value experiments. No theoretical frequency or eigenvector enters the linear launch.

```sh
python -m verification run K4 K4-threshold
python -m verification run E2-high --refine nmu --grids 8 16 32
python -m verification run K2 --set te=5.0 --options damping=upwind strength=0.1
```

## Choosing a case

The reference ion has unit charge, mass, temperature and density except in K3. Temperatures are equal except where specified. E1 and E4 use the deuterium electron mass ratio $m_e=0.0002724486$. Other kinetic-electron runs default to $m_e=0.04$ to delay velocity recurrence. Change these with `--set me=... te=...` ($T_e/T_i$). The latter also sets the Boltzmann response in adiabatic cases. `python -m verification list` prints the default grid and the refined axes of each case.

| Case | Model and defaults | Initial perturbation of mixed $g/F$ |
|---|---|---|
| K1 | Adiabatic electrons, ion acoustic, $k=0.1$ | Ion density |
| K2 | Kinetic electrons, ion acoustic, $k=0.1$ | Equal fractional densities |
| K3 | D and fully ionized He with $(m,Z,n)=(1,1,0.8),(2,2,0.1)$, kinetic electrons, $T_e=3$, $k=0.1$ | Equal fractional densities |
| K4 | Slab ion temperature gradient, adiabatic electrons, $k=0.5$, drive $1.2 a_c$ | Ion density |
| K5 | Unsheared universal mode, $k=1$, common $R/L_n=8$ | Equal fractional densities |
| K6 | Electron temperature gradient, kinetic ions, $k\sqrt{m_e T_e}=0.5$ | Electron density |
| K7 | Pure toroidal ITG limit, $k=0.5$, $R/L_{Ti}=8$ | Ion density, constant along the line |
| E1 | Shear Alfvén with $A_\parallel$, $k=1$, $\beta=m_e$ | Electron parallel velocity |
| E2 | Compressive three-field mode, $k=0.2$, $\beta=0.1$ | Ion flow below $\beta=1$, perpendicular ion temperature otherwise |
| E3 | Three-field shear Alfvén, $k=0.2$, $\beta=1$ | Electron parallel velocity |
| E4 | Electrostatic high-frequency $\omega_H$ mode, $k=0.3$ | Electron parallel velocity |
| C2 | K1 with ion self pitch scattering, $\Gamma=0.1$ | Ion density |
| N1 | Two counterpropagating shear waves, $k=0.1$, $\beta=0.25$ | Prescribed primary potentials and currents |

Vary `k` in reference gyroradius units for every case. In E1, $k_\perp d_e=k\sqrt{m_e/\beta}$. Use `beta` for E1–E3 and N1. E2 deliberately selects two different compressive poles. Below unit beta, follow the propagating acoustic branch from low beta. At and above unity, target the nonpropagating Barnes pole. This switch is a benchmark choice. E3 follows the shear root from small perpendicular wavenumber. For the inertial transition vary beta relative to the **chosen** electron mass. Check branch continuity when extending scans away from these defaults.

Set the resolution with `--grid` or `--refine`. An automatic run uses 75% of the RK4 stability limit. The box extends to four thermal speeds in each velocity coordinate. Linear runs reject fit windows extending beyond 85% of the earliest parallel recurrence $2\pi/(v_{Ts}\Delta x)$. K7 has no parallel phase mixing. Increasing $T_e/m_e$ or the observation time can require thousands of velocity points. Upwind storage is quadratic in the reduced velocity dimension. Budget memory before a physical-mass scan. A reference alone is inexpensive, for example

```python
from verification.wave_theory import ME, frequency, model
for te in (1, 5, 10, 20):
    print(te, frequency(model("K2", me=ME, te=te)))
```

## Reference conventions

Use $\exp(i k_\parallel z-i\omega t)$, $\gamma=\Im\omega$ and $k_\parallel=1$ in reference units for linear waves except K7, where it vanishes. Time is in $R_\mathrm{ref}/v_{T,\mathrm{ref}}$. With $x=v_\parallel/v_{Ts}$, $y=v_\perp^2/v_{Ts}^2$, $v_{Ts}=\sqrt{T_s/m_s}$, let $J=J_0(\alpha)$ and $W=2yJ_1(\alpha)/\alpha$ with $\alpha=k\sqrt{m_sT_sy}/Z_s$. The Maxwellian average uses $e^{-x^2-y}\,dx\,dy/\sqrt\pi$. The nonadiabatic response is

$$
\frac{h_s}{F_s}=\frac{Z_s}{T_s}
\frac{\omega-\omega_{*s}^T}{\omega-k_\parallel v_{Ts}x-\omega_{ds}}
\left[J(\phi-2 v_{Ts} x A_\parallel)+\frac{T_s}{Z_s} W B_\parallel\right].
$$

Here $\omega_{*s}^T=k T_s[R/L_n+(x^2+y-3/2)R/L_T]/Z_s$. The gradient sign corresponds to the slab's positive drive coefficient. Only K7 has $\omega_d=k(x^2+y/2)$, an idealized constant curvature and grad-$B$ combination. K7 integrates the growing branch by quadrature in $x^2,y$ and checks a higher order. Elsewhere the parallel moments follow from the Landau continuation of the plasma dispersion function by polynomial division. The perpendicular integrals use Gauss–Laguerre quadrature.

Write $H=h/F$. Set the determinant of the active equations to zero,

$$
\begin{aligned}
\sum_s n_s Z_s\langle J H_s\rangle
 &= \left(\sum_s n_s Z_s^2/T_s+n_{ad}/T_{ad}\right)\phi,\\
k^2 A_\parallel &= \beta\sum_s n_s Z_s v_{Ts}\langle x J H_s\rangle,\\
B_\parallel &= -\tfrac\beta2\sum_s n_s T_s\langle W H_s\rangle .
\end{aligned}
$$

The sums cover kinetic species. Suppress inactive field columns and rows. See [Howes et al.](https://arxiv.org/abs/astro-ph/0511812) for electromagnetic slab theory, [Energetic bounds, Part 5](https://doi.org/10.1017/S0022377825000479) for the two ITG limits and [Landreman et al.](https://arxiv.org/abs/1411.1807) for density-gradient physics. The implemented K5 has zero magnetic shear.

## Instability threshold

For K4 let $a=k R/L_{Ti}$, $b=k^2/2$, $G=e^{-b} I_0(b)$, $H_0=1/2+b[1-I_1(b)/I_0(b)]$ and $D=1+T_i/T_e$. At marginality the coefficient of the imaginary Landau response vanishes. The two conditions $\zeta-a(\zeta^2-H_0)=0$ and $D-Ga\zeta=0$ give

$$
\zeta_c=\sqrt{D H_0/(D-G)},\qquad a_c=D/(G\zeta_c).
$$

`K4-threshold` samples $a/a_c=0.90,0.97,1,1.03,1.10$, then interpolates the measured growth rates through zero. A missing or nonmonotone bracket fails. Report the marginal frequency, $a_c$ and signed fractional shift. To isolate stabilization bias repeat the scan at zero strength on the same grid. Velocity quadrature and spatial error also shift the crossing.

For single runs `drive` is a multiple of $a_c$ in K4. For K6 it scales the analogous adiabatic-ion estimate in electron units (default 1.6). K6 keeps kinetic ions in the actual root and run. For K5 and K7 the argument sets $R/L_n$ and $R/L_{Ti}$ directly.

## What limits the error

SBP without damping, FP64 on CPU, varied one axis at a time around 24 parallel cells, 128 parallel velocities and 16 magnetic moments.

| Cases | Behaviour of the frequency error |
|---|---|
| K1, K4 to K7, E1, E4, C2 | Second order in `nmu`, no change from 24 to 48 parallel cells |
| E3 | Falls with `ns` until 24 cells, then limited near 2e-5 |
| K2, K3, E2 | Changes little on every axis. The error is 9e-4, 6e-4 and 2e-2. The cause was not isolated. |
| N1 | The reference is the long-wavelength fluid limit, so the difference is a diagnostic |

## Measurements and trace format

The live NPZ contains `t`, complex `signals[time,channel]` and JSON `meta`. Metadata records the model, grid, actual step, fit start, recurrence time, damping and channel order. Each species tuple gives mass, charge, temperature, density, density gradient and temperature gradient. The K4 scan stacks signals and final distributions along a leading drive axis and stores each point's metadata in `scan`. Use the same format to score another code. The [notebook format](closed-form.md) remains available for the separate archived K1 and E1 measurements.

Project onto the launched harmonic with SBP quadrature. Convert $g$ to physical $f$ before forming moments. The four channels per species integrate $J f$ against $1,x,2x^2-1,y-1$ with unit-density normalization. These are gyroaveraged distribution moments in each species' thermal units. The perpendicular pressure moment is the sum of density and perpendicular temperature. The field response uses its own $W$ weight.

A joint matrix pencil fits all channels before matching the nearest resolved pole to the theoretical branch. Use at most eight poles, or twelve for K3. Check the recorded residual and repeat at finer resolution. A small fit residual alone cannot establish branch identity. Compare real and imaginary parts of every residue ratio using the largest predicted field as denominator, including $E_\parallel=i(2\omega A_\parallel-\phi)$ in these units. Growing electrostatic cases also compare the final distribution with the predicted eigenfunction using a Maxwellian-weighted relative norm. The optional `final_f`, `vp`, `yperp` and `weights` arrays supply that comparison. A finite-time distribution can still contain other modes. Damped Landau poles do not provide ordinary velocity-space eigenfunctions.

## Collisional acoustic wave

C2 uses only ion self pitch scattering with `nu` setting $\Gamma$. There is no momentum restoration, friction or energy diffusion. At each speed the Legendre collision eigenvalue is $-\ell(\ell+1)D_{\theta\theta}(v)/v^2$ with the Maxwellian test-particle coefficient. Multiplication by pitch cosine is tridiagonal. Exponentiate the resulting streaming and scattering matrix, then solve the scalar causal integral for the potential by trapezoidal quadrature. Compare the maximum absolute complex error over each full trace. The reference resolves speed independently on $[0,8]$. Set `nu=0` for the collisionless control.

## Nonlinear transfer

N1 follows the weak collision in [Howes and Nielson](https://arxiv.org/abs/1306.1455) and its [gyrokinetic comparison](https://arxiv.org/abs/1306.1456). Use $\psi=2v_A A_\parallel$, $v_A=1/\sqrt\beta$, and equal primary potential Fourier coefficients $P$ (`amplitude`, default 8). Launch $(1,0,-1)$ and $(0,1,1)$ with $\psi=\mp\phi$ respectively, in units $(k,k,1)$. A discrete density and current lift sets these fields. The secondary $(1,1,0)$ is purely magnetic to second order,

$$
\psi_2=\frac{k^2P^2}{i v_A}(1-e^{-2i v_A t}).
$$

The two tertiary modes $(2,1,-1)$ and $(1,2,1)$ follow by integrating the product of the secondary and each primary in the two Elsässer components. The vorticity forcing factor is $(2-1)/5$ from the squared perpendicular wavenumbers. The reference keeps the resonant term linear in time. Compare complex fields through one period and measure powers by repeating at $P/2$. The saved array has axes amplitude, time, mode and field. Keep $k^2 P/v_A\ll1$ and check convergence toward the long-wavelength, small electron inertia limit. Finite gyroradius, initial kinetic transients and higher-order terms all contribute to the difference.

## Matched wave scans

Run these commands from the checkout root. The full plan contains 336 runs. Use a fresh output directory for each solver revision.

```sh
python -m workflows plan wave --group K4-critical
python -m workflows run wave "$OUT/wave"
python -m workflows report wave "$OUT/wave"
```

Each of the 16 groups has 21 configurations. K4 growth and marginality are separate groups, as are E2 at beta 0.1, 1 and 10. Compare zero damping with upwind and curvature damping at strengths 0.1 and 0.3 on 12, 24 and 36 parallel cells. At 24 cells and upwind strength 0.1, vary parallel velocity resolution, magnetic moment resolution and RK4 step size independently. The fixed substep counts in `workflows/waves.py` keep physical timesteps matched within spatial comparisons. Recheck stability when changing the plan.

Workers can use distinct zero-based `--shard` values and a common `--count`. Use `resume` to continue a partial plan. The complete report checks common sample times and writes absolute errors and signed changes from the controls in `scores.csv`. For single-point dispersion runs, `fit_windows.csv` repeats the fit with the first 12.5% and 25% of the original interval omitted. An unresolved late pole leaves a blank measurement and a diagnostic.

For E2 at beta of at least one, require less than 0.1 radian of fitted phase advance across the window to identify the nonpropagating branch. K7 is a parallel null control. Equal strength parameters can yield different grid-scale attenuation. A smaller shift from the control shows less contamination of a resolved wave. It leaves damping of unresolved modes an open question.
