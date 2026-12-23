# Transport, nonlinear interactions and time integration

Run all three FP64 suites from the repository root. The tests print the measured errors with `-s` and enforce a separate tolerance for each observable.

```sh
python -m pytest -q -s tests/regression/test_transport_fluxes.py
python -m pytest -q -s tests/regression/test_nonlinear_interactions.py
python -m pytest -q -s tests/regression/test_rotation.py tests/regression/test_time_integration.py
```

These are controlled JAX tests with SBP 4–2 and zero numerical dissipation. They use small discrete velocity models where an exact solution exists, and refine velocity space separately for the continuum flux integrals. The examples below give CPU measurements. On GPU, leave the CPU backend available for JAX callbacks (for example, `JAX_PLATFORMS=cuda,cpu`).

## Signed transport

Let $v=v_\parallel/v_{Ts}$, $w=v_\perp^2/v_{Ts}^2$, $F=\pi^{-3/2}\exp(-v^2-w)$ and $a=0.6$. Prescribe $f=A(1+av)F\cos(\mathbf{k}\cdot\mathbf{x}+\alpha)$ and a field $A\cos(\mathbf{k}\cdot\mathbf{x})$. At unit field strength and `efun=-1`, the radial velocity is $-\partial_y\chi$ where $y$ denotes binormal position. The spatial average supplies $-k_y A^2\sin(\alpha)/2$. The moments in species units are $1$, $v^2+w$ and $v R(B_t/B)\,\mathrm{sign}(B)$. The heat channel here is the kinetic energy moment.

The discrete test multiplies the real waves on an $11\times11$ torus. It checks both signs, zero phase, doubling both amplitudes, opposite radial indices, distinct binormal modes, nonuniform surface weights, per-mode and summed results. Separate $\phi$, $A_\parallel$ and $B_\parallel$ runs check the two species $(m,Z,T)=(1,1,1),(0.16,-1,1.5)$. The maximum absolute residual was $6.7\times10^{-16}$. A separate single-species test checks the flutter diagnostic without cached coefficients. The compression-only run checks the initial coupled field solve and the saved history.

For the continuum test, set $R(B_t/B)\,\mathrm{sign}(B)=1$, $|\mathbf{k}|=1$, $k_y=0.8$, $A=1$ and $\alpha=\pi/2$. Write $b=mT/(4Z^2)$ and $C=-0.4 e^{-b}$. Gaussian integration of $J_0(2\sqrt{bw})$ and $w\,2J_1(2\sqrt{bw})/(2\sqrt{bw})$ gives the following triples.

| Field | Particle, energy and momentum |
|---|---|
| $\phi$ | $C(1,3/2-b,a/2)$ |
| $A_\parallel$ | $-2\sqrt{T/m}\,C(a/2,a(5/4-b/2),1/2)$ |
| $B_\parallel$ | $(T/Z)C(1,5/2-b,a/2)$ |

On $24\times12$, $48\times24$ and $96\times48$ velocity grids extending to five thermal speeds, the worst relative error across all 18 entries was 1.933%, 0.469% and 0.116%. Every error must fall by at least a factor of $1/0.32$ per doubling. This checks the midpoint quadrature at these resolutions, before the finite-box error dominates.

## N2–N4

**N2.** For $\mathbf p=(0.6,0)$ and $\mathbf q=(0,0.4)$ the coefficient at $\mathbf p+\mathbf q$ is $0.24(\chi_p g_q-\chi_q g_p)$. The conjugate pump gives the other sideband. Check every retained coefficient for both Fourier implementations, with each field acting separately. The maximum absolute residual was $1.5\times10^{-17}$.

**N3.** Retain $|i_x|\le2$, $|i_y|\le1$. The two nonzonal modes $(1,\pm1)$ and zonal $(2,0)$ form a closed triad with their conjugates. Distinct species and different perpendicular velocity profiles give a nonzero zonal response. The direct convolution in `verification/coupling.py` uses independent Bessel functions and the finite-grid charge integral divided by $\sum_s Z_s^2(1-\Gamma_{0s})/T_s$ at unit densities. It predicts $\dot\phi_{2,0}=0.20602099-0.21889730i$. Check the initial complex derivative, then integrate the triad with DOP853 to the **actual** endpoint of each adaptive run. Set the timestep ceiling to $0.15\sqrt{8}/\Omega$ with the initial bracket bound $\Omega$ and start at 80% of that ceiling. Halving the ceiling twice and doubling the step count from 12 to 24 and 48 gave relative distribution errors of $5.14\times10^{-7}$, $3.49\times10^{-8}$ and $2.26\times10^{-9}$ in the Euclidean norm relative to the launch.

**N4.** Equal masses and opposite charges allow a stationary cosine potential and a common passive perturbation. For the initial unit carrier, $\exp(i z\sin x)$ gives complex sidebands $J_m(z)$ at $z=1.35$. Comparing the entire state also checks that the pump stays fixed. Ten sidebands on each side and 96 steps gave maximum absolute error $1.40\times10^{-10}$.

## Rotation, spectrum and time

The [T1 surfaces](orbits.md) provide independent circular and elongated Miller references. Resolve the vertical direction in the local normal and tangent frame to predict both Coriolis components. The pressure term follows from $E^{\psi\zeta}=1/(4\pi\psi')$ with $\psi'=\epsilon\kappa/(q\sqrt{1-\epsilon^2})$. Multiply by $k_y T\beta'/(Z B^2)$ and either $v^2$ or $v^2+B\mu$. The parallel flow drive follows from differentiating a shifted Maxwellian with $R B_t/B=1/B$. Reverse each input and subtract the zero-input RHS. Max-norm errors relative to the target peak were below $3.5\times10^{-9}$ for circular and $4.1\times10^{-7}$ for Miller. These tests set `GKParams` directly and hold the equilibrium fixed. They exclude centrifugal effects and equilibrium reshaping.

At $k_\parallel=0$ the six-velocity drift model has an independent diagonal plus rank-one generator. Its growing and decaying modes have $\mathrm{Re}\,\lambda=\pm0.537887145$ with $\mathrm{Im}\,\lambda=-0.794448006$, reversed in frequency by reversing the drive and drift. Compare direct Arnoldi eigenvalues and fit the time traces using $\lambda=-i\omega$. These are discrete modes. The test makes no identification of a collisionless Landau pole with an eigenvalue. Over two time units, halving the fixed timestep twice from $1/16$ checks fourth-order amplitude, phase and complex error.

The [travelling-wave recurrence](../numerics/sbp-upwind.md) uses 24 parallel cells and eight radial sidebands in each direction. At each adaptive endpoint near one period, compare the neutral amplitude with the exact continuous solution and the full state with an eight-times finer fixed-step run on the same grid. The latter error fell from $6.03\times10^{-7}$ to $3.81\times10^{-8}$ when we doubled the step count from 80 to 160 and halved both the timestep ceiling and the initial step. The neutral error stayed at 1.84%. This separates temporal accuracy from the remaining spatial and Fourier errors. An additional exact exponential test checks growth over unequal steps and across a window reset.

In the triad and recurrence tests the step grows to a prescribed ceiling. Their convergence checks RK4 accuracy with varying steps. The separate `test_measured_load_against_frozen_operator` in `tests/integration/test_cfl_trajectory.py` compares the stage estimate with power iteration while holding the bracket fields fixed.

## Electromagnetic CFL replay

At step 128,000 of the JET 66404 electromagnetic run, a frozen electron slice had an advection frequency of at least 2225.4. The original timestep of 0.001501 put that mode beyond the RK4 imaginary-axis crossing. An independent reconstruction of the checkpoint fields gave a bracket frequency bound of 3912.7. In the earlier bracket-based controller, with both safety factors set to 0.95 and the input ceiling at 0.002, the combined linear and nonlinear estimate selected 0.00055621.

With that earlier controller, the JAX and CUDA brackets each completed 200 adaptive steps from this checkpoint on four A100s using the native parallel stencil and mixed-precision nonlinear terms. At the CUDA endpoint, $t=221.78465$, 800 uniform steps over the same interval gave a relative distribution difference of $3.28\times10^{-5}$ in the Euclidean norm. The relative ion and electron heat-flux differences were $8.20\times10^{-6}$ and $-7.25\times10^{-6}$, respectively. These measurements cover the interval containing the original failure at step 128,005.

The [stage-based controller](../numerics/index.md#measured-rk4-step) was tested from the same checkpoint on one H100 NVL with the JAX backend, native stencil, mixed precision and collisions. The grid was $2\times48\times12\times32\times191\times48$ in species, parallel velocity, magnetic moment, field line, radial and binormal modes. The run accepted 150 steps with one retry. A separate test disabled rejection and targeted 0.935 and 1.1 times the measured limit. The first run completed 40 steps. In the second the electron tail energy became nonfinite by step five. The outermost electron magnetic moment already carried unusually high energy at restart. This short test checks the response near the stability boundary and does not establish saturated flux accuracy.
