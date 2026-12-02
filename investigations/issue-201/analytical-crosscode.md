# Parallel damping on analytical slab waves and toroidal zonal flows

We ran the same physical perturbations through stock CGYRO and the native and corrected Gyaradax parallel damping operators. We also ran stock GKW for the long- and finite-wavelength residuals, the GAM and an elongated surface. Two tests distinguish deficiencies in the numerical damping. Higher parallel harmonics expose excess electromagnetic damping in native Gyaradax. A long-wavelength zonal perturbation exposes a loss of residual flow shared by both Gyaradax operators at unit damping strength.

![Alfvén damping versus points per wavelength, and late zonal potential versus damping strength](results/crosscode-damping.png)

## How the papers and sources define the benchmarks

| Source | Observable and choice of comparison |
|---|---|
| Peeters et al., GKW | The distributed paper inputs and figure contain a zonal potential trace and an inverse-aspect-ratio scan. At $q=1.3,\epsilon=0.05$, the archived GKW marker is 0.0713 and the plotted theory line is 0.07105. GKW initializes a Maxwellian ion-density perturbation at the two conjugate radial harmonics. We retained its native launch in our independent GKW runs. [Paper](https://doi.org/10.1016/j.cpc.2009.07.001) · [Original inputs](/system/user/publicwork/galletti/gkcodes/gkw/gkw-src/doc/benchmarks/zonal_flow/zonal_flow_test.tar.gz) · [Original figure data](/system/user/publicwork/galletti/gkcodes/gkw/gkw-src/doc/fig/RHbench.fig) · [Initialization](/system/user/publicwork/galletti/gkcodes/gkw/gkw-src/src/init.f90:1470) |
| Candy, Belli & Bravenec, CGYRO | Figure 10(a) compares the collisionless residual with Rosenbluth–Hinton theory at $\epsilon=0.033$ as $q$ varies. We sampled two safety factors at this aspect ratio. Figure 10(b) is a separate kinetic-electron, collisional comparison. The distributed regression deck `reg12` also has collisions and two kinetic species. We constructed collisionless adiabatic-electron decks. CGYRO initializes the gyrocentre distribution with an ion $J_0$ factor, which we included in the Gyaradax runs. [Paper, §4.3](https://doi.org/10.1016/j.jcp.2016.07.039) · [Regression input](/system/user/publicwork/galletti/gkcodes/cgyro/gacode-gpu/cgyro/tools/input/reg12/input.cgyro) · [Initialization](/system/user/publicwork/galletti/gkcodes/cgyro/gacode-gpu/cgyro/src/cgyro_init_h.F90:80) |
| Monreal et al. and Xiao, Catto & Dorland | The initial-value orbit integral gives a reference for each launch at finite radial wavelength. The distinction matters at $k_r\rho_i=0.25$. For the circular large-aspect-ratio orbit model the source-driven level is 0.12263, the Maxwellian-launch level is 0.09456 and the $J_0$-launch level is 0.09490. We used the latter two in the respective comparisons. [Initial-value formula, Eqs. 44–45](https://arxiv.org/abs/1505.03000) · [Polarization and finite-orbit-width theory](https://dspace.mit.edu/entities/publication/996a3852-ad4d-47d9-b01c-c448eba5f1d4) |
| Sugama & Watanabe and the GAM inter-code benchmark | The geodesic acoustic mode supplies an independent complex frequency in the same time history. We used the implicit dispersion relation with its published erratum, including the first finite-orbit-width correction. The expansion assumes circular flux surfaces, small inverse aspect ratio and small orbit width. [Erratum](https://www.cambridge.org/core/journals/journal-of-plasma-physics/article/abs/erratum-collisionless-damping-of-geodesic-acoustic-modes-j-plasma-physics-2006-72-825/442A27E437ADC8ACBB2BCABF0865EB50) · [Cross-code assessment of the ordering](https://arxiv.org/abs/1705.06554) |
| Barnes et al. and Howes et al. | The uniform collisionless Maxwellian admits a full ion-acoustic initial-value solution and a kinetic Alfvén dispersion relation. We used finite perpendicular ion gyroradius for the acoustic launch. For the Alfvén wave we varied the parallel harmonic at fixed perpendicular wavenumber and beta, so the continuum complex frequency scales exactly with harmonic number. [Ion-acoustic initial-value problem, Appendix A](https://scientific-publications.ukaea.uk/wp-content/uploads/Published/POPVOL17p032106.pdf) · [Uniform gyrokinetic dispersion](https://arxiv.org/abs/astro-ph/0511812) |

## Higher parallel harmonics of the inertial Alfvén wave

Launch electron parallel current with poloidal phase $e^{im\theta}$ in the uniform electromagnetic slab, $\beta_i=2.7244\times10^{-5}$, $k_\perp d_e=0.03$, $m_e/m_i=2.7244\times10^{-4}$ and $T_i=T_e$. Both kinetic species, potential and parallel vector potential evolve. The continuum pole in units of $v_{thi}/R$ is $m(191.49261713-0.00029896451i)$. In both solvers we project $A_\parallel$ on the launched harmonic, isolate its positive-frequency component, and fit in the scaled time $mt$. This keeps the number of cycles identical across harmonics. The square and charge correction act at each Gyaradax RK stage. CGYRO uses its stock parallel upwind term in the straight-field limit $qR=1$, with $R/a=10^6$.

| Harmonic | Parallel points per wavelength | Theory damping | Native Gyaradax | Corrected Gyaradax | Stock CGYRO |
|---:|---:|---:|---:|---:|---:|
| 2 | 32 | 0.00059793 | 0.088356 | 0.00069691 | 0.00059722 |
| 4 | 16 | 0.00119586 | 1.378479 | 0.00275820 | 0.00120261 |
| 4 | 32 | 0.00119586 | 0.176711 | 0.00139383 | 0.00119445 |
| 4 | 64 | 0.00119586 | 0.023240 | 0.00121937 | — |

The entries are damping magnitudes from the first fit window. At four wavelengths per turn the corrected damping goes from 2.306 times physical to 1.166 and then 1.020 as the mesh doubles twice. Even the finest native run damps 19.43 times too fast. At fixed harmonic, the corrected excess damping falls by factors of 7.9 and 8.4, close to the factor of eight expected for a fourth difference divided by grid spacing. Across the two fit windows the CGYRO damping at 16 points per wavelength ranges from 0.001158 to 0.001203. The Gyaradax window dependence is negligible at the quoted precision.

The discrete pole calculation uses the fourth-order centered streaming symbol and the fourth-difference damping symbol $16\sin^4(mh/2)/(12h)$, where $h=2\pi/N_\theta$. Solving the resulting two-species dispersion relation reproduces the Gyaradax damping trend without fitting a dissipation coefficient. In particular, doubling both $m$ and $N_\theta$ preserves the number of points per wavelength. Both the physical rate and the measured Gyaradax rates double. The evidence supports using points per parallel wavelength when interpreting the correction’s accuracy. [Both fit windows, continuum and discrete poles](results/inertial-harmonics.csv)

## Collisionless toroidal residual and geodesic acoustic mode

The calculations use unshifted Miller surfaces, one kinetic Maxwellian ion, flux-surface-subtracted Boltzmann electrons, $T_e=T_i$, zero gradients and zero collisions. The observable is the signed, flux-surface-averaged potential at the positive radial wavenumber, divided by its launch value. Time is in $R/v_{thi}$, $v_{thi}=\sqrt{2T_i/m_i}$. Gyaradax excites both conjugate radial modes. CGYRO evolves its single zonal test mode. Stock GKW uses its own mode-box shear to produce the requested $k_r$, verified against the exported radial grid. The GKW reference run uses `disp_par=0.01` with its RMS velocity scaling. We repeated the long-wavelength case at zero and unit damping. Native and corrected Gyaradax both use `disp_par=1` except in the strength controls. We record three consecutive 20-unit means so that oscillations and secular changes remain visible in the residual estimate.

| $q$ | $\epsilon$ | $k_r\rho_i$ | Orbit theory, $J_0$ launch | Native Gyaradax | Corrected Gyaradax | CGYRO | GKW, Maxwellian launch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.3 | 0.050 | 0.025 | 0.07024 | 0.06048 | 0.06042 | 0.07149 | 0.06526 |
| 1.3 | 0.050 | 0.250 | 0.09490 | 0.08472 | 0.08471 | 0.09254 | 0.08788 |
| 1.0 | 0.033 | 0.025 | 0.09513 | 0.08047 | 0.08041 | 0.09696 | — |
| 1.5 | 0.033 | 0.025 | 0.04489 | 0.04322 | 0.04321 | 0.04895 | — |

The Gyaradax and CGYRO entries use their fine grids. The two $\epsilon=0.033$ rows sample the ordering of CGYRO Fig. 10(a) at a radial wavenumber we selected. The leading Rosenbluth–Hinton formula plotted in that paper gives 0.10196 and 0.04804 at the two safety factors. The finite-wavelength orbit integral supplies a second comparison. At $q=1.5$ the CGYRO level moves from 0.05349 to 0.04895 on refinement, so the remaining difference from 0.04489 cannot be assigned uniquely to the orbit approximation. For the finite-wavelength GKW case the corresponding Maxwellian-launch target is 0.09456.

The circular orbit calculation integrates over trapped and passing orbits independently of the evolution codes. Its gyroradius convention is $\sqrt{T_i/m_i}/\Omega_i$, so it receives the listed $k_r\rho_i$ divided by $\sqrt{2}$. Increasing the energy and pitch quadrature orders from 48 and 400 to 64 and 512 changes the reported reference levels by less than $10^{-7}$. Finite aspect ratio and finite simulation time still limit comparison with that orbit model. Residual means cover $[80,100]$ unless specified.

### What changes the long-wavelength residual

At $q=1.3$, $\epsilon=0.05$, $k_r\rho_i=0.025$, unit-strength corrected damping gives a late mean 14.0% below orbit theory. On the same grid, turning damping off closes 90% of this deficit. Doubling only the parallel-velocity resolution from 160 to 320 changes the corrected mean by 0.00002. Doubling only the parallel spatial resolution from 48 to 96 raises it by 0.00529.

| Parallel damping | $N_\theta$ | $N_{v_\parallel}$ | Mean potential, $t=80$ to 100 |
|---|---:|---:|---:|
| Off | 48 | 160 | 0.06927 |
| Corrected, 0.01 | 48 | 160 | 0.06882 |
| Corrected, 0.1 | 48 | 160 | 0.06609 |
| Corrected, 0.3 | 48 | 160 | 0.06396 |
| Corrected, 1 | 48 | 160 | 0.06042 |
| Corrected, 1 | 48 | 320 | 0.06040 |
| Corrected, 1 | 96 | 160 | 0.06571 |
| Off | 96 | 160 | 0.07052 |

Starting from the undamped trajectory and switching unit-strength corrected damping on at times 10, 40 and 80 gives late means of **0.06071, 0.06379 and 0.06934**. Each prefix agrees with the undamped trace through the switch to numerical precision. The last 20 time units of damping alone change the mean by only 0.00007. Damping over the earlier evolution accounts for most of the bias at the measurement time. These finite-time measurements leave the infinite-time behavior open.

Stock GKW on its fixed $(48,96,16)$ grid gives 0.06576, 0.06526 and 0.05596 at parallel damping strengths 0, 0.01 and 1. Its zero-to-unit loss of 0.00980 is comparable to the 0.00885 loss in fine Gyaradax. GKW and Gyaradax use different velocity quadratures and launches in this test. The within-code changes isolate the damping dependence independently of their baseline difference.

The zonal Boltzmann-electron susceptibility depends on the flux-surface average. For the unit ion in these runs, $Q=\mathrm{diag}(2-\Gamma_0)-\mathbf1\langle\cdot\rangle$. If $W$ is the ion charge quadrature and $R=J_0F_M$, the inverse applied to the weighted fourth difference $d$ is $d-R(Q+WR)^{-1}Wd$. We solve this diagonal-plus-rank-one system and verify $(I+R Q^{-1}W)d_{\rm corrected}=d$ against the actual Gyaradax field solve before evolving a corrected trace. This is the electrostatic zonal extension of the issue-201 correction. An early implementation summed a singleton broadcast axis instead of the field-line axis. The inverse check caught it. All reported corrected toroidal traces were rerun with the verified solve. [Driver and inverse check](scripts/zonal_reference.py) · [All averaging windows, resolutions and fit residuals](results/zonal-transient.csv)

### Where native damping changes the zonal residual

The native parallel fourth difference acts along the field line at fixed $(v_\parallel,\mu)$. Its coefficient at the default `idisp=2` uses the unweighted grid RMS parallel speed, $2.30936\,v_{thi}$ on the 160-point grid. This coefficient stays finite for the slow parallel motion of ions close to the trapped–passing boundary. At fixed $(v_\parallel,\mu)$, neighboring field-line samples have different magnetic fields and thus different orbit energies. A distribution that varies with orbit energy can consequently have a nonzero fourth difference on this grid. [Native coefficient](../../gyaradax/operators/precompute.py) · [Periodic stencil, class 2](../../gyaradax/operators/stencils.py)

We classified each output row of the native damping source by $\eta=(E-2\mu B_{\max})/[2\mu(B_{\max}-B_{\min})]$, with $E=v_\parallel^2+2\mu B$ in code units. Negative values label trapped orbits and positive values label passing orbits. We chose the interval $|\eta|<0.25$ to sample both sides within one quarter of the mirror-well depth. With $L_0$ the undamped evolution operator, $D$ the native damping and $P_j$ a pitch-bin mask, we integrated $\dot g_j=L_0g_j+P_jDf_{\rm native}$ from zero at the same RK4 stages as the native trajectory. Linearity gives $\sum_jg_j=f_{\rm native}-f_{\rm off}$. Applying the zonal field solve to this sum reproduces the independently evolved field difference within $1.5\times10^{-14}$ at all 801 output times on each grid.

| Parallel cells | Parallel velocities | Native minus off, $t=80$ to 100 | Barely trapped source $[-0.25,0)$ | Barely passing source $[0,0.25)$ | All other rows combined |
|---:|---:|---:|---:|---:|---:|
| 48 | 160 | −0.008793 | −0.000400 | −0.008754 | +0.000360 |
| 48 | 320 | −0.005897 | +0.000510 | −0.006545 | +0.000138 |
| 96 | 160 | −0.004809 | −0.002755 | −0.003148 | +0.001093 |

The fourth-difference source in the narrow pitch band around the boundary drives the loss on all three grids. Its split between barely passing and barely trapped ions varies with resolution. The entries are signed contributions to the measured field propagated from the damped trajectory. Other regions can offset the loss. Doubling the velocity resolution also moves the undamped level from 0.06927 to 0.06636 while the native level stays near 0.06046. Thus the finite-time gap to orbit theory also depends on the undamped calculation. [All pitch bins and time windows](results/zonal-pitch-budget.csv)

On the $48\times160$ grid, changing only the native speed coefficient to local $|v_\parallel|$ (`idisp=1`, `disp_par=1`) raises the late mean from 0.06048 to 0.06719. A constant-speed control at `disp_par=0.24435692339681506` gives 0.06443. That strength equates its speed coefficient with the Maxwellian-weighted mean of the local-speed coefficient, using the same parallel quadrature. The additional 0.00275 recovered with local weighting shows that the velocity dependence itself matters. These runs measure the signed finite-time zonal response for this collisionless electrostatic deck. [Control traces](</system/user/publicwork/volkmann/issue201-pitch-budget>)

To replay a budget using the environment variables and Python from the reproduction section, first generate the native and off fine-grid traces in the same directory with `zonal_reference.py`. Pass the same grid override to all three commands. The speed controls use the native driver with `--idisp 1` or `--strength 0.24435692339681506`.

```bash
r=investigations/issue-201/scripts
python -B "$r/zonal_reference.py" native long "$out" --fine
python -B "$r/zonal_reference.py" off long "$out" --fine
python -B "$r/zonal_pitch_budget.py" "$out" "$out/pitch.npz"
```

### Resolution of the barely passing transient

We repeated the self-consistent long-wavelength zonal runs to recover the complex positive-$k_r$ ion distribution. The original archives contain field traces. We kept the launch, 24 magnetic moments, time step 0.00625 and physical geometry fixed. At each snapshot we checked the normalized potential against the corresponding archive, with a maximum absolute discrepancy of $4.7\times10^{-13}$ or less. We used the undamped trajectory on each grid to measure resolution and also ran the coarse grid with native unit damping to measure its effect on the same structures.

We compared all 9,760 coarse rows with $0\leq\eta<0.25$, retaining both velocity signs and the original phase-space quadrature divided by the Maxwellian. At each coarse row we matched field-line position, magnetic moment, energy and velocity sign by periodic cubic interpolation in position and cubic interpolation in velocity. We interpolated the fine magnetic field to the target position to obtain the velocity for the target energy. We measured the complex distribution change $f(t)-f(0)$ and the unscaled native fourth difference of $f(t)$. For the latter we reconstructed each of the five coarse stencil taps at its own energy, keeping the coarse velocity and stencil width fixed. Applying this procedure to the coarse state reproduces direct periodic differencing at $t=10$ within $7\times10^{-13}$ in absolute value. The comparison includes interpolation error. The CSV also reports linear interpolation, norm ratios and the real normalized inner product.

| Time | Distribution error, $48\times160$ | Fourth-difference error, $48\times160$ | Fourth-difference error, $96\times160$ | Fourth-difference error, $48\times320$ | Fourth-difference error, $96\times320$ |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.031% | 9.5% | 0.9% | 9.9% | 0.9% |
| 10 | 5.6% | 108% | 46% | 125% | 24% |
| 20 | 51% | 121% | 93% | 174% | 56% |

Entries are relative weighted errors against the undamped $192\times640$ solution, with grid dimensions ordered as field-line cells by parallel velocities. At $t=5$ the undamped coarse fourth difference aligns with the reference (normalized inner product 0.995). Native damping has already reduced its norm to 73% of the reference. At $t=10$ the undamped alignment falls to 0.512, while the damped norm falls to 11% of the reference. At this time doubling field-line resolution alone improves the fourth difference, doubling velocity resolution alone increases its error, and doubling both brings the alignment to 0.970. By $t=40$ the undamped coarse fourth difference has an alignment of only 0.063. This phase-space comparison gives no signed late-field attribution by time window.

A further undamped run at $384\times1280$ checks the reference through $t=20$. The fourth-difference discrepancy between the two finest grids is 0.06% at $t=5$, 4.1% at $t=10$ and 34% at $t=20$. Against the finest run, the coarse errors at those times are 9.6%, 108% and 114%. The sampled early transition is robust to this refinement. The detailed late structure remains resolution dependent.

![Barely passing errors during the zonal transient](results/zonal-passing-transient.png)

[Full comparison](results/zonal-passing-transient.csv) · [Snapshot driver](scripts/zonal_passing_snapshots.py) · [Scoring script](scripts/score_passing_transient.py) · [Snapshots and archive-check logs](/system/user/publicwork/volkmann/issue201-passing-transient)

To regenerate the scores from the saved snapshots, run the following from the repository root in the Gyaradax environment.

```bash
r=investigations/issue-201
python -B "$r/scripts/score_passing_transient.py" /system/user/publicwork/volkmann/issue201-passing-transient "$r/results"
```

### When barely passing damping changes the late potential

We split the barely passing source from the native trajectory into three time intervals. At each RK4 step only the tag for the current interval receives new source. All three tags continue to evolve with the undamped operator through the measurement. The field reported here is the signed normalized potential averaged by trapezoidal integration over $80\le t\le100$.

| Field-line cells × velocities | Source before 5 | Source from 5 to 10 | Source from 10 onward | Barely passing total | Share from 10 onward |
|---|---:|---:|---:|---:|---:|
| 48 × 160 | −0.000072 | −0.000763 | −0.007919 | −0.008754 | 90.5% |
| 48 × 320 | −0.000064 | −0.000605 | −0.005876 | −0.006545 | 89.8% |
| 96 × 160 | −0.000010 | −0.000185 | −0.002954 | −0.003148 | 93.8% |

On the coarse grid the full native-minus-off shift is −0.008793. The source before 5 in the barely passing band accounts for under 1% of that shift. The largest cumulative contribution comes after 10, by which time the coarse undamped fourth difference already has order-one relative error in this band. These intervals differ in duration. The budget assigns the field shift to damping acting on the native trajectory. The fraction of the late contribution attributable specifically to unresolved structure remains unknown.

Across all 801 samples and three grids, the time tags sum to the original barely passing field within $1.7\times10^{-16}$. The complete field budget reconstructs the independent undamped trace within $1.5\times10^{-14}$. [Window means](results/zonal-passing-periods.csv) · [Figure](results/zonal-passing-periods.png) · [Raw traces and logs](/system/user/publicwork/volkmann/issue201-pitch-budget)

To reproduce, add `--passing-reference "$out/pitch.npz"` to the pitch-budget command above and set its output to `"$out/passing-periods.npz"`. Repeat with the grid overrides and suffixes `-s96` and `-v320` on both filenames. Score the three traces with `python -B investigations/issue-201/scripts/score_passing_periods.py "$out" investigations/issue-201/results/zonal-passing-periods.csv`.

### How grid distortion and prior damping change the barely passing source

Let $D_h$ be the native fourth difference including its coefficient on the $48\times160$ grid, $P$ its barely passing output mask, and $I_h$ the cubic sampling of a refined undamped distribution at the five coarse stencil taps. We drove three zero-initialized tags at every active RK stage with

$$
P D_h I_h f_{\rm fine,off},\qquad
P D_h(f_{\rm coarse,off}-I_h f_{\rm fine,off}),\qquad
P D_h(f_{\rm coarse,native}-f_{\rm coarse,off}).
$$

The first term measures the damping the coarse stencil would apply to structure in the reference solution. The second measures the effect of replacing that reference distribution with the coarse undamped one, including sampling error. The third measures the effect of earlier damping on the coarse trajectory. Every tag evolves through $t=100$ under the same coarse undamped operator. The tags use the positive radial Fourier mode, which evolves independently in this linear zonal case. We integrated the native source directly over the selected interval and separately over its complement after $t=10$ to check against the earlier time budget.

Damping during $10\le t<20$ lowers the normalized potential averaged over $80\le t\le100$ by 0.002462. That interval accounts for 31.1% of the earlier post-10 budget. The complementary $20\le t\le100$ source accounts for the remaining −0.005458.

| Undamped reference grid | Refined structure | Coarse-grid distortion | Prior damping | Direct interval total |
|---|---:|---:|---:|---:|
| 192 × 640 | −0.025448 | +0.035985 | −0.012998 | −0.002462 |
| 384 × 1280 | −0.028133 | +0.038670 | −0.012998 | −0.002462 |

Both references give the same physical ordering. Applying the coarse stencil to the refined undamped distribution drives the late field down. Using the coarse undamped distribution reverses that signed field response to +0.010537. Prior damping lowers it again by 0.012998. Refinement moves each of the first two contributions by 0.002685 in opposite directions, a spread larger than the interval's net field change. The overlap in signs establishes the direction on these grids, while the magnitudes remain reference dependent. The remaining −0.005458 has no three-way attribution here.

Across all 801 samples the three terms reconstruct the directly evolved interval tag within $1.6\times10^{-15}$. Adding the complementary tag recovers the archived post-10 trace within $1.5\times10^{-16}$. The refined fields agree with their respective archived potential histories at every sampled time from 10 to 20 within $5.6\times10^{-17}$. [Signed means and checks](results/zonal-passing-attribution.csv) · [Figure](results/zonal-passing-attribution.png) · [Raw traces and logs](/system/user/publicwork/volkmann/issue201-passing-attribution)

Run the driver from the repository root in the Gyaradax environment. Select an available GPU with `CUDA_VISIBLE_DEVICES`. The two integers following the reference grid specify the source interval.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_ENABLE_X64=1 PYTHONPATH=.
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false
base=/system/user/publicwork/volkmann/issue201
r=investigations/issue-201
out="$base-passing-attribution"
mkdir -p "$out"
run_interval() {
    python -B "$r/scripts/zonal_passing_attribution.py" "$1" "$2" "$3" "$4" \
        "$out/s$1-v$2-t$3-$4.npz" "$base-undamped-closure/off-long-True-v$2-s$1.npz" \
        "$base-pitch-budget/passing-periods.npz"
}
run_interval 192 640 10 20
run_interval 384 1280 10 20
python -B "$r/scripts/score_passing_attribution.py" "$out" "$r/results/zonal-passing-attribution"
```

### Why the undamped residual also moves with resolution

With every artificial damping coefficient zero, the benchmark advances ions around a bounce or transit orbit using two fourth-order centered derivatives. Streaming differentiates the perturbed ion distribution along the field at fixed $(v_\parallel,\mu)$. The mirror force differentiates it in $v_\parallel$ at fixed position and $\mu$. Together they transport the distribution along contours of $E=v_\parallel^2+2\mu B$. Their discretization errors have opposite effects on the mean zonal field in this test.

We changed the derivative spacing from $h$ to $2h$ while retaining all grid points, quadrature weights, geometry, launch and the field solve. For the parallel derivative we widened both streaming and the parallel electric-field derivative in the stable control. For the mirror term we changed only its velocity derivative, retaining the zero exterior. The signed contributions below propagate the difference of the two operators on the wider-stencil trajectory through the unmodified narrow-stencil evolution. Each sum reproduces the independently measured field difference to within $10^{-14}$ at all 801 sample times. The chosen pitch band uses the same $|\eta|<0.25$ as the damping study.

| Widened derivative on fixed grid | Usual mean | Wider-stencil mean | Advection source near trapped–passing boundary | Advection source elsewhere | Parallel electric-field source |
|---|---:|---:|---:|---:|---:|
| Along field line, $96\times320$ | 0.070215 | 0.067081 | −0.005398 | +0.002265 | −0.00000038 |
| In parallel velocity, $48\times320$ | 0.066356 | 0.068918 | +0.002848 | −0.000286 | — |

![Signed responses to wider undamped orbit-advection stencils](results/undamped-advection.png)

The first control accounts for 81% of the 0.00386 loss on moving from 96 to 48 actual field-line points at fixed $N_v=320$. Widening only the electric-field derivative changes the mean by less than 0.000001. Widening only the distribution-streaming derivative with the electric-field derivative kept narrow produces an unstable mixed operator and supplies no residual estimate. The source decomposition uses the stable paired run. The second control reproduces 88% of the 0.00292 rise on reducing the actual velocity grid from 320 to 160 at fixed $N_s=48$. In this case the coarse velocity derivative makes the coarse spatial result look closer to theory. The field signal is a signed response, so opposite contributions can cancel. These controls localize the error in the field; they do not measure an individual orbit's bounce frequency.

On the $96\times320$ grid, halving the timestep changes the $[80,100]$ mean by $3.4\times10^{-12}$. Increasing the magnetic-moment quadrature from 24 to 48 nodes changes it by 0.000064. Later windows are more sensitive to velocity quadrature. On this same grid the $[140,160]$ mean is 0.06727 with 24 nodes and 0.07071 with 48. A longer integration alone does not ensure a more accurate plateau. [Grid and source measurements](results/undamped-zonal.csv) · [Tagged evolution](scripts/zonal_orbit_advection_budget.py)

#### Stationary reference on the benchmark geometry

The previous reference 0.070239 uses the circular large-aspect-ratio orbit model. On the circular Miller surface in this run $BR=1.00074122$, $|\nabla r|=1$, and $|C|=25.96747966$, where $C=B D_r/G$ in the code's notation for the radial drift and mirror coefficients. The continuous streaming-plus-mirror operator applied to $Cv_\parallel/B$ equals the radial drift. Thus the orbit phase is $k_r C v_\parallel/B$, and the radial gyroaverage uses the actual local $B$. Substituting these into the constant-potential orbit calculation gives **0.070402**. Allowing an even poloidal potential in both the launch solve and stationary quasineutrality gives **0.070419**. The geometry correction moves the target slightly upward.

For the latter calculation let $P$ denote the drift-phase-weighted transit or bounce average, $R_i=F_M J_0$ the ion field response, $W$ the charge integral and $Q$ the zonal susceptibility. Conservation of the orbit projection gives $(Q+W R_i-W P R_i)\phi_\infty=W P f_0$ for the gyrocentre launch $f_0=R_i$. We solve this projected equation in poloidal cosines and normalize to the launch potential from $Q\phi_0=W f_0$. Increasing the highest cosine from 8 to 12 while raising energy, pitch and angle quadratures from $(64,512,96)$ to $(80,640,128)$ moves the ratio by $2.1\times10^{-8}$. This calculation estimates the continuum stationary response, whereas the simulation measures a finite-time mean. [Miller orbit calculation](scripts/zonal_miller_orbit.py) · [Orbit-average initial-value theory](https://arxiv.org/abs/1505.03000)

On the $(N_s,N_v,N_\mu)=(192,640,48)$ evolution grid, the $[80,100]$ mean is **0.070191**, the $[180,200]$ mean is **0.070384** and the $[80,200]$ mean is **0.070412**, compared with the matched stationary reference **0.070419**. The $(96,320,96)$ grid gives **0.070373** over the same broad window. An independent $(384,1280,24)$ run gives **0.070171** over $[80,100]$. The first broad mean agrees to 0.000007. The spread between grids gives a more conservative indication of accuracy. The independent grids and windows support the orbit-advection diagnosis for the original 0.00388 shortfall.

The lab archive contains the full FP64 traces. Run its launcher from the repository root, supplying the GPU index followed by the benchmark overrides. For example, `bash "$archive/run.sh" 1 --ntheta 96 --nvpar 320 --end 200` generates the usual stencil trace and `--coarse-parallel both` at the default end time generates the spatial control. Use `--ntheta 48 --nvpar 320 --mirror-stride 2` for the velocity control. With the same JAX environment and `PYTHONPATH=.`, `zonal_orbit_advection_budget.py "$archive" stream` and `mirror` replay the two signed budgets. [Raw traces and launcher](/system/user/publicwork/volkmann/issue201-undamped-closure)

### Common-field replay of the late velocity-grid discrepancy

The undamped 320-velocity reference supplied the full poloidal potential at all four stages of each time step. Independent replays used 160, 320, 640 and 1280 parallel velocities, with 24 magnetic moments and the same analytic launch. At both 48 and 96 poloidal cells the 320 replay reproduced its driver exactly in every saved diagnostic. Its normalized potential agreed with the independent archive within $1.2\times10^{-16}$.

For a replay at resolution $h$, let $P_h$ be its projected potential on its own grid and $S_h$ the potential obtained after cubic interpolation onto the 160 velocity nodes and the coarse field solve. Normalize $S_h$ and $P_{160}$ by the coarse launch, and the other $P_h$ by the 320 launch. Write $C$ for the ordinary self-consistent 160-grid trace. The observed difference $C-P_{320}$ splits into sampling $S_h-P_h$, kinetic evolution at fixed field $P_{160}-S_h$, reference refinement $P_h-P_{320}$, and feedback $C-P_{160}$. All terms retain their time dependence and sign. With $h=320$ the refinement term vanishes and the budget closes within $2\times10^{-16}$ against the independent traces.

Over $t=80$–100 the RMS sampling term at 48 poloidal cells is 0.00000010, 0.14353 and 0.15407 using 320, 640 and 1280 velocities respectively. At 96 cells it is 0.00000010, 0.12899 and 0.13743. The two-to-one cell-centered restriction has symmetric weights on each side of the midpoint. Alternating fine-node contributions therefore cancel in the interior. This makes the 320-grid estimate a poor diagnostic of sampling. With the 1280 reference the far-passing band ($\eta\geq1$) accounts for 73% and 88% of the signed projection onto the kinetic term at 48 and 96 cells. The sampling and kinetic terms largely cancel. The observed field RMS is only 0.00753 and 0.00580 respectively. The signed projection of a term $x$ onto a trace $e$ is $\operatorname{Re}\langle e,x\rangle/\langle e,e\rangle$.

One velocity Fourier harmonic predicts the late sampling trace. Across $v_\parallel\in[-4,4]$, harmonic 160 has one period per coarse cell. At every coarse cell center its cosine has the same value, so the coarse average counts this oscillation as charge. We projected the 1280-grid distribution onto that cosine at each output and applied the known transfer factor of the cubic midpoint interpolation. The resulting signed trace has cosine similarity 0.99982 and 0.99984 to the measured sampling term at 48 and 96 poloidal cells. Removing it leaves RMS 0.00297 and 0.00243. The far-passing band accounts for 97.4% and 99.1% of its signed projection. Before feedback, the complete sampling trace has cosine similarity only −0.047 and +0.238 to the self-consistent field discrepancy.

[Window scores](results/zonal-common-field.csv) · [Late traces](results/zonal-common-field.png) · [Stage fields and complex diagnostics](/system/user/publicwork/volkmann/issue201-common-field)

#### Propagating the aliased charge through field feedback

At every RK4 stage the 1280-velocity replay supplies the full poloidal potential $a$ from harmonic 160. For the 160-velocity linear kinetic RHS $K_c(g,\phi)$ and field solve $P_c$, evolve $\dot u=K_c(u,a+P_c u)$ from $u(0)=0$. The predicted excursion is the flux-surface average of $a+P_c u$ divided by the coarse launch potential. This includes the immediate field of the folded charge and the induced response of the ions. All amplitudes, phases and signs come from the stage data.

As a control, replace $a$ by the entire fixed-field defect $P_c g_r-\phi_{320}$, where $g_r$ is the coarse distribution evolved with the prescribed reference field. By linearity, $g_r+u$ then obeys the self-consistent coarse equation with the original launch. Its field can be checked against the independently archived coarse trace.

The control recovers all 801 coarse outputs to a maximum normalized error of $5.7\times10^{-15}$ at 48 poloidal cells and $9.4\times10^{-15}$ at 96 (upper bounds). Over $t=80$–100, feedback increases the isolated harmonic's RMS from 0.1546 to 0.8218 at 48 cells and from 0.1374 to 0.7956 at 96. Those predictions are 109 and 137 times the observed discrepancy. The signed cosine similarities to the observed trace are 0.475 and 0.652. The remaining sources together must supply an opposing response with RMS 0.8183 and 0.7918. Harmonic 160 accounts for the coarse sampling error, but its coupled response alone fails the amplitude test on both grids. This identifies cancellation in the undamped zonal benchmark and leaves the individual contributions to the small surviving field unresolved.

#### Propagating the coarse kinetic-evolution error

Both kinetic replays use the same archived 320-velocity poloidal field at every RK4 stage. Let $c$ and $f$ denote their distributions on 160 and 1280 velocity nodes, $I$ the same cubic restriction used for the sampling test, and $P_f$ the 1280-grid field solve. We evolve one zero-initialized coarse response for each of four potential sources:

| Source | Stage potential |
|---|---|
| Harmonic 160 | $a$ |
| Coarse kinetic evolution at fixed field | $P_c(c-I f)$ |
| Remaining sampling | $P_c I f-P_f f-a$ |
| Reference refinement | $P_f f-\phi_{320}$ |

Their sum is the complete fixed-field defect at every stage. We compare the sum of their propagated complex fields against the independently archived 160-minus-320 trace at all 801 times. Each field uses the coarse launch normalization. The refinement output also includes the change to the fine trace's own launch normalization. The kinetic term includes the small initial interpolation difference between the two analytic launches.

Over $t=80$–100 the coarse kinetic response cancels **99.52%** and **99.50%** of the harmonic-160 response in signed projection at 48 and 96 poloidal cells. The signed cosine similarities between the two terms are −0.999960 and −0.999978. The kinetic term therefore supplies almost all of the opposing response seen in the earlier control.

| Poloidal cells | Harmonic RMS | Kinetic RMS | RMS of their sum | Observed RMS | RMS difference between sum and observed |
|---:|---:|---:|---:|---:|---:|
| 48 | 0.82184 | 0.81796 | 0.00830 | 0.00753 | 0.00196 |
| 96 | 0.79559 | 0.79165 | 0.00659 | 0.00580 | 0.00295 |

The two-term sum tracks the observed waveform with signed cosine similarity 0.974 and 0.894. Remaining sampling and reference refinement together account for 26% and 51% of the observed RMS when measured as the norm of the remaining difference. Including both terms recovers the independent complex field difference to within $2.0\times10^{-14}$ at every output on both grids. These contributions describe the undamped zonal run for this choice of velocity restriction and reference.

[Feedback traces](results/zonal-alias-feedback.png) · [Window scores](results/zonal-alias-feedback.csv)

Run from the repository root in the Gyaradax environment on a free GPU.

```bash
export PYTHONPATH=. JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
r=investigations/issue-201/scripts
d=/system/user/publicwork/volkmann
out="$d/issue201-common-field"
for ns in 48 96; do
    python -B "$r/zonal_common_field.py" "$out" "$ns" 320 drive
    for nv in 160 320 640 1280; do
        python -B "$r/zonal_common_field.py" "$out" "$ns" "$nv" replay
    done
    python -B "$r/zonal_alias_feedback.py" "$out" "$ns"
done
python -B "$r/score_zonal_common_field.py" "$out" "$d/issue201-zonal.6h7vn5IK" \
    "$d/issue201-undamped-closure" investigations/issue-201/results/zonal-common-field.csv
python -B "$r/score_zonal_alias_feedback.py" "$out" "$d/issue201-zonal.6h7vn5IK" \
    "$d/issue201-undamped-closure" investigations/issue-201/results/zonal-alias-feedback.csv
```

### Stationary distribution test of streaming and mirror force

On the same Miller surface, a smooth function of $E=v_\parallel^2+2\mu B$ and $\mu$ is stationary under the continuum streaming-plus-mirror operator. We placed each probe in the $k_x=k_y=0$ Fourier mode, held the fields at zero, and called the production FP64 JAX linear RHS with damping off. This isolates orbit advection. The self-consistent zonal measurements alongside it use the original finite radial wavenumber and launch. All comparisons here use 24 magnetic-moment nodes.

The thermal probe is $T(E)=\exp[-E-E/(12-E)]$ for $E<12$, and zero otherwise. The smooth energy cutoff puts the support inside the parallel-velocity grid. The second probe is $T(E)[1+0.5\tanh((E-2\mu B_{\max})/0.05)]$. Its transition width is fixed in code energy units across grids. This tests a resolved or under-resolved gradient across the boundary with an exactly stationary continuum solution. The width and amplitude are diagnostic choices. The two profiles are independent of the evolved zonal distribution.

For each pitch band, the initial defect is $\|L_h F\|/\|F\|$ and the accumulated change is $\|F_h(8)-F\|/\|F\|$. Both use the same phase-space quadrature ($2B$ times the flux-surface, magnetic-moment and parallel-velocity weights) restricted to that band. The CSV also records each band's fraction of the full squared initial defect. The barely trapped and barely passing bands use $-0.25\le\eta<0$ and $0\le\eta<0.25$, respectively. Applying the RHS to $v_\parallel$ recovers the mirror acceleration to rounding accuracy on all interior stencil rows. Halving the time step on the $48\times160$ transition probe changes its $t=8$ error field by only $1.2\times10^{-7}$ relative to the error norm.

On the $48\times160$ grid, the thermal probe changes by only $2.27\times10^{-7}$ in the global relative norm at $t=8$. Adding the transition increases this to 0.00261. Its barely trapped and barely passing errors are 0.00671 and 0.00624. Those two bands contain 82.6% of the squared initial defect, compared with 1.8% for the thermal control. On $192\times640$, the transition errors in the same bands fall to 0.0000809 and 0.000101. The localization depends on the distribution supplied to the operator.

The single-axis refinements distinguish the diagnostics. At 48 field-line cells, doubling the velocity resolution cuts the global transition error from 0.00261 to 0.000274 while the zonal mean moves from 0.06927 to 0.06636, farther below the stationary 0.070419. At 320 velocities, doubling the field-line resolution brings the zonal mean to 0.070215 while the transition error increases slightly to 0.000325. Accurate advection of a sharp stationary profile and accurate finite-wavelength field response are distinct numerical checks. The pitch-resolved source budget above supplies the signed link to the zonal field. The manufactured probes measure errors in the distribution itself.

![Orbit-invariant drift and the zonal residual on the same grids](results/zonal-orbit-invariant.png)

Reproduce from the repository root with the Gyaradax environment. The script runs both probes at five resolutions and reads the saved zonal means for the figure. [Invariant measurements](results/zonal-orbit-invariant.csv) · [Test driver](scripts/zonal_orbit_invariant.py)

```bash
PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false python -B \
  investigations/issue-201/scripts/zonal_orbit_invariant.py \
  investigations/issue-201/results/zonal-orbit-invariant.csv \
  --figure investigations/issue-201/results/zonal-orbit-invariant.png
```

### Fixed-grid orbit fitting and coupled energy balance

We tested local fitting on the undamped $48\times160\times24$ Miller grid. For each interior node we used the four axial neighbors in each coordinate, the four nearest diagonals and the center. The weights minimize the Euclidean change from the fourth-order streaming-plus-mirror row subject to seven conditions. Five require zero tendency on $F_M E^j$, $j=0,\ldots,4$, independently at each magnetic moment. Two prescribe the continuum tendency on $v_\parallel$ and on $F_M(s-s_i)$ using the unwrapped local coordinate about the central node. The zero-exterior derivative supplies the outer velocity rows. The thermal-cutoff and trapped–passing transition probes are independent of these fits. The local construction follows the use of exact solutions in [Tsukerman's electromagnetic difference schemes](https://arxiv.org/abs/0906.1388).

The energy check uses $x=\sqrt{w/F_M}f$, where $w$ contains the magnetic field and the three integration weights. A common constant in $w$ cancels in normalized quantities. In these coordinates the free-energy conjugate is $h=x+\sqrt{w F_M}J_0\phi(x)$ and the energy is proportional to $x^*h$. Applying the real orbit matrix $A$ and the imaginary diagonal radial drift to the same $h$ gives zero semidiscrete energy work when $A^T=-A$. We tested the raw fitted rows, their local skew part $(A-A^T)/2$, and a skew correction of rank at most 12 per magnetic moment that restores the five prescribed null vectors and the interior velocity derivative. The rank correction couples the full velocity–position plane at fixed $\mu$. Its target acceleration at the outermost velocity nodes is adjusted to satisfy skew compatibility. The same completion applied directly to the centered derivatives isolates the effect of local fitting. The sixth-order controls extend the axial stencil by one neighbor on each side. All use the same gyroaverage, launch, quadrature and field equation. The positive radial Fourier mode evolves independently on this linear deck. Its fourth-order RHS was checked against the production JAX RHS on a complex test vector, and its entire potential trace reproduced the archived run to within $2.3\times10^{-12}$.

| Orbit operator | Held-out relative change at $t=8$ | Mean potential, $[80,100]$ | RMS potential difference, $[40,100]$ |
|---|---:|---:|---:|
| Production fourth order | 0.002614 | 0.069272 | 0.0044953 |
| Local fit | 0.002717 | Stopped at $t=25$ | — |
| Local fit, skew part only | 0.084151 | 0.011811 | 0.0798239 |
| Local fit, skew part with restored moments | 0.030001 | 0.069087 | 0.0046094 |
| Fourth order, skew part with restored moments, no local fit | 0.002590 | 0.069271 | 0.0044945 |
| Sixth order, production field coupling | 0.001586 | 0.071208 | 0.0045952 |
| Sixth order, skew part with restored moments, no local fit | 0.001569 | 0.071213 | 0.0045951 |
| Sixth order, local fit, skew part with restored moments | 0.008090 | 0.071094 | 0.0045246 |

All rows use RK4 with $\Delta t=0.00625$ for the coupled run. The RMS compares all 481 complex samples against the $192\times640\times48$ trace at identical times. An independent $384\times1280\times24$ trace gives the same direction of change for each completed variant relative to production. The two references differ by 0.000186 RMS from each other. The nominal improvement of 0.00000085 in the fourth-order control without local fitting is small on this scale. The CSV includes all six additional runs at $\Delta t=0.0125$, both reference comparisons, and the individual $[40,60]$, $[60,80]$ and $[80,100]$ means. The finer primary reference gives 0.069295, 0.071832 and 0.070191 in these windows. The stationary calculation gives 0.070419 in the infinite-time limit.

The raw local fit reduces the independent barely trapped and barely passing errors to 0.00525 and 0.00520 from 0.00671 and 0.00624. The all-particle error increases. Its coupled free energy exceeds $10^{14}$ times the launch value by $t=25$ at both time steps, even though the potential amplitude there is only 0.174. The centered control with the same conjugate-field coupling completes $t=100$ and gives an RMS difference of 0.0044952. Taking the skew part alone restores energy balance but destroys the fitted stationary and mirror identities. Restoring those identities as well gives a stable trajectory, a held-out distribution error of 3.00%, and mixed changes across windows. Its first two potential means are closer to the refined trace, and its last mean and full-trace RMS are farther away. Halving the time step moves its potential by at most $3.4\times10^{-8}$ and reduces the maximum relative energy change from $1.85\times10^{-8}$ to $5.8\times10^{-10}$. This experiment rejects the tested five-function local fit as a fixed-grid accuracy remedy for this zonal case.

![Orbit and field errors of fixed-grid candidates](results/zonal-fitted-orbit.png)

[All measurements](results/zonal-fitted-orbit.csv) · [Experiment driver](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/zonal_fitted_orbit.py) · [Scoring and figure](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/score_fitted_orbit.py) · [Complex traces and energy histories](/system/user/publicwork/volkmann/issue201-fitted-orbit)

Reproduce the main comparison from the repository root with the Gyaradax environment. `out` stores the trial traces and `ref` contains the two archived refined traces.

```bash
out=/system/user/publicwork/volkmann/issue201-fitted-orbit
ref=/system/user/publicwork/volkmann/issue201-undamped-closure
export PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1
for model in production conjugate local paired completed unfitted sixth-production sixth-completed sixth-unfitted; do
  python -B investigations/issue-201/scripts/zonal_fitted_orbit.py "$out" "$model" --dt .00625
done
for model in local paired completed unfitted sixth-completed sixth-unfitted; do
  python -B investigations/issue-201/scripts/zonal_fitted_orbit.py "$out" "$model" --dt .0125
done
python -B investigations/issue-201/scripts/score_fitted_orbit.py "$out" "$ref" investigations/issue-201/results
```

### Matched-rate test of orbit-face damping

On the same $48\times160\times24$ Miller grid we measured instantaneous, field-free work on the held-out stationary transition profile $F$ above and on $(-1)^j\operatorname{sgn}(v_\parallel)F$, where $j$ indexes the periodic field-line cells. The latter flips sign along successive cells and across a reflected pair. The reported rate is $-f^T M D f/(f^T M f)$ with $M$ the phase-space quadrature divided by the Maxwellian. Native $D$ is the difference of the production FP64 RHS with parallel damping on and off at zero field and zero wavenumber. An independent periodic fourth-difference calculation agrees on both probes.

For each adjacent pair of field-line nodes we approximate $B$ as linear between them. For a velocity sample at the higher-field node, we reconstruct the lower-field trace at equal $E,\mu$ on the same velocity-sign branch and trapped/passing class. We interpolate in parallel speed with up to four nodes and use one-sided extrapolation where that class does not bracket the target. We omit targets above the velocity grid, outside the support of both probes. For energies that turn inside the interval we compare the two reflected legs at the lower-field node. Each jump row is weighted by the square root of the local $M\kappa$, with $\kappa$ the native fourth-difference coefficient. For the resulting matrix $J$ the candidate tendency is $-aM^{-1}J^T Jf$. We verified the work against $a\|Jf\|^2$ on both probes.

Matching the alternating rate of 18.076 requires $a=3.95817$. At that strength the stationary loss rises from $1.5112\times10^{-5}$ with native damping to $3.8598\times10^{-5}$ with the orbit penalty. The relative tendency norm also rises, from 0.002172 to 0.07357. Extrapolated rows account for 96.33% of the orbit penalty's stationary work and 2.92% of its alternating work. Reflected pairs give zero stationary work to rounding precision on this velocity-even probe. This reconstruction fails the fixed-grid selectivity test. The result identifies the one-sided trace as the main source of its measured stationary loss. Coupled zonal accuracy and unstable-deck stability were outside this test.

#### Bracketed energies and coverage at the trapped–passing boundary

We selected the subset of the original comparison energies sampled exactly at the higher-field node and bracketed by same-class, same-sign samples at the lower-field node. We kept each reflected pair and used the original interpolation and row weights. Matching the same alternating rate (18.076) requires a multiplier of 4.07733. The bracketed penalty gives a stationary loss of $1.4601\times10^{-6}$, 9.66% of native damping. Its relative stationary tendency norm is 0.002563, 18.0% above native damping.

Coverage counts eligible through-going face samples from the original test. Each sample is counted at its higher-field anchor, so a velocity node can appear on two faces. The weighted column uses $M F^2$ at those anchors. For the last two columns we applied the calibrated operators to the alternating probe multiplied by the indicator of each pitch band. These rates include the response to the sharp band edges and include reflected pairs.

| Pitch band | Retained crossing samples | Retained probe weight | Native band-probe rate | Bracketed band-probe rate |
|---|---:|---:|---:|---:|
| Barely trapped, $-0.25\le\eta<0$ | 8,606 / 9,938 (86.6%) | 33.0% | 15.536 | 7.386 |
| Barely passing, $0\le\eta<0.25$ | 9,048 / 10,152 (89.1%) | 81.7% | 15.508 | 13.738 |

Across all pitches, 98.64% of the original crossing rows survive. The missing rows carry disproportionate weight on the barely trapped side. Matching the full alternating probe therefore leaves the barely trapped alternating probe with only 47.5% of its native damping. The bracketed construction improves stationary work, with incomplete coverage of the transition. A stability conclusion requires a test on the perturbation that grows in the unstable deck.

[Measurements](results/zonal-face-penalty.csv) · [Coverage](results/zonal-face-coverage.csv) · [Experiment driver](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/zonal_face_penalty.py)

```bash
JAX_ENABLE_X64=True JAX_PLATFORMS=cpu PYTHONPATH=. python -B \
  investigations/issue-201/scripts/zonal_face_penalty.py \
  investigations/issue-201/results/zonal-face-penalty.csv \
  investigations/issue-201/results/zonal-face-coverage.csv
```

### GAM frequency and damping

| $q=2.5$, $k_r\rho_i=0.055$, $\epsilon=0.05$ | Frequency | Growth rate |
|---|---:|---:|
| Sugama–Watanabe | 1.75637 | −0.009449 |
| Native Gyaradax, fine | 1.76116 | −0.010973 |
| Corrected Gyaradax, fine | 1.76117 | −0.010941 |
| CGYRO, fine | 1.76119 | −0.010917 |
| GKW | 1.76137 | −0.010917 |

Corrected Gyaradax and CGYRO agree within 0.002% in frequency and 0.23% in damping on the first window. Corrected damping is 15.8% stronger than the analytical pole, and the frequency is 0.27% high. The second fit window gives −0.011076 for corrected Gyaradax and −0.011281 for CGYRO, a 1.8% difference.

The fits use a constant plus a damped sinusoid in the signed potential on $[8,40]$ and $[12,50]$. The first two oscillations are excluded. The common finite-parameter discrepancy in the damping rate bounds what this asymptotic reference establishes about each code.

### Elongated surface

At the same $q=1.3$, $\epsilon=0.05$ and $k_r\rho_i=0.025$, increasing elongation from 1 to 1.6 changes the ratio of classical to neoclassical polarization. For an unshifted, untilted surface with zero triangularity, the long-wavelength result is $[1+S q^2/\sqrt{\epsilon}]^{-1}$, with

$$S=\frac{3.27+\sqrt{\epsilon}+0.722\epsilon+(0.692\kappa^2-0.722)\epsilon/q^2}{1+\kappa^2}.$$

The prediction rises from **0.06976** on the circular surface to **0.11683** at elongation 1.6. On the elongated surface the late mean is **0.11882** in CGYRO, **0.12237** in GKW, **0.10224** in native Gyaradax, **0.10215** in corrected Gyaradax and **0.11684** with Gyaradax parallel damping off. Every solver configuration captures the increase with elongation. Unit-strength Gyaradax damping leaves the absolute level 12.6% below the shaped prediction. The agreement of the last digits in the damping-off run is window dependent. Its preceding 20-unit mean was 0.11717.

The shaped prediction is a long-wavelength expansion. The finite-$k_r$ circular orbit integral used above assumes a circular orbit geometry. [Xiao & Catto](https://doi.org/10.1063/1.2266892) · [Xiao, Catto & Dorland, Eqs. 22–23](https://dspace.mit.edu/entities/publication/996a3852-ad4d-47d9-b01c-c448eba5f1d4) · [GKW, GENE and GS2 shaped benchmark](https://scientific-publications.ukaea.uk/papers/linear-multispecies-gyrokinetic-flux-tube-benchmarks-in-shaped-tokamak-plasmas/)

## Finite-gyroradius ion-acoustic initial value problem

Launch $g(0)=F_M e^{i k_\parallel z}$ in a uniform electrostatic plasma with Boltzmann electrons, $k_\parallel v_{thi}=1$ and no gradients. CGYRO uses a radial harmonic in the straight-field limit and Gyaradax a perpendicular Fourier harmonic in the Cartesian slab. The gyrokinetic response is invariant under that perpendicular rotation. For $b=(k_\perp\rho_i)^2/2$, let $G=e^{-b}I_0(b)$ and $u(t)=\phi_k(t)/\phi_k(0)$. Integrating the characteristics of $\partial_t g=-iv_\parallel(g+J_0F_M\phi)$ over a Maxwellian gives

$$
u(t)=H(t)+\frac{G}{2-G}\int_0^t H'(t-s)u(s)\,ds,\qquad H(t)=e^{-t^2/4}.
$$

The Gyaradax launch potential is $e^{-b/2}/(2-G)$ in its unit-amplitude convention. CGYRO is normalized by an independent $10^{-7}$-step restart. We evaluate the scalar integral by a trapezoid rule with spacing 0.0005. Halving the spacing from 0.001 changes the solution by less than $9\times10^{-9}$. The error is the largest absolute complex potential difference across 100 samples through $t=10$, expressed as a fraction of the launch amplitude. This tests early polarization, zero crossings, and the damped tail together.

| $k_\perp\rho_i$ | Parallel cells | Damping off | Native Gyaradax | Corrected Gyaradax | CGYRO |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 32 | $4.74\times10^{-5}$ | 0.0013044 | 0.0008878 | $2.85\times10^{-6}$ |
| 0.5 | 64 | $2.97\times10^{-6}$ | 0.0001660 | 0.0001115 | $8.17\times10^{-8}$ |
| 1.0 | 32 | $4.35\times10^{-5}$ | 0.0014581 | 0.0009039 | $2.85\times10^{-6}$ |
| 1.0 | 64 | $2.73\times10^{-6}$ | 0.0001853 | 0.0001153 | $8.29\times10^{-8}$ |

The correction reduces the maximum potential error by 33–38% on the fine grid. Turning off artificial damping reduces it further. CGYRO gives the smallest error on each grid. Its refinement also doubles the energy and pitch resolutions, so these two CGYRO points alone do not measure a spatial convergence order.

[All acoustic errors and times of maximum error](results/acoustic-transient.csv) · [Independent scorers](scripts/crosscode_initial_value_score.py)

## Collisional relaxation of zonal flows

CGYRO Fig. 10(b) adds ion and electron Lorentz scattering. A comparison with Hinton–Rosenbluth would require the banana-regime ordering, the collision-frequency conversion for the chosen ion species, and observation past the collisionless plateau. The paper’s Fig. 10(b) curves are a code-to-code reference. Its Fig. 10(a) curve supplies the collisionless analytical comparison used above. [CGYRO §4.3](https://doi.org/10.1016/j.jcp.2016.07.039) · [Xiao, Catto & Dorland](https://dspace.mit.edu/entities/publication/996a3852-ad4d-47d9-b01c-c448eba5f1d4)

## Reproduction

Gyaradax toroidal base and fine grids use $(N_\theta,N_{v_\parallel},N_\mu)=(32,96,16)$ and $(48,160,24)$ with RK4 steps 0.0125 and 0.00625. The single-axis controls vary only $N_\theta$ or $N_{v_\parallel}$. CGYRO uses $(N_\theta,N_\xi,N_E)=(48,48,20)$ and $(64,80,32)$ and 0.0125 in the common time units. GKW uses $(48,96,16)$, step 0.0125, four MPI ranks, and its own velocity quadrature.

The Gyaradax checkout is `a617918` with the investigation drivers listed here. GKW is `d3c02d8a` and CGYRO is `1df9cdce` (LAB_GPU). The electrostatic zonal correction was implemented for this benchmark. The electromagnetic runs use the previously selected periodic square and inverse charge weight. The script retrieves the deck writers, orbit integrals and GAM dispersion routine from validation commit `8232d5d1` in the same Git repository. The archive contains the per-run inputs, GKW and CGYRO diagnostics, normalized traces, and shared helper sources. The `zonal-verified` subdirectory contains the scored corrected toroidal runs. [Raw lab archive](/system/user/publicwork/volkmann/issue201-zonal.6h7vn5IK) · [Run script with grid sizes, timestep and launches](scripts/run_crosscode_initial_values.sh)

From the repository root, pass a fresh archive directory and an available GPU index. The scores can also be regenerated from the completed archive on CPU.

```bash
bash investigations/issue-201/scripts/run_crosscode_initial_values.sh /path/to/new/archive GPU_INDEX

d=/system/user/publicwork/volkmann/issue201-zonal.6h7vn5IK
r=investigations/issue-201
export PYTHONPATH="$d/validation/scripts/validation" OPENBLAS_NUM_THREADS=1
/system/apps/userenv/volkmann/gyaradax_env/bin/python -B "$r/scripts/crosscode_initial_value_score.py" "$d" "$r/results"
```

## Conservation of the orbit moment that carries the zonal field

On the circular Miller benchmark, form the ion response to a uniform poloidal potential, $R=F_M J_0$, and its collisionless orbit projection $b=P R$. The stationary field calculation above already uses this projection. Here we evaluate it at every point of the **original evolution grid**. At a given energy and magnetic moment, with $\chi=k_r C v_\parallel/B$, the value is

$$
 b=F_M e^{i\chi}\overline{J_0 e^{-i\chi}}.
$$

The overbar is a time average on a transit or bounce orbit. Passing ions retain their velocity-sign branch. Trapped ions sample both legs. The matrix of the discrete kinetic inner product is $M$, the phase-space quadrature divided by $F_M$. In the collisionless continuum limit the streaming, mirror and radial-drift generator annihilates $b$ and is skew in this inner product. Thus $b^* M f$ is conserved during the self-consistent evolution. This gives a prediction for every initial distribution on the surface. The treatment here assumes the circular Miller field and the radial drift primitive verified in the stationary reference. [Orbit-average theory](https://arxiv.org/abs/1505.03000) · [Evaluation on the evolution grid](scripts/zonal_orbit_moment.py)

Let $H f=f+R\phi(f)$ with the original zonal field solve. Then $s=H^{-1}b$ represents a stationary physical distribution and $a(f)=b^* M f/(b^* M s)$ its amplitude in the free-energy inner product. We measured the normalized moment and the potential of $s\,a(f)$ throughout the original time integrations. Over $80\le t\le100$, the normalized moment is 0.98033 without damping and 0.86074 with the corrected unit-strength damping. The potential assigned to this moment changes by **−0.008346** of the **−0.008853** measured difference. The complement accounts for −0.000507. This 94.3% is a decomposition of the measured field on this grid. The earlier pitch tags localized the native damping source in the barely passing band. Their percentages answer a different question.

For a controlled intervention, define $C f=f-s\,a(f)$. If $A$ is the complete benchmark generator, evolve $\dot f=C A C f$ at all four RK stages. The input projection makes $s$ stationary and the output projection enforces conservation of $b^* M f$. Since $C$ is an orthogonal projector in the free-energy inner product, the projected, charge-weighted negative-square damping has the same work identity evaluated on $C f$. The generator still evolves the complementary distribution and uses the original quasineutrality solve. All coefficients come from the surface, wavenumber and discrete quadratures. The stationary reference value and time traces are used only for scoring. [Evolution driver](scripts/zonal_reference.py) · [Reference calculation](scripts/zonal_miller_orbit.py)

| Projection on the 48 × 160 × 24 grid | Mean field, 80–100 | RMS field error, 40–100 |
|---|---:|---:|
| Existing corrected unit damping | 0.060419 | 0.008476 |
| Damping term alone, both sides | 0.041865 | 0.023650 |
| Undamped generator alone, both sides, plus original corrected damping | 0.036200 | 0.029041 |
| Full generator, input alone | 0.070233 | 0.001362 |
| Full generator, output alone | 0.070245 | 0.001348 |
| Full generator, both sides | 0.069831 | 0.001606 |
| Damping off, original generator | 0.069272 | 0.004495 |

The RMS uses the 481 complex samples from 40 to 100 and the independent undamped 192 × 640 × 48 run. Its mean over 80–100 is 0.070191. The matched infinite-time value is 0.070419. Altering either term alone makes both field measures worse. Either one-sided intervention on the complete equation improves the field. The output-only control conserves the moment, but allows motion from the stationary state. The input-only control makes that state stationary, but its moment moves by up to 3.9% in the density-launch run. The two-sided trial enforces both identities and conserves the moment within $2.0\times10^{-15}$. The one-sided controls have slightly smaller RMS on this window. These results identify a defect in the coupled discrete evolution without determining how much of the original barely passing fine structure was resolved.

Over 80–200 the two-sided mean is 0.069456 on the original grid and 0.070462 when only parallel velocities are doubled, against the independently refined undamped 0.070412. Halving the time step moves the original-grid field by at most $2.1\times10^{-9}$ through time 100. Increasing the orbit quadrature from 96 to 192 nodes moves it by less than $2.8\times10^{-14}$. On the full, barely trapped and barely passing alternating probes from the face-penalty study, the projected damping work divided by the original corrected damping work is 1.000000 at the precision shown. On this even circular surface each of those alternating probes is odd under field-line reflection and has zero overlap with the protected moment. This checks that the implementation retains their damping. Grid-scale perturbations with different symmetry can overlap the protected direction. The projection preserves one member of the stationary orbit family. Accuracy on general perturbations or on shaped surfaces would require further evidence.

![Late zonal potential and the orbit moment on the original grid](results/zonal-orbit-moment.png)

The held-out launch adds $i v_\parallel F_M J_0$ to the positive radial mode and its conjugate to the negative mode. It leaves the launch charge unchanged. Subtraction of the two density-containing traces isolates the field of the flow perturbation alone. For that much smaller signal, the late waveform RMS error falls from $6.95\times10^{-6}$ to $3.74\times10^{-6}$ against independent paired undamped runs at 192 × 640 × 48. With the flow included, the 80–100 potential mean is 0.069444 versus the independently integrated stationary value 0.070030.

At ten times the radial wavenumber, the mean rises from 0.08471 to 0.09449. The matched stationary value is 0.09557. The 40–100 waveform RMS changes only from 0.03073 to 0.03000 against the 96 × 320 × 48 undamped trace. At $q=1.5$, $\epsilon=0.033$, the short-window mean rises from 0.04321 to 0.04891 against a refined **finite-time** mean of 0.04948. Its two-sided 80–200 mean is 0.04516, compared with the matched stationary value 0.04495. The broad window matters on this more oscillatory deck. [All scores](results/zonal-orbit-moment.csv) · [Raw traces and quadrature refinements](/system/user/publicwork/volkmann/issue201-orbit-moment)

The circular trial runs through the production JAX field and undamped kinetic operators inside the investigation driver. Run from the repository root with the FP64 Gyaradax environment. For example, the following commands reproduce the two-sided evolution, its unmodified control, and the independent stationary level. The archive also contains the two one-sided controls, the term-by-term controls, time-step and velocity refinements, the flow launch and the other circular surfaces.

```bash
export PYTHONPATH=. JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1
d=investigations/issue-201/scripts
a=/system/user/publicwork/volkmann/issue201-orbit-moment
python "/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/zonal_reference.py" corrected long "$a" --fine --orbit-control full  # removed mode, archived driver
python "$d/zonal_reference.py" corrected long "$a" --fine --orbit-control observe
python "$d/zonal_miller_orbit.py" --energy 80 --pitch 640 --angle 128 --harmonics 12
python "$d/score_zonal_orbit_moment.py" "$a" /system/user/publicwork/volkmann/issue201-undamped-closure \
    /system/user/publicwork/volkmann/issue201-zonal.6h7vn5IK investigations/issue-201/results
```

## Evolution on a bounce and transit grid

The CPU prototype evolves the circular Miller long-wavelength density launch at one radial wavenumber. Each passing direction has a periodic transit grid. Each trapped grid traverses both legs of a bounce. The pitch quadrature splits at the separatrix and clusters interior Gauss nodes at both ends of each interval with a sine-squared map. The code integrates travel time on half a transit or a quarter bounce and inverts the cumulative integral to sample uniformly in time. The physical frequency scale comes from the same Miller geometry as the Cartesian benchmark. The field includes poloidal sines and cosines throughout the transient. [Orbit-grid solver](scripts/zonal_orbit_grid.py)

The evolved coordinates are the unitary orbit Fourier coefficients of the distribution divided by the Maxwellian, multiplied by the square root of the phase-space probability weight and by the inverse drift phase. In these coordinates the kinetic operator is diagonal. Its zero harmonic vanishes on each orbit, and its real part is strictly negative for every other harmonic at positive damping. Field deposition is the conjugate transpose of field evaluation in these coordinates. Implicit midpoint eliminates the kinetic unknowns into a poloidal field solve at each step. The prescribed damping strength for the comparisons below is 0.1.

| Energy nodes (Laguerre) | Pitch nodes per interval | Time nodes per orbit | Highest poloidal harmonic | Predicted stationary field / launch |
|---:|---:|---:|---:|---:|
| 4 | 4 | 8 | 2 | 0.0689054972 |
| 8 | 12 | 16 | 3 | 0.0704133433 |
| 12 | 16 | 32 | 4 | 0.0704192750 |
| 20 | 28 | 64 | 6 | 0.0704192160 |

The independent Miller integration gives 0.0704191325 and 0.0704191629 at 640 and 1280 pitch nodes respectively (80 energy nodes, 128 angle nodes, 12 cosine harmonics). In a time integration of the second orbit grid to 40,000 with step 0.5, the maximum absolute field error relative to its own prediction over the last 100 time units was 0.00000012. Every zero harmonic retained its initial value exactly. Free energy decreased at every sampled step. With damping zero, the same grid at step 0.125 conserved normalized energy to roundoff through time 100. A separate small-grid dense midpoint solve reproduced the first normalized field step to within $8\times10^{-16}$.

For the physical transient we compare at common output times spaced by 0.125 with the archived undamped Gyaradax run on the $192\times640\times48$ grid. The orbit runs below share 28 pitch nodes per interval, 32 nodes per orbit, poloidal harmonics through order four, and step 0.0625. Uniform speed uses a midpoint rule up to seven thermal speeds with Maxwellian weights. At fixed pitch the transit frequency is proportional to speed, so this refinement directly changes the spacing of the frequencies contributing to phase mixing.

| Energy quadrature | Field RMS error, 0–20 | Field RMS error, 80–100 | Mean field, 80–100 |
|---|---:|---:|---:|
| 12 Laguerre | 0.026825 | 0.119297 | 0.071545 |
| 48 Laguerre | 0.009225 | 0.061537 | 0.068292 |
| 48 uniform speed | 0.009229 | 0.063750 | 0.070090 |
| 96 uniform speed | 0.009229 | 0.002217 | 0.070315 |
| 192 uniform speed | 0.009229 | 0.001881 | 0.070296 |

The reference mean over 80–100 is 0.070208. At 48 uniform speed nodes, the mean is close even though the pointwise waveform has a large error. Doubling to 96 nodes reduces the late RMS error by a factor of 29. A further doubling produces a smaller improvement. The early-time error stays at 0.009229 under both refinements. These comparisons show which portion of the transient responds to speed refinement. They leave the source of the remaining error open. The nonzonal 3559 restart below uses its own geometry, field equations and boundaries.

![Orbit-grid and archived zonal potential in the early and late windows](results/zonal-orbit-grid.png)

[Common-time field samples](results/zonal-orbit-grid.csv) · [Archived Gyaradax trace](/system/user/publicwork/volkmann/issue201-undamped-closure/off-long-True-v640-s192-m48-t200.npz)

From the repository root in the Gyaradax environment, run the stationary refinement, the coarse asymptotic check, and one finite-time comparison with the following commands. The trace columns give time, the real flux-surface-averaged potential divided by the launch value, and free energy divided by its launch value.

```bash
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONPATH=.
s=investigations/issue-201/scripts/zonal_orbit_grid.py
python "$s" --energy 20 --pitch 28 --nodes 64 --modes 6 --steps 0
python "$s" --dt .5 --steps 80000 --trace /tmp/orbit-asymptote.csv
python "$s" --energy-rule speed --energy 192 --pitch 28 --nodes 32 --modes 4 \
    --dt .0625 --steps 1600 --trace /tmp/orbit-speed192.csv
```

## Electromagnetic restart with orbit-aligned damping on 3559

We restarted the step-8000 fast-mode checkpoint on the original 96 spatial cells. Both kinetic species, potential, parallel vector potential, physical drive and four native end rows are retained. The centered rows use the same orbit-aligned curvature in four runs. One pair applies it to the physical distribution $f$, as in the previous 3559 correction. The other applies it to $h=f+u\phi$, with $u=(Z/T)F_M J_0$, following the field coupling in the circular orbit-grid evolution. Each pair switches the inverse charge weight on and off after evaluating the raw damping. [Driver](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/orbit_damping_3559.py) · [Original checkpoint controls](e1-weak-polarization.md#restart-from-the-original-3559-fast-mode)

**Construction on the open chain.** The Cartesian checkpoint retains its original field deposition and velocity grid. At each species, magnetic moment and interior phase-space sample, trace the deck's streaming and mirror characteristic forward and backward for equal times $\tau=1/\max(|U|/\Delta s,|V|/\Delta v_\parallel)$. Along each ray integrate the actual drift phase $\int\boldsymbol k\cdot\boldsymbol v_d\,dt$. Eight midpoint substeps resolve the local ray. Bilinear interpolation evaluates the distribution divided by $F_M$ at each endpoint. Multiplying each endpoint by its phase factor and subtracting twice the central value defines the curvature $B$. Rays crossing the spatial or velocity domain boundary are omitted from this square. There is no periodic wrap at a chain end. This is a local characteristic discretization of the orbit damping. Interpolation on the Cartesian grid does not provide the exact conserved orbit means of the periodic zonal grid.

Writing $M$ for the kinetic free-energy mass and $\kappa$ for the original deck's parallel damping coefficient, the square acting on $x=f$ or $h$ is
$$
D(x)=-(MF_M)^{-1} B^* (M F_M^2\kappa) B (x/F_M).
$$
A straight orbit recovers the shifted second-difference symbol $2\cos(k\Delta s-\omega_d\tau)-2$ for positive streaming speed. The driver checks this symbol at zero, intermediate and alternating orbit phase, and checks the negative-square work on a complex broadband state. The spatial end-row replacement limits this sign identity to the underlying square. The actual work measurements below include the native ends.

| Damping input | Charge output weighting | Electric work at switch / twice energy | Late growth | Late frequency | Last time |
|---|---|---:|---:|---:|---:|
| Native parallel stencil on $f$ | Off | +2.63886 | +2.60704 | −56.61310 | 16 |
| Previous centered square on $f$ | On | +0.00582 | +0.07560 | −0.48991 | 128 |
| Orbit curvature on $f$ | Off | +1.65307 | +4.52993 | −49.66143 | 16 |
| Orbit curvature on $f$ | On | +0.00345 | +0.06329 | −0.49015 | 256 |
| Orbit curvature on $h$ | Off | −48616.37 | +0.07657 | −0.5001 | 128 |
| Orbit curvature on $h$ | On | −97.68925 | +0.07866 | −0.51710 | 256 |

With $f$ as input, the orbit curvature still breaks charge cancellation on the fast checkpoint. Applying the charge correction cuts the artificial electric work by a factor of 480. The weighted restart selects a slow mode whose growth is 16.3% below the previous centered-square result. The unweighted restart selects a fast runaway. Its changed frequency leaves the precise eigenbranch connection to the native mode open. [Restart histories and mode residuals](results/3559-orbit-restarts.csv) · [Kinetic, electric and total work](results/3559-orbit-work.csv)

With $h$ as input, the field response itself enters the square. For the unweighted square its work pairs $h$ with $D(h)$, which is negative semidefinite before the native end rows are restored. On the actual checkpoint the potential norm falls to 0.207% of its initial value by $t=0.1$. A slow growing mode survives. Its 96–128 norm growth is +0.07656 with the two larger timesteps. The fast runaway is suppressed in both $h$ runs. This demonstrates a way of suppressing it without a separate charge-output factor on this restart. The strength of the early electric damping calls for a resolved-wave comparison before treating unweighted $D(h)$ as a replacement in the general solver.

![Potential norm in the early and late parts of the 3559 restart](results/3559-orbit-restarts.png)

The $f$ runs and the weighted $h$ run use RK4 with steps 0.002 and 0.001. Raw $D(h)$ at step 0.002 overflows explicit RK4 during the initial field transient. The driver treats only its additional potential-dependent damping term implicitly through a 96-dimensional field solve and extrapolates semi-implicit Euler substeps. We ran it with steps 0.002, 0.001 and 0.0005. An independent fully explicit RK4 run at step 0.000002 to time 0.1 gives a potential norm within 0.003% of the step-0.0005 implicit result there. The instantaneous projected growth at that time differs (−4.75 explicit and −3.50 implicit). At time 128 the three implicit runs span 0.076567–0.076575 in projected growth. Fresh native and previous-correction controls reproduced every archived potential norm at step 0.002. All runs measure the complex rate by applying the full, continuous-time discrete RHS to the saved-time state. Instantaneous derivatives during the stiff transient are more timestep-sensitive than field norms. Late positive growth at frequencies near −0.5 describes the surviving slow response.

For reproduction, select a lab GPU and run the commands below. The lab launcher records the Python environment and archive paths. Each driver invocation writes one work budget and one history in the chosen output directory. [Lab launcher and raw traces](/system/user/publicwork/volkmann/issue201-orbit-3559.cm3FJSVs/run.sh)

```bash
lab=/system/user/publicwork/volkmann
driver=/system/user/volkmann/gyrokinetics-jax/investigations/issue-201/scripts/orbit_damping_3559.py
out=$(mktemp -d "$lab/issue201-orbit-3559.XXXXXXXX")
cd "$lab/issue201-refinement.GUo30C"
export PYTHONPATH="$PWD:$lab/issue201.I85RLq/issue201/src-3559" OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
py=/system/apps/userenv/volkmann/gyaradax_env/bin/python
for dt in .002 .001; do
    "$py" -Bu "$driver" 32 "$dt" "$out" f raw 16
    "$py" -Bu "$driver" 32 "$dt" "$out" f weighted 256
    "$py" -Bu "$driver" 32 "$dt" "$out" h raw 128
    "$py" -Bu "$driver" 32 "$dt" "$out" h weighted 256
done
"$py" -Bu "$driver" 32 .0005 "$out" h raw 128
"$py" -Bu "$driver" 32 .000002 "$out" h raw .1 rk4
```

## Orbit-aligned damping on resolved Alfvén waves

We applied the 3559 trial input $h=f+(Z/T)F_M J_0\phi$ to two periodic straight-field benchmarks at unit damping strength. On these orbits the forward and backward samples lie exactly one parallel cell away. Their squared curvature gives the usual fourth difference. These geometries isolate the change of distribution and charge weighting from interpolation and end effects.

**Inertial wave.** We evolved the electron-current launch at $k_\perp d_e=0.03$, at both E1 betas. The uniform slab closes exactly on one spatial Fourier harmonic and the gyroaveraged distribution at each species and parallel velocity. We took the field diagonals, magnetic-moment quadrature, mixed-to-physical transform, and damping strength from the Gyaradax precompute on the original 256 by 32 velocity grid. We then evolved that harmonic for twenty physical wave periods with adaptive DOP853. The native and charge-weighted $f$ controls were checked against eight archived full-grid RK4 histories. Their maximum complex differences were below $5\times10^{-5}$ of launch. A tenfold tightening of the time integration tolerance changed every unweighted $h$ trace by less than $2\times10^{-7}$ of launch.

At the lower beta, the fourth harmonic has physical pole $765.97047-0.00119586i$. At 16 and 32 points per wavelength the unweighted $h$ trace shows no positive return peak in the first two physical wave periods. At 64 points it reaches a first negative trough of −0.0681 and a first positive return peak of only 0.00451 of launch. The charge-weighted $f$ control returns to nearly its full launch amplitude. At the higher beta, the fundamental on 64 points returns to 0.266 of launch with unweighted $h$. The first return peaks are sampled at 64 times per physical period. We omit a pole fit when the magnetic signal fails to oscillate above the measurement floor in the fit interval.

The direct potential term explains the sensitivity to polarization. Writing $W$ for the charge quadrature, $L$ for the polarization diagonal, $u=(Z/T)F_MJ_0$, and $\nu$ for the positive fourth-difference decay rate, damping $h$ adds $-(W\nu u/L)\phi$ to the potential equation. For the fourth harmonic at 64 points per wavelength, $W\nu u/L=996.3$ and the physical angular frequency is 766. The coefficient is an entry of the coupled field equations. The magnetic field history measures the resulting wave attenuation. Charge weighting reduces the receiving charge moment by $L/(L+Wu)=2.25\times10^{-5}$ on this setup. The charge-weighted $h$ pole at this resolution still damps at 0.02324, matching native $f$ and about 19.4 times the physical rate. Charge-weighted $f$ gives 0.0012194, within 2.0% of theory. [Harmonic scores including grid refinements and both fit windows](results/orbit-alfven-harmonic.csv) · [Fourier evolution and control comparison](scripts/orbit_alfven_harmonic.py)

**Kinetic wave.** We used the three-field electron-current launch at $\beta_i=0.02$, $k_\perp\rho_{\rm ref}=1$. The trial uses the same $h$ as on 3559 with the full coupled field solve active. The square acts at every RK4 stage. We fitted the common pole in the three fields with the original two windows, ranks, and tolerances. The archived runs with parallel damping disabled give $\gamma=-0.36144$ and $-0.36281$ on the two original grids, against the physical $-0.36388$. [Original setup and reference](em-shaped-and-compressive.md#uniform-slab-poles-and-polarization)

| Points per wavelength | Unweighted $h$ frequency | Unweighted $h$ damping magnitude | Excess over physical damping |
|---:|---:|---:|---:|
| 24 | 9.64982 | 0.80707 | 121.8% |
| 32 | 9.65398 | 0.55123 | 51.5% |
| 64 | 9.65004 | 0.38649 | 6.2% |
| 80 | 9.64965 | 0.37495 | 3.0% |

These entries use the first fit window. Both windows give the same pass/fail results. The 32-, 64-, and 80-point runs use the same velocity quadrature. All four grids pass the frequency test, and the 80-point grid passes every kinetic-wave check including the 5% damping tolerance. For the weakly damped inertial wave, even at 512 points per wavelength the unweighted $h$ fit gives a damping magnitude of 0.976 against 0.001196 physical. Together with the 3559 restart, these results favor charge-weighted damping on $f$ for the electromagnetic problem. [Kinetic-wave scores](results/orbit-kinetic-alfven.csv) · [Raw histories and plotting script](/system/user/publicwork/volkmann/issue201-alfven-orbit.o5jtKnWw)

![Inertial vector potential during three physical periods and kinetic-wave damping under parallel refinement](results/orbit-alfven-waves.png)

To reproduce, use the Gyaradax Python environment from the repository root, an existing output directory in `$out`, and an available GPU for the full-field runs.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
r=investigations/issue-201/scripts
JAX_PLATFORMS=cpu python -B "/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/orbit_alfven_harmonic.py" "$out" "$out/harmonic.csv" \
    --control-traces /system/user/publicwork/volkmann/issue201-zonal.6h7vn5IK
for n in 24 32 64 80; do
    grid=()
    if [[ $n -gt 24 ]]; then grid=(--fine); fi
    python -B "/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/em_geometry_benchmark.py" kinetic-alfven "$out/kinetic-$n.npz" \
        --model full-orbit-h-raw --ntheta "$n" "${grid[@]}"
done
python -B "$r/em_geometry_score.py" "$out/kinetic.csv" "$out"/kinetic-{24,32,64,80}.npz
```

The kinetic scorer reports 24 of 32 measurements passing and exits nonzero for the eight out-of-tolerance measurements.
