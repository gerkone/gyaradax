# Where the E1 weak-wave damping comes from

At 64 parallel points the inverse-weight stencil damps the charge already present in the periodic Alfvén wave. In the uniform slab this gives a limiting amplitude damping rate of 0.00279918 as perpendicular wavenumber tends to zero. On the weakest E1 wave, scaling just this remaining part of the charge row changes the measured rate by 0.00280769. The fit resolves that difference much better than the residual physical damping.

## Expansion of the coupled fields

Take the positive-frequency harmonic proportional to $\exp(i k_\parallel z-i\omega t)$, with $\phi=1$, $k_\parallel=1$ and $x=k_\perp^2$ in E1 units. Keep beta and the parallel grid fixed while $x$ tends to zero through positive values. The Alfvén frequency stays finite. The small parameter in the scattering analogy is the polarization, $L/S=O(x)$. The code treats the global zero harmonic separately.

Let $W_s=\exp(-b_s)I_0(b_s)$, $b_s=x m_s/2$ for E1's unit densities, charges of magnitude one and equal temperatures. Then $L=\sum(1-W_s)$, $S=\sum W_s$, and $\ell=L/x=\ell_0+x\ell_1+O(x^2)$, with $\ell_0=\sum m_s/2$ and $\ell_1=-3\sum m_s^2/16$. With $\theta=2\pi/N_s$ the centered first derivative has effective wavenumber $k=(8\sin\theta-\sin2\theta)/(6\theta)$. The fourth difference has positive decay rate $\nu_s=16\sin^4(\theta/2)v_{\rm rms}/(12\theta\sqrt{m_s})$. E1 uses the unweighted RMS of its 256 parallel grid velocities in species units. This gives $\nu_i=0.000181810$ and $\nu_e=0.0110149$.

Denote gyroaveraged species charge by $q_s=x p_s$, and write the normalized parallel force potential as $\phi-2\omega A_\parallel/k=x h$. The electric field in stencil units is $-ikxh$. The factor of two is from GKW's thermal-speed and vector-potential conventions. Quasineutrality gives $\sum p_s=\ell$. The coordinate along the unit-charge response $e=u/S$ is $L\phi$, with $u_s=(Z_s/T_s)J_{0s}F_{Ms}$. The neutral remainder is $f-eL\phi$.

For a uniform slab, write the source added by the projector as $u_s x c$. The physical-distribution equation in a harmonic is
\[
 (\omega+i\nu_s-kv) f_s=u_s x(kv h + i c).
\]
Integrating with the Landau prescription gives
\[
 B_s=-\frac{W_s Z(\zeta_s)}{k v_{ts}},\quad
 T_s=(\omega+i\nu_s)B_s-W_s,\quad
 p_s=T_s h+iB_s c,\qquad
 \zeta_s=\frac{\omega+i\nu_s}{kv_{ts}},\quad v_{ts}=1/\sqrt{m_s}.
\]
Here $Z$ is the plasma dispersion function. Write $t=L/(L+S)$ and $\bar\nu=\sum W_s\nu_s/S$. Native damping has $c=0$. Inverse weighting gives $Sc=(1-t)(\sum\nu_s p_s-\bar\nu\ell)$. In the control that scales the entire receiving charge row, $Sc=(1-t)\sum\nu_s p_s$. These follow directly by taking the moment of $D f$, $D f-(1-t)PD(I-P)f$, and $D f-(1-t)PD f$, respectively, with $P=e\rho$.

Charge continuity and Ampère's law for the physical current, $j=xA_\parallel/\beta$, close the system:
\[
 2\beta\omega\,[\omega\ell+i(\sum_s\nu_s p_s-Sc)]/k^2=1-xh .
\]
All these equations are regular at $x=0$. The pole calculation uses continuous Maxwellian velocity integrals and the discrete parallel stencil. The full E1 test below also includes velocity quadrature, weak geometry variation, RK4 and a finite observation window.

### First nonzero terms

* **Collisionless theory.** Set $k=1$ and $\nu_s=0$. Then $h_0=\ell_0/\sum T_s(\omega_0)$, $p_{s0}=T_s h_0$, and $\omega_0=1/\sqrt{2\beta\ell_0}$. Expanding the last equation gives $\omega=\omega_0[1-x(h_0+\ell_1/\ell_0)/2]+O(x^2)$. Both charge and parallel force start at order $x$, and $\gamma=-x\omega_0\operatorname{Im}h_0/2+O(x^2)$. At $\beta=2.7244\times10^{-5}$, $h_0=8.22764+0.034532i$ and $\gamma/x\to-3.3075$.
* **Native damping.** The charge sink per unit charge tends to $\sum\nu_s p_{s0}/\ell_0$. At the lower beta the electron carries 99.978% of the in-phase charge to leading order. Solving the moment equations gives $\gamma_0=-0.00550625$, close to $-\nu_e/2$. The charge still scales as $x\ell_0$ and $h_0=8.22765+0.035133i$.
* **Inverse weighting.** The sink becomes $t\sum\nu_s p_s+(1-t)\bar\nu\ell$. At $x=0$ only the second term survives. The positive-frequency root obeys $\omega(\omega+i\bar\nu)=k^2/(2\beta\ell_0)$, so $\gamma_0=-\bar\nu/2=-(\nu_i+\nu_e)/4=-0.00279918$ at either beta. Charge and force retain the same order, with $h_0=8.22766+0.035189i$ at the lower beta. The artificial sink on the physical charge is $O(x)$, but quasineutrality divides it by $L=O(x)$, leaving a finite rate in the potential equation.
* **Scale the entire receiving charge row.** The sink becomes $t\sum\nu_s p_s$ and the limiting rate is zero. This leaves velocity-space damping on the neutral output. Its effect on the order-$x$ damping coefficient is measurable in the slab, about 2.1% at the lower beta.

There are two field diagnostics at fixed parallel resolution. The force in the kinetic equation uses the stencil derivative $k$. Reconstructing the electric field with the exact derivative of the Fourier harmonic gives $E_\parallel/(-ik_\parallel\phi)=1-k/k_\parallel+(k/k_\parallel)xh$. The first term is a spatial truncation error of $3.09\times10^{-6}$ on 64 points. At the weakest lower-beta point the leading real physical signal is about $7.40\times10^{-4}$. At still smaller polarization this distinction matters even for a perfectly fitted wave.

The slab values for both betas, including the individual complex species charges, are in [the pole scan](results/e1-slab-poles.csv).

## Intervention in the E1 time stepper

Use $k_\perp d_e=0.03$ and $\beta=2.7244\times10^{-5}$, giving $x=9\times10^{-5}$. Starting from the archived inverse-weight solver, set only the input charge lift to zero. In operator notation this subtracts $(1-t)PDP$ from the inverse-weight operator, leaving its neutral-input action intact. A separate control sets the entire parallel damping stencil to zero. Both new runs use the original electron-current launch, grid, sampling and time step (0.000409945).

| Parallel damping | Slab pole $\gamma$ | E1 trace $\gamma$ at standard fit start | E1 trace $\operatorname{Re}\omega$ |
|---|---:|---:|---:|
| Native | −0.00581038 | −0.00643262 | 191.501811 |
| Inverse weight | −0.00310392 | −0.00293898 | 191.500507 |
| Scale entire charge row | −0.00030524 | −0.00013128 | 191.500507 |
| Zero | −0.00029896 (continuum theory, $k=1$) | −0.00034721 | 191.499715 |

At this finite $x$ the slab predicts a paired shift of +0.00279868. In E1 the shifts at fit starts 0.10, 0.12 and 0.16 are +0.00280439, +0.00280769 and +0.00280807. The absolute charge-row rates over those same fits range from −0.000330 to −0.000044, spanning the theoretical rate. The early-time envelope measurement below resolves the discrepancy with slab theory.

As a separate check, fit both complex field traces to the same four poles and take the positive-frequency residues. Using the mean E1 parallel wavenumber times the derivative symbol gives an effective force for the projected harmonic. At the standard fit start $h=8.31305+0.07404i$ with inverse weighting and $8.31339+0.07355i$ with the entire charge row scaled. The uniform-slab predictions are $8.22000+0.03532i$ and $8.22001+0.03538i$. The dominant field cancellation survives the intervention. The imaginary part varies appreciably across fit windows and the projected diagnostic omits geometric correlations in the local parallel derivative. [Field residues and fit windows](results/e1-field-fits.csv)

The reported excess on this periodic wave is explained by damping the charge-carrying input into the charge-carrying output. This calculation isolates a different block from the neutral-to-charge coupling implicated in the fast 3559 instability. The zero-stencil time-stepper control covers the weakest case. The open 3559 comparison below tests the same change in variable geometry. Nonlinear transport remains unmeasured.

## Full E1 scan against collisionless theory

We ran the charge-row stencil on all 15 benchmark wavenumbers from $k_\perp d_e=0.03$ to 3 at each of the two betas. Each trace used the same grid (64 parallel cells, 256 parallel velocities, 32 magnetic moments), electron-current launch, time step and sampling times as its archived inverse-weight counterpart. The reference is the positive-frequency kinetic Alfvén root of the collisionless uniform-slab dispersion relation. All 30 frequencies pass the 0.2% tolerance, with a maximum error of 0.0611%. All 19 damping rates scored by E1 pass the 10% tolerance. E1 excludes a damping rate from scoring if $|\gamma_{\rm theory}|/\omega_{\rm theory}<10^{-3}$. [Individual rates and alternate fit starts](results/e1-charge-row-scan.csv)

| Absolute relative damping error | Native | Inverse weight | Entire charge row |
|---|---:|---:|---:|
| Worst of 19 scored | 6.16% | 3.73% | 1.19% |
| Median of 19 scored | 0.079% | 0.079% | 0.087% |
| Median of 11 weak | 67.5% | 40.5% | 11.4% |

All 11 weak rates move closer to theory under charge-row scaling compared with inverse weighting at each of the three benchmark fit starts. At starts 0.10, 0.12 and 0.16 the corresponding median errors are 7.31%, 11.39% and 8.50%. Eight of the 19 scored rates move closer at the standard fit start. The largest remaining relative error is on the weakest lower-beta wave, where the standard fit underestimates the damping magnitude by 56%. The fit-window variation in the paired control above limits the interpretation of that absolute rate.

The full traces, analysis and GPU launcher are in the lab archive `/system/user/publicwork/volkmann/issue201-e1-full-row.nnB3oZhA`. To run a point with the reproduction commands below, add `--beta-index I --k-index J` to the charge-row invocation and select a distinct output path. Both indices are zero based and follow the archived E1 scan order.

## Absolute damping before velocity-grid recurrence

On the weakest wave, the projected E1 field with full charge-row scaling initially damps at about **3.24 times** the collisionless uniform-slab rate. The four-pole full-window estimate of 0.44 times theory is sensitive to a change in the signal inside that window. The local frequency and decay rate change near $t=1.66$ on 256 parallel velocities. Doubling the velocity resolution moves this change to $t=3.32$ and reproduces the early envelope. These times agree with the expected recurrence of the second parallel harmonic, half the recurrence time used to select the original end time. This identifies the velocity-grid dependence directly. The harmonic identification follows from the timing.

For the primary estimate, demodulate the complex $A_\parallel$ projection at 191.5 with a normalized cosine-to-the-twelfth taper of full width 0.5. Fit a straight line to log amplitude at centers from 0.4 to 1.1. Varying the width from 0.45 to 0.60, moving the center interval to [0.4, 0.9] or [0.6, 1.1], and using the potential projection gives rates from −0.0009717 to −0.0009678 on the original grid. This range measures sensitivity to the diagnostic. The slowly changing envelope in the circular geometry gives an effective decay rate over the stated interval. A damped sinusoid fitted directly to $A_\parallel$ over [0.25, 1.25] gives −0.0009707.

| Geometry and stencil | RK4 step | Envelope rate |
|---|---:|---:|
| E1, inverse weight | 0.000410 | −0.00376839 |
| E1, full charge row | 0.000410 | −0.00096971 |
| E1, full charge row | 0.000256 | −0.00096613 |
| E1, zero parallel damping stencil | 0.000410 | −0.00096212 |
| E1, radial magnetic drift disabled, full charge row | 0.000410 | −0.00030882 |
| Radial drift disabled, $\epsilon=10^{-4}$, full charge row | 0.000146 | −0.00030486 |
| Radial drift disabled, $\epsilon=10^{-4}$, zero stencil | 0.000146 | −0.00029860 |

The original geometry uses $\epsilon=10^{-3}$. Setting only the radial drift coefficient to zero in that geometry changes the measured rate by +0.00066089. Lowering $\epsilon$ alone to $10^{-4}$ gives −0.00097066 with radial drift present. The radial-drift term thus accounts for nearly all the difference between the early E1 field decay and the slab prediction. With the smaller step, reduced $\epsilon$, and radial drift removed, the charge-row result lies 1.97% above collisionless slab theory in magnitude and within 0.13% of the charge-row slab pole. With radial drift present, the paired inverse-weight to charge-row shift is +0.00279868. The original scan scores above retain their original estimator.

The time traces, run scripts, per-field fits, and recurrence plot are in the lab archive `/system/user/publicwork/volkmann/issue201-e1-precision.2LOnC62B`. Run `envelopes.py` there to reproduce the table, `analyze.py` for the standing-wave fits, and `plot.py` for the velocity-grid comparison.

## Straight, uniform slab benchmark

The Cartesian benchmark has $B=1$, orthonormal perpendicular coordinates, and parallel coordinate $z=2\pi s$ over one period. The assembled solver geometry gives $2\pi F=1$, $k_\perp=|k_x|$, zero magnetic drift and mirror force, zero shear, and periodic neighbors at both ends of every radial mode. The same archived JAX field solve, velocity quadrature, electron-current initial condition and RK4 driver evolve the distribution in the slab and circular geometries. [Slab coefficients](scripts/e1_uniform_geometry.py) · [Time-stepper driver, removed with the inverse-r operator](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/e1_charge_control.py)

At $k_\perp d_e=0.03$, $\beta=2.7244\times10^{-5}$, the five refined controls share the same time stamps and step $0.000146409$. The table uses the positive-frequency $A_\parallel$ envelope with width 0.5 and centers from 0.4 to 1.1. The zero-stencil reference uses the collisionless continuum solution. Each other slab reference includes its parallel difference stencil and uses continuous Maxwellian velocity integrals. [Envelope and fit-window measurements](results/e1-uniform-controls.csv)

| Geometry | Parallel damping | Measured frequency | Measured $\gamma$ | Slab reference $\gamma$ |
|---|---|---:|---:|---:|
| Uniform slab | Native (uncorrected) | 191.492116 | −0.005810009 | −0.005810384 |
| Uniform slab | Zero | 191.492116 | −0.000298595 | −0.000298965 |
| Uniform slab | Entire charge row scaled | 191.492116 | −0.000304862 | −0.000305240 |
| Uniform slab | Inverse weight | 191.492116 | −0.003103546 | −0.003103923 |
| Circular E1 | Entire charge row scaled | 191.501464 | −0.000965772 | — |

With the native parallel dissipation enabled (`disp_par=1`), the uncorrected solver damps this harmonic 19.43 times as strongly as collisionless theory. Turning on the native stencil adds 0.005511414 to the damping magnitude relative to the zero-stencil run. The difference between the native and collisionless slab poles predicts 0.005511420. [Refined native measurements](results/e1-uniform-native-controls.csv)

Switching from circular E1 to the slab removes 0.000660910 of the early envelope decay with the same charge-row stencil. This agrees with the earlier intervention on radial drift alone. In the slab the charge-row stencil adds 0.000006268 to the measured damping magnitude. The slab poles predict 0.000006275. Restoring inverse weighting adds another 0.002798684, compared with 0.002798683 predicted. The zero-stencil absolute damping differs from continuum theory by 0.124%. Across both fields and all windows in the table of measurements the slab rate for each control spans less than $6\times10^{-11}$. That spread quantifies fit sensitivity only.

The full charge-row scan covers both betas and all 15 wavenumbers at the standard E1 time step for each point. With the original four-pole fit, all 30 frequencies pass the 0.2% tolerance (maximum error 0.0267%) and all 19 scored damping rates pass the 10% tolerance (maximum error 0.372%). Among the 11 weak rates excluded from the damping score, the median error is 1.73% and the largest is 3.29%, both relative to collisionless theory. The largest occurs at the weakest lower-beta point. Its standard-step result is −0.000308802 and its refined result above is −0.000304862. [Full straight-slab scan](results/e1-uniform-scan.csv)

The uncorrected solver also passes all 30 frequency checks and all 19 scored damping checks, with maximum errors of 0.0282% and 4.90%, respectively. All 30 fitted waves decay. Of the 11 weak damping rates excluded by the E1 scoring threshold, ten exceed 10% error with the native stencil. The largest discrepancy occurs at the weakest lower-beta wave, where the standard-step native rate is −0.00581476. [Full native scan](results/e1-uniform-native-scan.csv)

The native traces and scan launcher are in `/system/user/publicwork/volkmann/issue201-native-slab.mCNihLQu`. To reproduce the native analysis, save the refined trace as `native.npz` and the standard-step traces as `{beta-index}-{k-index}.npz` in the same directory. Pass that directory as the trace argument and add `--native` to the analysis command.

The raw traces and three-shard scan launcher are in `/system/user/publicwork/volkmann/issue201-e1-straight.oAuNCBRS`. For a scan point, add `--geometry slab` to the charge-row reproduction command below and set the two scan indices. For the refined controls use `--dt-safety .32 --t-end 1.5` with the default indices. Select `native`, `charge-row`, `inverse-r` or `zero` in the slab and `charge-row` in the circular geometry. Run [the analysis script](scripts/e1_uniform_analysis.py) with the original solver archive, trace directory and output directory, in that order.

### CGYRO in the straight-field limit

CGYRO build `1df9cdc` evolves the same periodic radial wave with kinetic ions and electrons, zero collisions and gradients, and the electromagnetic fields $\phi$ and $A_\parallel$. The restart seeds the $m=1$ electron parallel current. The stock $s$–$\alpha$ equilibrium uses $qR/a=1$, $r/a=10^{-3}$ and $R/a=10^6$. This keeps the parallel streaming coefficient fixed as curvature falls with $a/R$. The output geometry has $|B/B_{\rm unit}-1|\leq 1.1\times10^{-9}$ and constant radial wavenumber. All rates below use the Gyaradax E1 units. The runs retain the default CGYRO parallel upwind stencil, which projects density and parallel current out of the numerical dissipation. [CGYRO discretization](https://gacode.io/cgyro/cgyro_list.html#nup-theta)

At the weakest wave ($k_\perp d_e=0.03$, $\beta=2.7244\times10^{-5}$), the 64-energy, 128-pitch, 64-angle CGYRO run gives $\gamma=-0.0002989645$ and $\omega=191.492616$. Using the identical positive-frequency $A_\parallel$ envelope on the refined Gyaradax traces gives $-0.0003048623$ with charge-row scaling and $-0.0058100085$ with the native stencil. The envelope width is 0.30 and its centers run from 0.25 to 0.45. At 32 energies, later fits depend on the window. With the earlier width 0.25 and centers 0.15 to 0.30 the 32- and 64-energy CGYRO rates differ by less than $10^{-9}$. Changing $R/a$ from $10^4$ to $10^6$ at 32 energies changes that early fitted rate by $8.5\times10^{-9}$. [CGYRO fit windows and refinements](results/e1-cgyro-slab-controls.csv)

With the later width 0.5 and centers 0.4 to 1.1 used in the original Gyaradax comparison, the 64-energy CGYRO rate is $-0.0003027230$ and the charge-row rate is $-0.0003048623$. Their difference is 0.71% of the CGYRO rate. The near-exact early agreement with collisionless theory applies to the early, velocity-grid-checked fit. The later window changes the CGYRO estimate by 1.26%.

The CGYRO scan uses 64 poloidal, 64 pitch and 64 energy points, $E_{\max}=24$, time step 0.00025 and final time 0.65 in Gyaradax units. All 30 frequencies and 19 scored damping rates pass the E1 tolerances. The largest frequency error is 0.00315%. The largest damping errors are 0.00627% among the 19 scored waves and 0.1122% among the 11 weak waves. Truncating the four-pole fit at 0.45 changes the fitted damping by at most 0.00172% across the scan. At the respective scan time steps the corrected Gyaradax and CGYRO damping rates differ by at most 0.372% on the scored waves and 3.18% across all 30 points. [CGYRO scan and fit-window comparison](results/e1-cgyro-slab-scan.csv)

Raw decks, restart drivers, geometry coefficients, field histories, analysis and plotting scripts are in `/system/user/publicwork/volkmann/issue201-cgyro-slab.jLrbRATc`. The `base`, `fine` and `radius` directories hold the refined-time-step controls. The `shard-*` directories hold the full scan. Running `collect.py controls scan` in the Gyaradax environment regenerates both tables.

## Open-chain test on 3559

With $H$ selecting centered receiving rows, continue the earlier inverse-weight operator along $D_\alpha=D_{1/r}-\alpha H(1-t)PDP$, applying $D$ to the physical distribution $f$. The four native end rows, drive, field solve and open three-turn geometry are fixed. At $\alpha=1$ the entire centered charge output is weighted by $t$. Each full eigenpair was seeded at the archived inverse-weight eigenvalue and checked against the JAX right-hand side. The largest relative residual along the four paths was $8.3\times10^{-11}$ and adjacent weighted eigenvector overlaps exceeded 0.972. Growth and frequency use GKW units.

| Full branch | Points per turn | Native growth | Inverse-weight growth | Entire charge-row growth | Entire charge-row frequency |
|---|---:|---:|---:|---:|---:|
| Primary fast | 32 | +2.60704 | −19.41167 | −20.01131 | −46.10702 |
| Secondary fast | 32 | +1.92177 | −12.97469 | −12.01107 | −29.09924 |
| Slow | 32 | +0.07561 | +0.07711 | +0.07655 | −0.49103 |
| Slow | 48 | +0.07738 | +0.07527 | +0.07516 | −0.49705 |

An independent RK4 restart from the native fast checkpoint selects the slow wave. At time 128 the potential gives growth +0.0765613 and frequency −0.4909898, with relative potential residual $1.27\times10^{-5}$. The restart uses the rounded grid export and time step 0.002. The eigenvalue calculation uses exact grid spacing. [Checkpoint trajectory](results/3559-charge-row-restart.csv) · [Replay with `--charge-row`](../../docs/issue-201.md)

The reduced model uses one magnetic-moment group and eight parallel-velocity windows. It retains charge and current at each cell, reducing 49,152 kinetic amplitudes to 3,072. We followed each **native reduced** eigenvector first to inverse weighting, then to the entire charge row. Both fast branches end in decay (−6.839 and −6.630). The slow branch moves from +0.05690 to +0.05720, whereas the full 32-point slow growth falls by 0.73%. Direct diagonalization of the reduced operators finds three growing modes at both endpoints. With the entire charge row their growth rates are +0.05720, +0.00603 and +0.00495. The leading mode is the tracked slow branch. The complete reduced spectrum supports the growth signs. The full kinetic continuation supplies the quantitative rates. [Branch endpoints, overlaps and residuals](results/3559-charge-row-branches.csv)

The restricted free-energy maximization uses independent real envelopes on the two species' charge-response shapes. At the new endpoint it gives instantaneous work divided by twice the free energy of +37.4040, including +36.1010 from the four end rows. Setting both species envelopes to zero on those cells still gives +0.0002100, compared with +0.22966 under inverse weighting. Each maximizing state was evaluated directly with the JAX stencil. Both are counterexamples to nonpositive assembled damping work. These work rates describe the initial derivative on the chosen states. [Charge-row work measurements](results/3559-charge-row-work.csv) · [Free-energy calculation and earlier controls](../../docs/issue-201.md#retaining-the-inverse-free-energy-weight)

The continuation histories, full reduced spectra, work states and replay launchers are in the lab archive `/system/user/publicwork/volkmann/issue201-entire-charge.HXHd0Q9c`. On a lab host with the 3559 inputs, the following commands write fresh output. The spectrum invocation diagonalizes both reduced endpoints. The branch CSV uses fractions −1, 0 and 1 for native damping, inverse weighting and the entire charge row respectively. [Continuation driver, removed with the inverse-weight operator](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/charge_row_branches.py)

```bash
lab=/system/user/publicwork/volkmann
run=$lab/issue201-entire-charge.HXHd0Q9c
out=$(mktemp -d "$lab/issue201-charge-row-replay.XXXXXXXX")
bash "$run/run.sh" 32 .001 "$out" full fast second slow
bash "$run/run.sh" 48 .001 "$out" full slow
bash "$run/run.sh" 32 .001 "$out" reduced fast second slow
bash "$run/spectrum.sh" 32 .001 "$out" reduced
```

## Reproduction

From this investigation directory, the slab scan requires NumPy and SciPy. For the time stepper use the original benchmark archive and the gyaradax Python environment. Select an available GPU for the two runs. The saved control traces for this calculation are under `/system/user/publicwork/volkmann/issue201-e1-charge.wUJEIkN5`. The E1 control driver ran the native, inverse-r, charge-row, centered-square and zero-dissipation controls by patching the archived inverse-r solver. It has been removed from the code with the inverse-r and charge-row operators; use its [last version](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/e1_charge_control.py) for the two runs below. The pole scan no longer has an inverse-r column.

```bash
archive=/system/user/publicwork/volkmann/issue201-analytic-inverse-r.wh1nrd8s
out=$(mktemp -d /system/user/publicwork/volkmann/issue201-e1-charge.XXXXXXXX)
py=/system/apps/userenv/volkmann/gyaradax_env/bin/python
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1
"$py" -B scripts/e1_slab_pole.py
"$py" -B scripts/e1_charge_control.py "$archive" "$out/charge-row.npz" charge-row
"$py" -B scripts/e1_charge_control.py "$archive" "$out/zero.npz" zero
"$py" -B scripts/e1_field_fit.py "$archive" "$out"
```

## Centered-row free-energy test

On 3559, change the 92 centered receiving rows on the 96-cell chain. Keep the four native end rows, field solve, streaming, and physical drive. With the kinetic quadrature $M$, second difference $B$ on each internal three-cell interval, and $J=M\,\texttt{disp_par}\,|\texttt{dum2_par}|/(12\Delta s)$ sampled at its center, form $D_0=-M^{-1}B^*JB$. The new centered output is $K^{-1}D_0 f$, where $Kf=f+u\phi$. On a constant periodic grid $D_0$ is the original centered fourth difference, and $K^{-1}$ multiplies its charge output by precisely $L/(L+S)$.

For any perturbation vanishing on the four end cells, the energy conjugate also vanishes there. The work of this mixed stencil then equals the whole-square work exactly.

$$
\operatorname{Re}\langle Kf,D_{\rm trial}f\rangle_M=-\|Bf\|_J^2.
$$

This applies to arbitrary complex kinetic perturbations. We checked the identity on a random complex kinetic state and directly evaluated the work on the optimized species-response envelopes. The rates below are divided by twice the free energy.

| 32 points per turn | Previous charge row | Centered square |
|---|---:|---:|
| Same saved positive-work state, zero end amplitudes | +0.000209976 | −0.001793804 |
| Maximum with zero ends, independently optimized for each operator in the species-response subspace | +0.000209976 | −0.000000841 |
| Maximum with free ends, same subspace | +37.403997 | +37.451260 |

On the new free-end maximizer the native end rows contribute +36.089673. Cross terms between centered and end cells also enter the summed work when the end amplitudes are nonzero. The nonpositive bound above is for zero end amplitudes. [Work on both operators and both sets of witnesses](results/3559-centered-square-work.csv)

The periodic slab replay used the weakest lower-beta E1 wave, 64 parallel cells, the archived velocity grid, and the refined RK4 step of 0.0001464088353. All 733 sample times match. The early positive-frequency $A_\parallel$ envelope gives −0.00030486226765 with the charge row and −0.00030486226805 with the square. The largest complex trace differences divided by the respective peak amplitudes are $2.52\times10^{-13}$ for $A_\parallel$ and $2.53\times10^{-13}$ for $\phi$. [Both fields and fit windows](results/e1-centered-square-slab.csv)

We also replayed the same wave in the original circular E1 geometry at $\epsilon=10^{-3}$, retaining the radial drift. The sample times and refined time step match the archived circular charge-row run. Over the early fit centers $t=0.4$ to $1.1$, the magnetic envelope rate changes from −0.00096577249 to −0.00096576887. The maximum differences over all 733 complex samples are $1.96\times10^{-8}$ of peak amplitude in $A_\parallel$ and $7.91\times10^{-9}$ in $\phi$. To repeat this point, use the slab replay command below with `--geometry circular` and a distinct output file. The full 30-point circular E1 scan above used the previous charge-row operator. [Circular replay and fit windows](results/e1-centered-square-circular.csv)

We tracked full kinetic eigenpairs through four equal increments of the centered-row change. At 32 points per turn the two fast branches end at growth −19.4821 and −12.1043. The slow branch moves from +0.076553 to +0.075603 at 32 points and from +0.075162 to +0.075081 at 48. The smallest adjacent weighted overlap was 0.9829 and the largest eigenpair residual against the direct JAX right-hand side was below $10^{-10}$. Two shift-invert solves at the primary fast baseline agree in their complex eigenvalue to about $2.3\times10^{-5}$, which limits the precision reported for that branch. [Continuation histories](results/3559-centered-square-branches.csv)

For the open-chain tests use the archive paths and working directory from the [charge-row reproduction](#open-chain-test-on-3559). The archive launcher below sets those paths for the [centered-row driver](scripts/centered_square_3559.py). The work table and the branch continuation start from the previous charge-row operator, which has been removed from the code. The `work` and `slow fast second` commands therefore need the [last version of the driver](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/centered_square_3559.py), as does the slab replay with the E1 control driver. For the slab, use the E1 control driver with the periodic square. Raw results, traces and continuation histories are in `/system/user/publicwork/volkmann/issue201-centered-square.CZIk36Oz`.

```bash
lab=/system/user/publicwork/volkmann
archive=$lab/issue201-centered-square.CZIk36Oz
out=$(mktemp -d "$lab/issue201-centered-replay.XXXXXXXX")
export XLA_FLAGS=--xla_cpu_max_isa=SSE4_2
bash "$archive/run.sh" 32 .001 "$out" work
bash "$archive/run.sh" 32 .001 "$out" slow fast second
bash "$archive/run.sh" 48 .001 "$out" slow
# From investigations/issue-201, using an available GPU:
JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  /system/apps/userenv/volkmann/gyaradax_env/bin/python -B scripts/e1_charge_control.py \
  "$lab/issue201-analytic-inverse-r.wh1nrd8s" "$out/slab.npz" centered-square \
  --geometry slab --dt-safety .32 --t-end 1.5
```

## Restart from the original 3559 fast mode

We restarted the step-8000 native checkpoint on its three-turn, 32-point-per-turn grid. Each run uses the same unnormalized FP64 kinetic state, field solve, physical drive, four native end rows and RK4 time step of 0.002. Only the artificial damping on the 92 centered rows changes. The two independent choices are the scalar fourth difference (native or quadrature-weighted square) and whether to apply the inverse free-energy weight to its charge output. [Checkpoint measurements](results/3559-centered-square-restarts.csv)

| Scalar stencil | Charge weighting | Potential norm at 16 / initial norm | Late time | Growth | Frequency |
|---|---|---:|---:|---:|---:|
| Native | Off | $1.304\times10^{18}$ | 16 | +2.607035 | −56.61310 |
| Weighted square | Off | $9.282\times10^{17}$ | 16 | +2.585886 | −56.65544 |
| Native | On | $8.440\times10^{-5}$ | 128 | +0.076550 | −0.491031 |
| Weighted square | On | $8.173\times10^{-5}$ | 128 | +0.075600 | −0.489910 |

The native and square-only restarts both select a rapidly growing mode near frequency −56.6. Either charge-weighted restart suppresses this instability and selects the slow mode. The square supplies the zero-end damping-work bound derived above. The four-way comparison isolates the role of charge weighting in suppressing the fast growth on this deck.

The tabulated complex rate is the projection of the instantaneous potential derivative onto the potential. For the full correction at time 128 the relative residual is $7.45\times10^{-6}$ in the potential and $7.80\times10^{-6}$ in the kinetic state, using the same projected rate for both. The independent eigenvalue calculation gives $+0.075603-0.489909i$. Measuring growth directly from the potential norms at 96 and 128 gives +0.075604. Halving the time step to 0.001 changes the sampled potential norms by at most 2.93 parts per million relative to their coarse-step values, and the final growth and frequency each by less than $10^{-12}$ in GKW units. [Eigenvalue continuation](results/3559-centered-square-branches.csv)

On a lab host, select a GPU and run the archived launcher with the repository driver. It creates a new output directory on the shared work drive and performs all five restarts. The charge-weighting-alone restart (native stencil with the inverse weight) has been removed from the current driver; run that row with the [last version of the driver](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/centered_square_3559.py). [Replay launcher](/system/user/publicwork/volkmann/issue201-centered-restart.je54whDx/replay.sh) · [Restart implementation](scripts/centered_square_3559.py)

### Can zonal-flow loss drive the 3559 fast mode?

The original GKW input has `NON_LINEAR=.false.` and `NMOD=1`. Its exported binormal grid contains only $k_\theta\rho=0.07$. The Gyaradax reproduction evolves this single harmonic with nonlinear coupling disabled. A zonal perturbation ($k_y=0$) and the feedback of zonal shear on other modes therefore have no route into this linear instability.

On the step-8000 Gyaradax state, split the work of the parallel damping $D$ into its kinetic part $\mathrm{Re}\langle f,Df\rangle$ and its electric part $\mathrm{Re}\langle\phi,\rho_{Df}\rangle$. Divide by twice the total free energy, including magnetic energy, to obtain an instantaneous amplitude rate in GKW units. All rows use the same distribution and fields. The driver independently differentiates the kinetic, polarization and magnetic energies through the full RHS and field solve to check their sum.

| Parallel operator | Kinetic work | Electric work | Net damping work | All other terms | Total rate |
|---|---:|---:|---:|---:|---:|
| Native | −0.34469 | +2.63886 | +2.29417 | +0.31285 | +2.60702 |
| Charge weighting alone | −0.35043 | +0.00574 | −0.34469 | +0.31285 | −0.03184 |
| Full centered correction | −0.35248 | +0.00582 | −0.34667 | +0.31285 | −0.03382 |

The kinetic part removes energy in all three evaluations. In the native run, damping breaks the cancellation of ion and electron charge. Electric work on that induced charge exceeds the kinetic loss. Weighting the charge output alone suppresses this energy input while the [circular zonal benchmark](analytical-crosscode.md#what-changes-the-long-wavelength-residual) retains nearly the same residual deficit under the full correction. The corrected rates in this table describe the instant of switching operators. The restart and branch tracking above measure subsequent evolution. [Checkpoint budget](results/3559-checkpoint-work.csv) · [Local charge-removal controls](results/3559-sensitivity-controls.csv)

To reproduce the budget with the working directory, Python environment and archive paths from the restart launcher above, run `python -B "$driver" 32 .002 "$out" checkpoint-work`. The current driver writes the native and full-correction rows; the charge-weighting-alone row needs the [last version of the driver](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/centered_square_3559.py).

## Waltz electromagnetic beta scan

The repository's kinetic, collisionless `beta_bench` inputs at $k_\theta\rho=0.5$ test whether the centered-square correction preserves growing physical modes. Each pair starts from the same cosine perturbation and evolves in FP64 with JAX RK4 on the seven-turn open chain. The experiment retains all four native end rows. The coarse runs use the deck's 112 parallel cells, 32 parallel velocities, eight magnetic moments and `disp_par=0.5`. The refined runs use 224 parallel cells. Geometry, velocity nodes and integration weights come from GKW output at each resolution. [Benchmark matrix](../../tests/data/em_validation/matrix.json)

| Beta | Points per turn | Growth change | Frequency change | Potential profile difference | Parallel vector potential profile difference |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 16 | -0.87% | +3.15% | 9.50% | 21.29% |
| 0.005 | 16 | -7.03% | +2.98% | 13.91% | 21.06% |
| 0.010 | 16 | +0.79% | +1.47% | 2.95% | 10.30% |
| 0.001 | 32 | +0.02% | +0.55% | 1.98% | 3.01% |
| 0.005 | 32 | -0.87% | +0.60% | 3.04% | 3.16% |
| 0.010 | 32 | +0.14% | +0.18% | 0.48% | 1.54% |

Changes are relative to native Gyaradax on the same grid. We measure the complex rate by projecting the instantaneous potential derivative onto the potential at $t=120$ for beta 0.005 and $t=64$ otherwise. We align the corrected potential to the native potential by a least-squares complex factor, apply the same factor to the vector potential and measure each relative profile norm. On the 16-point grid the native rates and profiles also have a GKW reference. The refined GKW runs provide the grids only. The coarse and refined time steps are 0.004 and 0.002. At beta 0.005, halving only the coarse time step changes each model's complex rate by less than $2\times10^{-14}$.

At beta 0.005 and 16 points per turn, applying only the weighted square changes growth by +0.16%, applying only charge weighting changes it by -5.60%, and applying both changes it by -7.03%. On the 32-point grids all six rate shifts are below 1% in magnitude. The field profiles still differ by up to 3.2%. These are matched-grid shifts. An independent continuum extrapolation and saturated transport would test different claims. [Rate and profile measurements](results/waltz-centered-beta.csv) · [Lab replay launcher](/system/user/publicwork/volkmann/issue201-waltz-beta.YtaCSzgL/matched/replay.sh)

## Boundary work of the coupled charge update

On deck 3559 let $C$ be the solver's gyroaveraged charge row, $L$ its polarization diagonal, $u=(Z/T)F_M J_0$ and $S=Cu$. Write $D$ for the artificial contribution to $\dot g$, the evolved mixed-variable distribution. The physical $f$ also contains a term proportional to $A_\parallel$, whose charge moment vanishes by velocity parity on this grid. Hence $L\dot\phi_D=CD$. For a chosen raw damping $d$, the coupled update and its local solution are

$$
D+u\dot\phi_D=d,\qquad
\dot\phi_D=\frac{Cd}{L+S},\qquad
D=d-u\frac{Cd}{L+S}.
$$

With $K=I+uC/L$ and $h=Kf$, this gives $KD=d$. The kinetic quadrature $M$ makes $K$ self-adjoint, so $\operatorname{Re}\langle h,D\rangle_M=\operatorname{Re}\langle f,d\rangle_M$. This includes the magnetic field through the $g$-to-$f$ conversion in the energy conjugate. Quasineutrality imposes $L\dot\phi_D=CD$. The additional equation $D+u\dot\phi_D=d$ is a design choice for artificial damping. Once this choice is made the factor $L/(L+S)$ follows exactly. Quasineutrality alone selects neither this factor nor a boundary flux.

A consistency condition can be obtained without choosing a correction. Freeze the interior coefficients and take a smooth parallel harmonic with wavenumber $k$. Give the ions and electrons opposite gyroaveraged charge amplitudes $a$ and $-a$. The starting potential is zero. For the native species multipliers $-\nu_i$ and $-\nu_e$, the artificial contribution is exactly $\dot\phi_D=(\nu_e-\nu_i)a/L$. At fixed $k$, the native fourth difference gives $\nu_s=\kappa_s k^4\Delta s^3+O(\Delta s^5)$, with species-dependent $\kappa_s$. Thus even a smooth, charge-neutral perturbation incurs a potential truncation error proportional to $\Delta s^3/L$ when the species charges stay finite and the coefficients differ. The charge error can converge at each fixed polarization while its field effect is nonuniform as polarization weakens. This local test establishes a necessary condition for uniformly accurate artificial damping on this class of states. It neither predicts an eigenvalue nor fixes the physical inflow.

For cell indices $0,\ldots,N-1$ write $B_j f=f_{j-1}-2f_j+f_{j+1}$ and $q_j=J_jB_j f$ with $J$ as in the centered-row test. Each $q_j$ is a velocity vector. On a longer chain the raw update satisfies $M_i d_i=-q_{i-1}+2q_i-q_{i+1}$. On an interval cut from that chain its work is

$$
\operatorname{Re}\langle f,d\rangle_M
=-\sum_{j=1}^{N-2}\|B_j f\|_{J_j}^2
+\mathcal P_{\rm left}+\mathcal P_{\rm right},\qquad
\mathcal P_{\rm left}=\operatorname{Re}\left[
f_0^*(q_0-q_{-1})-(f_1-f_0)^*q_0\right].
$$

Reflect the indices at the right face. This identity follows by collecting the coefficients of each $q_j$. It separates the loss inside the interval from the work on its two faces due to triples crossing the cut. For the trial open closure take only triples within the interval, equivalently $q_{-1}=q_0=q_{N-1}=q_N=0$. Both artificial face powers vanish on every state. At the left end $M_0d_0=-q_1$ and $M_1d_1=2q_1-q_2$, with reflected rows at the right. These four rows annihilate a locally affine $f$. Physical streaming retains its native rows and can carry energy through either end.

The following measurements use the **single** square $D=K^{-1}d$ on the entire chain. The earlier whole-chain experiment included an additional charge-curvature square. Here the control keeps the exact same centered rows, physical terms and field solve and changes only the four damping end rows. Rates are in GKW units. On the fixed step-8000 fast checkpoint the control and trial give damping work divided by $2W$ of −0.34666500 and −0.34666508. On the saved free-end witness the corresponding rates are +37.45071 and −6.90788. Recomputing $\dot\phi_D$ from the full solver gives relative errors against the coupled equation below $3\times10^{-13}$ on both states. [Fixed-state measurements](results/3559-single-square-work.csv)

### Tracking the slow mode as the boundary moves

On three turns we interpolated the four end rows from native to zero artificial face work. At each step we selected the eigenvector with largest kinetic-weighted overlap with its predecessor among the shift-invert candidates. For longer chains we compared eigenvectors on the whole preceding interval. Every eigenpair was checked against a separate FP64 JAX stencil action. The 48-point three-turn growth changes from +0.075081 to −0.034099 and the frequency from −0.496285 to −0.361084. The matched 32-point results are

| Turns | Native end growth | Zero-face-work growth | Native end frequency | Zero-face-work frequency |
|---:|---:|---:|---:|---:|
| 3 | +0.075603 | −0.032292 | −0.489909 | −0.360402 |
| 5 | +0.064717 | −0.028760 | −0.413496 | −0.362661 |
| 7 | +0.062656 | −0.025720 | −0.386612 | −0.359008 |
| 9 | +0.063204 | −0.023823 | −0.367995 | −0.365031 |
| 11 | +0.061261 | −0.017825 | −0.353708 | −0.363269 |

At eleven turns the growth gap is 0.07909. The increase of 0.00600 in the trial rate from nine to eleven turns exceeds either of the preceding two increments. The two scans retain opposite growth signs at every tested length. Thus the bound on damping work extends to arbitrary boundary amplitudes, while the open-chain slow growth remains sensitive to the termination. The cyclic three-turn CGYRO reference is a separate boundary-value problem. [Branch measurements](results/3559-single-square-ends.csv) · [Growth by chain length](results/3559-single-square-length.png)

We also evaluated the actual artificial boundary work on the central three turns of each longer trial eigenmode. At eleven turns the internal curvature loss contributes −0.055905 and triples crossing the two cuts contribute −0.001474, giving a measured central damping rate of −0.057379. These three quantities use the central interval's $2W$ for normalization. Across the four extended modes the two-face term ranges from −0.001647 to −0.001403. It measures the artificial work omitted by cutting the **same state**. The slow eigenvalue also depends on physical streaming across the cut and on the change of eigenfunction. An energy budget alone cannot infer its displacement.

To reproduce from the repository root on the lab machines, run the three continuations and the fixed-state diagnostic with fresh output paths. The combined CSV contains each distinct grid, length and interpolation fraction once. The native-end length control uses fraction zero. [Continuation driver](scripts/single_square_ends.py) · [Shared operator assembly and face-power calculation](scripts/exterior_return.py)

```bash
lab=/system/user/publicwork/volkmann
out=$(mktemp -d "$lab/issue201-single-ends.XXXXXXXX")
export PYTHONPATH="$lab/issue201.I85RLq/issue201/src-3559"
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_max_isa=SSE4_2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/system/apps/userenv/volkmann/jax_env/bin/python
driver=investigations/issue-201/scripts/single_square_ends.py
"$py" -Bu "$driver" "$lab" "$out/natural.csv" --turns 5 7 9 11
"$py" -Bu "$driver" "$lab" "$out/native.csv" --native-ends-control --turns 5 7 9 11
"$py" -Bu "$driver" "$lab" "$out/48.csv" --points 48
bash "$lab/issue201-centered-square.CZIk36Oz/run.sh" 32 .001 "$out" end-work
```
