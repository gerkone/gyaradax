# Issue 201 on the three-turn 3559 case

GKW and Gyaradax both develop a fast, grid-scale electromagnetic mode on this case. Stock CGYRO selects a slowly growing mode. A charge correction to Gyaradax's parallel numerical dissipation suppresses the two identified fast branches. With the original open ends, the corrected slow growth rate is about half the three-turn CGYRO value. Matching the finite-domain operator and the angular geometry coefficients accounts for most of this gap. This note records the linear experiment. The leading candidate scales the entire centered charge output by the field-derived weight. The investigation summary compares it with stock CGYRO on the Alfvén benchmark and records the remaining positive free-energy work on 3559. [Investigation summary](../investigations/issue-201/README.md)

## Which discrete equations account for the disagreements?

### The smooth packet samples different drift and polarization coefficients

On this two-field deck let $H_s=f_s+(Z_s/T_s)F_{Ms}J_{0s}\phi$, let $\rho$ take the gyroaveraged charge moment, and let $L>0$ be the polarization diagonal. The contribution of magnetic drift to the potential equation is exactly

$$
\left.\dot g_s\right|_d=-i\omega_{ds} H_s,\qquad
\left.\dot\phi\right|_d=-\frac{i}{L}\rho(\omega_d H).
$$

The $g$-to-$f$ change proportional to $\dot A_\parallel$ drops out of the charge equation by velocity parity. Thus a discrepancy can enter both the numerator and the divisor. Gyaradax forms $\omega_{ds}=(T_s/Z_s)(v_\parallel^2+\mu B)(k_xD^x+k_yD^y)$ and $k_\perp^2=g^{xx}k_x^2+2g^{xy}k_xk_y+g^{yy}k_y^2$. The latter sets $J_0$, the polarization response and the perpendicular Laplacian in Ampère's law. CGYRO's nonrotating drift uses its radial and binormal drift coefficients at the same geometric angle. Both codes' drift frequencies here can be written as a spatial coefficient times $v_\parallel^2+\mu B$ in GKW thermal units. The exported GKW circular geometry and the circular Miller deck give different spatial coefficients.

The signed midplane wavenumber match gives a 1.36% relative norm difference in $k_\perp$ over the whole chain. At the cell near the packet center, $\theta=1.645$, the values are 0.09526 and 0.10601, respectively. There $L$ is 0.00433 versus 0.00535, and the ion drift coefficient is 0.03621 versus 0.06069. Its zero on this side of the packet moves from about 1.97 to 2.21 radians. At $\theta=2.068$ the two drift frequencies even have opposite signs. [Angular coefficients](../investigations/issue-201/results/3559-packet-geometry.csv)

Two tests check that this difference enters the dynamics.

1. **Take the charge moment at launch.** Use the prescribed smooth seed at 48 points, with parallel dissipation off in both codes and CGYRO radial upwind off. For CGYRO subtract short restarts from the same state with individual terms disabled. Combine streaming and trapping per species because the parallel derivative holds different velocity coordinates fixed in the two codes. For Gyaradax apply the field solve to each term of the actual kinetic RHS. The initial complex $\dot\phi$ difference is 42.4% of the CGYRO derivative norm. Project each term difference onto that total difference using the real complex inner product. Ion and electron magnetic drift supply 24.3% and 68.3% of the signed projection. Halving the CGYRO step from 0.0001 to 0.00005 leaves the two shares within 0.01 percentage points. The initial $\dot A_\parallel$ agrees to 0.68%. On the initial state, independently evaluating the drift moment from CGYRO's exported coefficients gives a 41.7% Gyaradax error in the drift part of $\dot\phi$. Substituting CGYRO's drift frequency and polarization diagonal in this one moment reduces its error to 0.112% at 48 points and 0.074% at 96. Substituting the frequency alone gives 22.6% at 48 and the diagonal alone gives 49.3%. [Term budget](../investigations/issue-201/results/3559-packet-launch-terms.csv) · [Direct drift moment](../investigations/issue-201/results/3559-packet-drift-moment.csv)
2. **Evolve the packet with the two measured coefficient profiles.** Import $\omega_d$ on Gyaradax's velocity nodes. Import $k_\perp^2$ for this single harmonic and recompute Gyaradax's own gyroaverages, Poisson and Ampère coefficients, and charge correction. The substitution scales the metric by the required local ratio for this harmonic. It defines no general metric reconstruction. Each run uses the same prescribed CGYRO launch and transfer procedure. Keep nominal parallel dissipation, full centered-row charge removal and the original open ends. The table compares the resulting complex histories to stock CGYRO at the same angular resolution, over one CGYRO time unit.

| Points per turn | Imported quantities | φ history error | A∥ history error | Final A∥ norm / CGYRO |
|---:|---|---:|---:|---:|
| 48 | None | 15.8% | 31.4% | 0.799 |
| 48 | Drift frequency | 12.2% | 17.5% | 1.025 |
| 48 | Perpendicular wavenumber squared | 19.3% | 31.2% | 0.768 |
| 48 | Both | 4.06% | 4.04% | 0.999 |
| 96 | None | 15.3% | 30.4% | 0.802 |
| 96 | Both | 1.07% | 1.30% | 1.010 |

At 48 points, independently sampling the analytic seed on Gyaradax nodes gives 4.08% magnetic history error with both profiles matched. Halving the integration step changes that history by less than $6\times10^{-11}$ of the reference norm. A further check transfers the **final** CGYRO state back through Gyaradax's original field solve. Its $A_\parallel$ differs from CGYRO by 0.63%, while the independently evolved original Gyaradax state differs by 33.8% in the same endpoint norm. The missing smooth magnetic amplitude develops during evolution. Matching the drift source of charge and the perpendicular field response accounts for most of it on this packet. [Seed and step checks](../investigations/issue-201/results/3559-equation-seed-step.csv) · [Endpoint split](../investigations/issue-201/results/3559-equation-endpoint-split.csv) · [Packet controls and histories](../investigations/issue-201/results/3559-equation-packets.csv)

![Ion drift coefficient and smooth magnetic packet history](../investigations/issue-201/results/3559-geometry-and-packet.png)

### The slow benchmark uses a different finite-domain operator

For this linear deck one poloidal turn advances the CGYRO radial index $p$ by one modulo three and multiplies the upper-side continuation by $\exp(-2\pi i q)$. In the extended representation that absorbs the internal turn phases, the exact outer continuation is

$$
g_{j+N}=z g_j,\quad g_{j-N}=z^{-1}g_j,\qquad z=\exp(-2\pi i\,3q),\quad N=3N_\theta .
$$

Use this rule on the kinetic, electric-field and charge-correction stencil inputs. Replace the four one-sided receiving rows by centered rows. An independent calculation tiled three copies with phases $z^{-1},1,z$ and took the middle copy of the ordinary corrected operator. On a broadband complex state the relative difference on the four affected rows was $6.4\times10^{-16}$ or less. [Cyclic end rows](../investigations/issue-201/scripts/benchmark_3559.py) · [End-row diagnostic, removed with the neutral correction](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/packet_end_return.py)

The reference also applies radial spectral upwinding to the evolved mixed distribution. In CGYRO time units, on this nonrotating deck its nonzero contribution is

$$
\left.\dot g_s\right|_r =
-\frac{N_r}{L_x}
\frac{[2-2\cos u]^3}{60}
|\omega_{r,s}(\theta)| E(1+\xi^2)g_s,
\qquad u=2\pi(p+P_{X0})/N_r .
$$

Here $L_x$ is CGYRO's radial box length in its internal units, $E$ and $\xi$ are its energy and pitch coordinates, and $N_r=3$. We evaluated this expression on the Gyaradax nodes from the exported unit-species drift and known species and time factors. The coefficient was fixed by the deck. [CGYRO numerical dissipation parameters](https://gacode.io/cgyro.html)

| 32 points per turn | Growth γ | Frequency ω |
|---|---:|---:|
| Gyaradax, open, full charge correction | 0.07748 | −0.49081 |
| Gyaradax, open with radial upwind | 0.06234 | −0.49131 |
| Gyaradax, cyclic | 0.22317 | −0.24273 |
| CGYRO, cyclic, radial upwind disabled | 0.19493 | −0.22384 |
| Gyaradax, cyclic with radial upwind | 0.15615 | −0.39242 |
| Gyaradax, cyclic with radial upwind and both geometry profiles matched | 0.14419 | −0.38521 |
| CGYRO, stock | 0.14609 | −0.39446 |

The closure changes which amplitudes return to the interval. Radial damping then attenuates those amplitudes by radial index and velocity. Its effect on growth is −0.0670 on the Gyaradax cyclic chain and −0.0151 on the open chain. Removing the term in CGYRO independently raises its growth by 0.0488 and makes its frequency less negative by 0.1706. Matching the two geometry profiles alone on the open Gyaradax chain gives growth 0.07628. Matching the cyclic closure and radial damping alone changes the growth gap to stock CGYRO from −0.06860 to +0.01006. Together with the two profiles the gap is −0.00190. These are rates selected by evolution from a slow-mode seed. On the 48-point grid the fully matched diagnostic selects $0.14451-0.38167i$, against CGYRO’s $0.14621-0.39321i$. Its kinetic residual is $4.1\times10^{-7}$ or less on both grids. The 48-point field overlaps are 0.9965 in φ and 0.99999 in A∥. These comparisons preserve a measurable frequency discrepancy. The three-turn cyclic problem is a code-comparison target. Its spectrum depends on the finite radial box. [Rates and residuals](../investigations/issue-201/results/3559-equation-slow.csv) · [Field profile overlaps](../investigations/issue-201/results/3559-equation-overlaps.csv)

#### Run the matched slow-mode benchmark

From the repository root, use the project JAX Python and the restricted 3559 exports on the shared work drive. Set `n=32` or `48` to select the spatial resolution.

```bash
lab=/system/user/publicwork/volkmann
n=32
/system/apps/userenv/volkmann/jax_env/bin/python -m investigations.issue-201.scripts.benchmark_3559 \
    "$lab/issue201.I85RLq/issue201/out_3559/config.yaml" \
    "$lab/issue201-refinement.GUo30C/grid$n" \
    "$lab/issue201-packet-scan.qK5taU/base$n" \
    "$lab/issue201-field-space.CuzIdg/bulk/slow-$n.npz"
```

The driver reads CGYRO's geometry and resolved radial-upwind setting, recomputes the Gyaradax field solve with the matched perpendicular wavenumber, and advances the supplied mixed-distribution seed under the cyclic operator. It uses the charge-weighted curvature square, with every triple wrapped through the phase connection. The table above used the neutral-to-charge correction, which has since been removed from the code; [its last version](/system/user/publicwork/volkmann/issue201-removed-prototypes/scripts/issue201_charge_filter.py) reproduces the table. The driver prints growth, signed frequency and relative kinetic residual at launch and after 40,000 RK4 steps at Δt = 0.002 in GKW units. With `--closure open` it uses the native open ends and internal triples instead. The phase-tiling regression and the work identity use an analytic grid and run independently of the lab exports with `python -m pytest -q tests/unit/test_issue201_cyclic.py`.

### The fast artifact and short-wave attenuation have a common stencil and different mechanisms

Freeze the centered coefficients, write $d=\Delta s$, and let $a_s=\mathrm{disp\_par}\,|\mathrm{dum2\_par}_s|$. The fourth difference contributes $-\nu_s f_s$ on a harmonic, with $\nu_s=16a_s\sin^4(kd/2)/(12d)$. If ion and electron charge perturbations are initially $+c$ and $-c$, their artificial charge rate is $(\nu_e-\nu_i)c$. Quasineutrality divides this by the local $L$. The electron damping speed is 57.49 times the ion speed on this deck. At the alternating grid mode the centered first derivative vanishes and the fourth difference is maximal. The actual eigenmode's signed work and four-row sensitivity tests below check that this charge source drives the native runaway. Positive instantaneous work by itself would be insufficient to identify an unstable eigenvalue.

The full charge correction cancels the neutral-to-charge block. The remaining fourth difference still damps the kinetic distribution at a rate scaling as $a_s k^4d^3/12$ at fixed resolved $k$. This separates the corrected short-wave attenuation from the native fast runaway. With both geometry profiles matched at 96 points, nominal dissipation still gives short-wave history errors of 42.1% and 33.0% against the 192-point CGYRO reference. Removing parallel dissipation gives 8.2% and 10.8%. The corresponding complex **endpoint** errors remain 57.9% and 62.8% at zero dissipation. The velocity-grid tests below trace the remaining short-wave error. The finite-resolution slow-frequency difference is a separate open question. [Short-wave fine reference](../investigations/issue-201/results/3559-equation-short-wave.csv)

The restricted decks, coefficient extraction, paired restarts and analysis are in the lab archive `/system/user/publicwork/volkmann/issue201-end-return.8Bh1PG`. Running its `repro.sh` with `ISSUE_GPU` set to a selected GPU UUID creates a fresh sibling directory. All coefficient substitutions here are diagnostics for the linear 3559 case.

### The eight-cycle packet phase mixes across the electron velocity grid

At one CGYRO time unit the original reference fields have decayed to 8.4% ($\phi$) and 10.7% ($A_\parallel$) of their peak spatial norms. This explains how an 8–11% history error can coexist with a 58–63% endpoint error. For the original comparison, fit the complex scalar $c=\langle b,a\rangle/\|b\|^2$ taking the reference profile $b$ into the Gyaradax profile $a$. The fitted phase offsets are −0.314 and −0.397 rad, respectively. Even after removing the fitted component, $\|a-cb\|/\|b\|$ is 0.488 and 0.476. The discrepancy has a substantial spatial component.

**Why the electron grid enters.** Locally freeze the angular streaming speed per thermal velocity, $C_s$, so that a carrier $e^{ik\theta}$ acquires the velocity-dependent phase $e^{-ikC_svt}$. At the evenly spaced Gyaradax nodes, the velocity moment is proportional to $\sum_j w_j f_j(0)e^{-ikC_sv_jt}$. The phases on adjacent nodes realign in magnitude and relative phase after

$$
t_{\rm rec}=\frac{2\pi}{|k C_s|\,\Delta v}.
$$

The local streaming coefficient and geometric angular spacing at the launch center give $|C_e|=13.29$ and $|C_i|=0.231$ in CGYRO time units. At $k=8$, $\Delta v=6/32$, the corresponding times are 0.315 and 18.1. The experiment runs to 1. The packet spans a range of angles and wavenumbers, and its mirror force, drift and fields evolve. These times predict a **scale** for loss of velocity resolution. They do not give an exact period for the field.

**Measure the velocity content that folds into the moment.** On a 128-node run take the velocity Fourier transform of the physical $f$ times its gyrocharge or current weight, summed over $\mu$ at each spatial point. The coarse 32 midpoint nodes lie at fine-grid indices $4j+1.5$. On those nodes Fourier harmonics $+32$ and $-32$ are constants. Their coherent contribution to the coarse moment of the trigonometric interpolant is $e^{3\pi i/4}\hat f_{32}+e^{-3\pi i/4}\hat f_{-32}$, with the quadrature weights included in $\hat f$. At the eight-cycle endpoint its spatial norm is **57.5% of the peak electron current moment**, versus **0.0018%** for the ion current, each normalized to its own peak. At four cycles per turn the electron value is 15.1%. This measures the first alias on an independently evolved fine distribution. The self-consistent coarse field response requires a separate evolution. [Velocity harmonics and field histories](../investigations/issue-201/results/3559-velocity-harmonics.csv)

![First electron current alias and magnetic field grid sensitivity during the two packet launches](../investigations/issue-201/results/3559-velocity-alias.png)

**Change one species in the coupled evolution.** Give each species its own $v_\parallel$ nodes, sum both species' charge and current moments, and assemble the mixed Ampère diagonal with each species' own quadrature. Both species then advance in the same fields. With identical grids this reproduces the ordinary solver's endpoint within $6\times10^{-8}$ relative, including a factor-of-two step difference. The table uses the analytic launch, matched drift and perpendicular wavenumber, open ends and zero parallel dissipation. Its common reference is CGYRO with 192 angular, 96 pitch and 24 energy points. The older reference used 32 pitch and 8 energy points.

| Gyaradax points per turn | Ion / electron $v_\parallel$ points | $\mu$ points | $\phi$ endpoint error | $A_\parallel$ endpoint error |
|---:|---:|---:|---:|---:|
| 96 | 32 / 32 | 8 | 58.7% | 62.2% |
| 96 | 64 / 32 | 8 | 58.7% | 62.2% |
| 96 | 32 / 64 | 8 | 20.0% | 18.3% |
| 96 | 64 / 64 | 8 | 20.0% | 18.3% |
| 96 | 128 / 128 | 8 | 18.4% | 24.7% |
| 192 | 128 / 128 | 8 | 11.3% | 14.5% |
| 192 | 128 / 128 | 16 | **4.19%** | **5.48%** |

Three interventions further locate the error. At 32 velocities per species, damp only the upper third of the electron velocity Fourier spectrum of $f$ with multiplier $-\sigma[\max(3|k_v|/k_{\rm Ny}-2,0)]^2$ in CGYRO time units. Endpoint errors fall to 23.3% and 29.2% at $\sigma=50$, and 17.0% and 21.9% at $\sigma=150$. This deliberately dissipative diagnostic tests the role of fine velocity structure. Conversely, keep 64 velocity nodes for moments and streaming but evaluate **only the electron mirror derivative** on stride-two neighbors, with the same zero-exterior rule and twice the spacing. Errors rise from 20.0% and 18.3% to 31.5% and 23.9%. The coarse mirror derivative contributes alongside velocity sampling. Finally, at 32 velocities per species, upgrading the angular derivative on the interior streaming and parallel electric-field rows from fourth to sixth order gives 51.2% and 50.0%. Changing just the closure and radial damping gives 58.5% and 61.9%. These interventions act on the same evolving state and their percentage effects need not add. [Endpoint and history controls](../investigations/issue-201/results/3559-velocity-endpoint.csv)

At the finest Gyaradax settings in the table the whole-history errors are **0.73% and 1.07%**. Halving the RK4 step moves either endpoint by less than $10^{-8}$ relative. At fixed 64 pitch and 16 energy points, doubling CGYRO's angular grid from 192 to 384 while halving its step moves the endpoints by 0.070% and 0.094%. Refining CGYRO's velocity grid from 64 × 16 to 96 × 24 at fixed 192 angular points moves them by **3.78% and 5.60%**. The original large endpoint error is attributable chiefly to underresolved electron parallel-velocity structure, with additional angular and magnetic-moment dependence. The final few percent are comparable to the measured change in the reference velocity quadrature. Assigning them to either code would require tighter convergence on both sides.

The short-wave drivers, restricted-deck runs, independent species-grid controls, Fourier measurements and replay script are archived at `/system/user/publicwork/volkmann/issue201-short-wave.i2djcl`. Set `ISSUE_GPU` and run `bash repro.sh` there to replay in a fresh sibling directory.

## How the parallel stencil drives the instability

The native fourth difference damps electrons and ions at different rates. Their perturbed gyroaveraged charges can initially cancel and then acquire a net charge under damping. Quasineutrality turns that charge into a potential perturbation. On the primary fast eigenmode at 32 points per turn, the distribution contribution to the amplitude growth rate from the stencil is −0.345 and the electrostatic contribution is +2.639. Together they supply +2.294 of the observed +2.607. The two outer rows at each end contribute negligibly to this mode. Tracking the native branch at fixed velocity resolution gives growth +0.254 at 38 points per turn and −0.132 at 39.

## A charge constraint on the centered rows

Write $\rho f$ for the local gyroaveraged charge moment in the field solve and $u_s=(Z_s/T_s)F_{Ms}J_{0s}$. Then $e=u/\rho u$ carries unit charge and $Pf=e\rho f$ is the orthogonal projection onto that response in the kinetic quadrature norm. For $f_n=(I-P)f$, the native damping $D$ produces charge $\rho D f_n$. A correction must carry the opposite charge. Its minimum-norm value is $-e\rho D f_n$, since any other correction with the same charge adds an orthogonal neutral component. The resulting operator is

$$
D_c = D-PD(I-P), \qquad \rho D_c(I-P)=0, \qquad D_cP=DP .
$$

The input projection uses the local geometry at each stencil neighbor. The output projection uses the receiving cell. The prototype applies this constraint on nonzonal centered five-point rows and retains the one-sided open-end updates. This is an ungated linear diagnostic. The companion investigation found sizable changes in nonlinear fluxes for ungated F2 variants with its end treatment.

For a constant-coefficient periodic interior, let $D=-A$ for a parallel Fourier harmonic, where $A$ is a nonnegative damping multiplier. Quasineutrality gives the energy conjugate $rPf+(I-P)f$ with $r\ge1$. Setting $X=A^{1/2}Pf$ and $Y=A^{1/2}(I-P)f$ gives the corrected damping work

$$
-r\|X\|^2-\|Y\|^2-\mathrm{Re}\langle Y,X\rangle
= -\|Y+X/2\|^2-(r-1/4)\|X\|^2\le0 .
$$

Variable geometry and the open ends remain outside this proof.

The checkpoint driver applies the five-point stencil directly to the neutral distribution. For the 3559 damping weight (`idisp=2`), the parallel-velocity sum can be taken before gathering the five neighbors. A separate factored implementation agreed with the direct correction to about $10^{-15}$ on the checkpoint and a random complex state. Median warmed FP64 RK4 times on one H200 were 44.4 µs native, 62.6 µs factored and 2,461 µs for the direct prototype, for one linear harmonic. Production nonlinear cost remains unmeasured.

## What the matched runs establish

All rates below use GKW time units and frequency sign, $\lambda=\gamma+i\omega$. The CGYRO calculation matches the signed midplane radial wavenumber and the three-turn domain. Converting its rates uses the factor $1.9732662/\sqrt{2}$ and reverses the frequency sign. Field overlaps are normalized complex inner products in magnitude, evaluated separately for each field on the common angular interval.

| Slow mode | Points per turn | Growth γ | Frequency ω | φ overlap with CGYRO | A∥ overlap |
|---|---:|---:|---:|---:|---:|
| CGYRO reference | 32 | 0.14609 | −0.39447 | 1 | 1 |
| Native Gyaradax | 32 | 0.07561 | −0.49788 | 0.967 | 0.979 |
| Corrected Gyaradax | 32 | 0.07748 | −0.49081 | 0.969 | 0.988 |
| Corrected Gyaradax | 48 | 0.07544 | −0.49675 | 0.973 | 0.988 |

Two different continuations distinguish suppression of the fast artifact from the slow-rate discrepancy.

1. **Introduce the charge correction at fixed native damping.** The two fast branches start at +2.607 and +1.922. Both decay by 6% correction on the coarse grid. At full strength, a restart from the original fast checkpoint selects the slow mode with γ = 0.07749 and ω = −0.49077 at time 128. The slow mode remains growing on both grids. Earlier characteristic damping reversed its growth (−0.05204) and reduced its φ overlap to 0.180. An empirical sixth difference suppressed both fast branches with a 0.114% shift in slow growth on the original mesh, but admitted positive free-energy work. [Branch continuations and direct eigenpair residuals](../investigations/issue-201/results/3559-charge-branches.csv)
2. **Scale the entire corrected parallel dissipation.** On the 32-point grid the same slow branch gives γ = 0.07748 at nominal strength, 0.06041 at half and 0.03640 at one quarter. It enters decay at weak damping and reaches +0.00014 at zero. Adjacent kinetic eigenvector overlaps exceed 0.97 throughout. Reducing this coefficient widens the growth-rate discrepancy with the stated CGYRO reference. [Dissipation scan](../investigations/issue-201/results/3559-dissipation-scan.csv)

The potential and vector potential have similar profiles across codes, but the slow rate depends on the three-turn boundary conditions and the velocity quadratures differ. A zero-angle decaying control agreed in both complex fields to within 2% one CGYRO time unit after restart. On the actual finite-angle checkpoint the transfer recovered φ and A∥ to within 0.8% on the finer Gyaradax velocity grid. Instantaneous field derivatives were much more sensitive to transfer and CGYRO timestep. The late-time growth and frequency give the more robust comparison. Saturated transport and quantitative slow-mode agreement remain open.

### Transient agreement away from the slow mode

On the driven three-turn deck, launch a Gaussian packet centered at geometric angle 1.7 radians with width 0.85 radians and carrier 1 or 8 cycles per turn. Both species receive the same even density perturbation. Electrons also receive a parallel-velocity-odd perturbation in phase quadrature. Each CGYRO calculation starts from this prescribed kinetic state. Transfer it to the corresponding Gyaradax grid using the even-$H$, odd-$g$ split and evolve it with the full centered-row charge removal and native end rows. The initial complex fields agree within 0.14% for potential and 0.63% for vector potential in all four pairs.

Compare 100 complex field profiles at equal physical times from 0.01 to 1 CGYRO time unit. The error is the norm of the difference over angle and time divided by the norm of the corresponding CGYRO field history. No amplitude or phase is fitted. The fraction of the CGYRO field norm outside the late-time slow spatial profile is at least 0.90 for the smooth packet and 0.996 for the shorter wave, using a separate complex projection at each time and for each field.

| Carrier cycles per turn | Points per turn | Corrected φ error | Corrected A∥ error | Native φ error | Native A∥ error |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 18.6% | 34.5% | 227% | 458% |
| 1 | 48 | 15.8% | 31.4% | 61.3% | 163% |
| 8 | 32 | 95.4% | 93.0% | 34,038% | 29,139% |
| 8 | 48 | 83.0% | 78.0% | 5,112% | 11,447% |

Halving the timestep changed each field history by less than 0.07% within either code. Sampling the analytic distribution directly on Gyaradax nodes, including the velocity tail, moved the corrected history by at most 0.64% of the reference norm. At 48 points the corrected short-wave histories have 31% and 43% of the respective CGYRO norms. CGYRO’s own 32-to-48 differences reach 69% and 86% on the short packet, versus 0.85% and 0.89% on the smooth packet. The short-wave discrepancies on these grids therefore contain substantial spatial-resolution dependence. Individual damped eigenvalues remain unmeasured. [Transient errors and controls](../investigations/issue-201/results/3559-packet-agreement.csv) · [Within-code refinement](../investigations/issue-201/results/3559-packet-refinement.csv)

The lab archive `/system/user/publicwork/volkmann/issue201-packets.8Vd5Na` contains the raw restarts, field histories and scripts. Running `bash reproduce.sh` there creates a fresh experiment directory on the shared work drive.

### Which coefficient attenuates the packets?

The follow-up varies the fraction of centered-row charge removal at fixed native parallel dissipation ($\mathrm{disp\_par}=2$), then varies the whole parallel dissipation with full charge removal. Each run uses the same transferred initial state within a grid and carrier. The four angular grids have 32, 48, 64 and 96 points per turn. The packet carriers are 1, 4 and 8 cycles per turn. The endpoint ratio divides the Gyaradax field norm by the matching CGYRO norm at one CGYRO time unit. The history error compares 100 complex profiles at equal times, with the CGYRO history norm in the denominator.

| Carrier | Charge removal | Parallel dissipation / nominal | Final φ / CGYRO | Final A∥ / CGYRO | φ history error | A∥ history error |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100% | 1 | 0.951 | 0.799 | 15.8% | 31.4% |
| 1 | 100% | 0 | 0.968 | 0.803 | 15.2% | 30.1% |
| 4 | 100% | 1 | 0.519 | 0.530 | 39.0% | 39.0% |
| 4 | 100% | 0.25 | 0.796 | 0.705 | 18.7% | 26.3% |
| 4 | 100% | 0 | 1.013 | 0.852 | 11.8% | 22.0% |
| 8 | 100% | 1 | 0.084 | 0.098 | 83.0% | 78.0% |
| 8 | 100% | 0.25 | 0.282 | 0.295 | 57.2% | 53.0% |
| 8 | 100% | 0 | 1.501 | 1.344 | 44.3% | 56.7% |
| 8 | 98% | 1 | 0.086 | 0.102 | 97.8% | 114.3% |
| 8 | 6% | 1 | 9.569 | 53.137 | 4,051% | 9,665% |

All rows in the table use 48 points per turn. At zero parallel dissipation the charge correction also vanishes. The intermediate packet gives the clearest evidence for excess parallel dissipation. Its CGYRO history changes by at most 1.4% between 48 and 64 points, and halving or quartering the Gyaradax coefficient moves both fields toward CGYRO. The eight-cycle response is more sensitive to angular resolution. At nominal dissipation its endpoint ratios rise to 0.448 and 0.475 on the 96-point grid. Reducing the charge removal alone produces large complex-field errors even when the two identified fast modes decay. At 6% correction the primary and secondary eigenvalues on the 48-point grid have real parts −10.429 and −7.386 in GKW units. The two modes were continued at fixed correction through 32, 36, 40, 44 and 48 points per turn. Neighboring kinetic overlaps exceeded 0.975 and all relative residuals were below $7\times10^{-13}$. Continuing at 48 points to 9% correction gives growth −14.024 and −9.440, with endpoint relative residuals below $3\times10^{-12}$. The eight-cycle packet then ends at 8.08 and 55.34 times the CGYRO field norms. This establishes that a large transient field error can coexist with decay of both modes. It gives no spectral bound on the rest of the operator. [Eigenvalue continuation](../investigations/issue-201/results/3559-packet-fast-branches.csv)

The short packet now has an angularly refined CGYRO reference. Increasing CGYRO from 128 to 192 points per turn changes its complex φ and A∥ histories by 0.091% and 0.144%. On the 96-point Gyaradax grid the nominal, half, quarter and zero dissipation runs give the following comparison to that same 192-point reference.

| Parallel dissipation / nominal | Final φ / CGYRO | Final A∥ / CGYRO | φ history error | A∥ history error |
|---:|---:|---:|---:|---:|
| 1 | 0.450 | 0.478 | 43.1% | 36.0% |
| 0.5 | 0.587 | 0.606 | 29.5% | 26.2% |
| 0.25 | 0.715 | 0.737 | 19.5% | 20.5% |
| 0 | 1.054 | 1.075 | 11.6% | 17.5% |

The nominal parallel dissipation accounts for much of the short-wave attenuation at this resolution. At zero dissipation the endpoint norms come within 8% of CGYRO while the complex endpoint errors are still 55% and 60%. Endpoint amplitude recovery alone therefore overstates the agreement. By comparison, at 48 points per turn the smooth A∥ endpoint moves only from 0.799 to 0.803 when parallel dissipation is removed. Doubling both velocity-grid dimensions in each code gives 0.792 with nominal dissipation. Across all three packets this refinement changes complex histories by at most 1.55% in CGYRO and 1.22% in Gyaradax. Halving the CGYRO timestep at 96 points changes all histories by less than 0.016%. The tested Gyaradax timestep halvings change the histories by less than $10^{-6}$ of the reference norm. [Fine-reference comparisons](../investigations/issue-201/results/3559-packet-fine-reference.csv) · [CGYRO angular and timestep controls](../investigations/issue-201/results/3559-packet-cgyro-controls.csv) · [Velocity refinement](../investigations/issue-201/results/3559-packet-velocity.csv) · [Gyaradax timestep checks](../investigations/issue-201/results/3559-packet-step.csv)

The existing slow-mode scan on the 32-point grid shows the other consequence of reducing dissipation. Quarter strength lowers slow growth from 0.07748 to 0.03640, farther from the CGYRO value of 0.14609. These linear probes establish a tradeoff between short-wave fidelity and slow growth on this deck. They leave a production coefficient and nonlinear transport uncalibrated.

![Packet endpoints and complex history errors](../investigations/issue-201/results/3559-packet-scan.png)

[Packet measurements](../investigations/issue-201/results/3559-packet-scan.csv) · [Spatial refinement](../investigations/issue-201/results/3559-packet-grid.csv)

A separate seed placed complex random perturbations across the kinetic grid, weighted by the Maxwellian, and evolved for ten GKW time units. At 32 points the native control gives a late log-amplitude slope of +2.612 in both fields over times 8–10. Across all tested grids and positive correction fractions in the noise scan, the absolute slopes over that same window stayed below 0.24. A single noise trajectory tests for a readily excited runaway over this interval. [Noise histories summarized by field](../investigations/issue-201/results/3559-packet-noise.csv)

The raw restarts, complex histories and experiment drivers are in the lab archive `/system/user/publicwork/volkmann/issue201-packet-scan.qK5taU`. Its `reproduce.sh` creates a fresh run directory using the earlier lab inputs. Set `PACKET_GPU` to the selected device.

## Retaining the inverse free-energy weight

For the two-field kinetic solve, write $S=\rho u$ and $L=-\mathrm{phi\_diag}>0$. Since $\phi=\rho f/L$, the free-energy conjugate $f+u\phi$ multiplies the charge component by $r=1+S/L$. The diagnostic retains $t=1/r=L/(L+S)$ of the neutral-to-charge coupling at each receiving centered row. The native end rows are unchanged. On the 32-point grid, $t$ ranges from 0.00179 to 0.33246 with median 0.17499. For frozen coefficients and a self-adjoint native damping operator $D\preceq0$, $K=I+(r-1)P$ gives $KD_{1/r}=D+(r-1)PDP\preceq0$.

The eigenvalue calculation continued each previously identified fully corrected branch to local $1/r$, verifying the full kinetic residual against the JAX right-hand side. Rates use GKW units.

| Branch | Points per turn | Growth at $t=0$ | Growth at $t=1/r$ | Frequency at $t=1/r$ |
|---|---:|---:|---:|---:|
| Primary fast | 32 | −19.24189 | −19.41167 | −46.19512 |
| Secondary fast | 32 | −13.03323 | −12.97469 | −30.21984 |
| Slow | 32 | +0.07748 | +0.07711 | −0.49085 |
| Slow | 48 | +0.07544 | +0.07527 | −0.49692 |

The four endpoint relative residuals were below $5.1\times10^{-11}$. The matched CGYRO slow growth is +0.14609. Independently, restarting the native fast checkpoint with the repository driver and `--inverse-r` gave $\gamma=0.07712$, $\omega=-0.49081$ and relative potential residual $1.30\times10^{-5}$ at time 128. The eigenvalue continuation used the archived 3559 solver with exact grid spacing. The repository checkpoint driver reads the spacing from the rounded exported grid. [Continued eigenvalues and overlaps](../investigations/issue-201/results/3559-inverse-r-branches.csv) · [Checkpoint trajectory](../investigations/issue-201/results/3559-inverse-r-restart.csv)

**The assembled stencil admits positive free-energy work.** On the 32-point grid, take perturbations $f_s=u_s a_s(s)$ with independent real spatial envelopes for each species. These states are even in parallel velocity, so $A_\parallel=0$. On this subspace maximize the signed damping work $\mathrm{Re}\langle f+u\phi,D_{1/r}f\rangle_{\rm kin}/(2W)$ as a symmetric generalized eigenproblem, then evaluate the maximizing state directly with JAX. The result is +37.2012, of which +36.0233 comes from the four end rows. Repeating the maximization with both species envelopes fixed to zero on those four cells still gives **+0.22966**, entirely on centered rows. Changing just the output on the end rows cannot eliminate this second counterexample. Both numbers are instantaneous work rates. They bound the maximum from below over the full kinetic space. Applying the saved states with the current repository grid loader gives +37.1893 and +0.22958. [Spatial envelopes for both positive-work states](../investigations/issue-201/results/3559-inverse-r-work-states.csv)

## Where the native fast branches respond to charge removal

On the 96-cell chain (32 points per turn), write $L(\alpha)=L(0)+\alpha E$. Here $E$ subtracts $PD(I-P)$ on centered receiving rows, acting on the physical $f$ obtained from the evolved $g$. For native right and left eigenvectors $v,w$, a change confined to receiving cell $i$ has sensitivity $w^* E_i v/(w^*v)$. Summing over the chain gives the derivative of the full kinetic eigenvalue. The left eigenvector uses the adjoint in the same packed coordinates as the right eigenvector.

| Native branch | $d\gamma/d\alpha$ | $d\omega/d\alpha$ | Growth, native | Growth, 6% removal on cells 56–59 | Growth, 6% removal on complementary centered rows |
|---|---:|---:|---:|---:|---:|
| Primary fast | −80.94875 | +27.44820 | +2.60704 | −2.30888 | +2.60597 |
| Secondary fast | −52.44756 | +18.97110 | +1.92177 | −1.52057 | +2.06407 |
| Slow | −0.010305 | +0.009570 | +0.07561 | +0.07589 | +0.07497 |

Cells 56–59 (zero based, geometric angle 1.42 to 2.03 radians) contain 99.5% and 92.9% of the sums of absolute rowwise growth sensitivities for the two fast branches. They are the four smallest polarization coefficients in this deck. The charge-to-potential gain peaks at cell 58. Keeping the stencil inputs intact, we changed only the **receiving** rows in each control and followed each eigenpair to $\alpha=0.06$ in steps of 0.02. The agreement with the localization predicted at zero gives a finite-perturbation test on the same deck. The chosen row numbers depend on this geometry. [Rows, polarization and inverse weight](../investigations/issue-201/results/3559-sensitivity-rows.csv) · [Masked controls](../investigations/issue-201/results/3559-sensitivity-controls.csv)

Native left and right relative residuals were below $7\times10^{-13}$. Symmetric differences at $h=0.0002$ and $0.0001$ independently checked the complex derivatives. At the finer step the largest absolute component error was $5.2\times10^{-7}$ and all perturbed eigenvectors had kinetic overlap above 0.99999999 with the native seed. The table gives derivatives per unit removal fraction. [Adjoint derivatives](../investigations/issue-201/results/3559-native-sensitivity.csv) · [Perturbed eigenvalues](../investigations/issue-201/results/3559-sensitivity-differences.csv)

## A whole-chain operator with the frozen inverse-weight stencil

Let $B$ take the undivided second difference on each three-cell interval lying inside the open chain. All 94 intervals enter on the 96-cell grid. Let $M$ be the diagonal kinetic quadrature and let $J$ sample $M\,\texttt{disp_par}\,|\texttt{dum2_par}|/(12\Delta s)$ at each interval center. With $K=I+(r-1)P$, $R=\sqrt{r-1}\,P$, define

$$
D_0=-M^{-1} B^* J B,\qquad
D_*f=K^{-1}(D_0+R D_0 R)f.
$$

Here $D_*f$ is added to $\dot g$ and $Kf=f+u\phi$ is its energy conjugate. Since $R$ is self-adjoint in $M$, the exact work is $-\|Bf\|_J^2-\|BRf\|_J^2$. Restricting $B$ to internal triples selects the end closure. With frozen coefficients the centered action equals the previous $1/r$ stencil, including species-dependent damping. A periodic two-species action check gave a relative difference of $4.1\times10^{-15}$. The assembled sparse full operator agreed with an independent JAX action on a random complex state to relative tolerance $2\times10^{-12}$ on both grids.

* On the two saved positive-work states the new signed work rates were −11.26145 and −0.15224. The previous rates were +37.2012 and +0.22966.
* The frozen interior symbol contains $16\sin^4(k\Delta s/2)/\Delta s$, which vanishes as $\Delta s^3$ at fixed physical wavenumber. As a variable-geometry check, take $f_s=u_s a_s\exp(2\pi i s)$ with species amplitudes $(1,1/2)$ in the three-turn coordinate. Its measured loss divided by $2W$ falls from 0.25950 to 0.08393 to 0.03659 at 32, 48 and 64 points per turn. This checks integrated work on one smooth state. [Refinement data](../investigations/issue-201/results/3559-square-smooth.csv)
* Straight-line continuation from the previous $1/r$ stencil to $D_*$ gives fast-branch growth rates of −17.62314 and −12.77676 on 32 points. The slow branch enters decay on both grids. Its endpoint is $-0.03247-0.36010i$ at 32 and $-0.03445-0.36072i$ at 48. At the start of the 32-point continuation the four outermost output rows account for $-0.06479$ of the total growth slope $-0.06688$. The symmetric finite-difference check of the total complex slope agreed to relative error $3.1\times10^{-7}$. Replacing only the four end output rows gives slow growth -0.03265 at full replacement. Replacing only the 92 centered output rows gives +0.07606, starting from +0.07711. These two diagnostic row substitutions isolate the effect of the closure. The whole-chain proof applies to the fully assembled square. [Complementary end-row controls](../investigations/issue-201/results/3559-square-boundary-controls.csv) [Tracked branches](../investigations/issue-201/results/3559-square-branches.csv) · [Initial slow-mode sensitivities](../investigations/issue-201/results/3559-square-slow-sensitivity.csv)

The archived FP64 solver and exact grid spacing were used throughout. On the lab hosts, the drivers and logs are in `/system/user/publicwork/volkmann/issue201-operator.DUBY9I`. From that directory run `bash run.sh sensitivity 32 .001`, then `bash run.sh localized 32 .001` for the complementary masks. For the square use `bash run.sh square 32 .001 slow` (also `fast` and `second`), then `bash run.sh square 48 .001 slow`. The blend parameter for the square is distinct from the native removal fraction $\alpha$.

## Streaming and dissipation at a zero-inflow boundary

To test whether the slow-mode decay comes from pairing the dissipation square with the native one-sided streaming rows, keep the square and replace just the first two and last two rows of distribution streaming and the parallel electric-field derivative. Use the nearest cell as the face trace, with zero exterior data for the incoming particle velocities. Write $U=\texttt{upar}$ in the RHS sign convention, $F=(Z/T)F_0$, $\psi=J_0\phi$, and $h=f+F\psi$. The trial spatial update is

$$
L_s=U Q f+UF Q\psi-\frac{|U|}{2\Delta s}E h .
$$

Here $E$ selects the first and last cell. The real skew matrix $Q$ has the native centered fourth-order derivative in its interior. In units of $1/\Delta s$ its upper off-diagonals are $8/12$ and $-1/12$. Set the first and last nearest-neighbor links to $7/12$ and fill the lower triangle by antisymmetry. This gives $Q\boldsymbol{1}=(e_0-e_{N-1})/(2\Delta s)$, so the diagonal face term cancels the constant-state derivative at outflow and penalizes a nonzero interior trace at inflow. This is a cell-trace choice of zero-inflow closure.

With kinetic quadrature $M$, set $A=MU$ and $[A,Q]=AQ-QA$. Skew symmetry gives the following exact real work for spatial streaming plus the square from the preceding section:

$$
\mathrm{Re}\langle h,M(L_s+D_*f)\rangle =
-\sum_{\rm ends}\frac{M |U| |h|^2}{2\Delta s}
-\|Bf\|_J^2-\|BRf\|_J^2
+\tfrac12\mathrm{Re}\langle h,[A,Q]h\rangle
+\mathrm{Re}\langle h,A[F,Q]\psi\rangle .
$$

The three explicit losses have fixed sign. The last two terms account for the variation of the quadrature, streaming speed and Maxwellian along the chain. We evaluated them separately and included the original trapping and gradient terms in the full eigenmode budget.

| Points per turn | Slow growth with original $1/r$ ends | Square with native streaming ends | Square with zero-inflow streaming ends | Frequency with zero inflow |
|---:|---:|---:|---:|---:|
| 32 | +0.07711 | −0.03247 | −0.03183 | −0.35977 |
| 48 | +0.07527 | −0.03445 | −0.03374 | −0.36066 |

The last two growth columns isolate the streaming closure at fixed dissipation. With zero inflow, the two fast branches ended at −18.28798 and −13.62037 on the 32-point grid. We tracked all four eigenpairs from the original $1/r$ operator. Adjacent weighted kinetic overlaps exceeded 0.975, and the largest relative residual against a separate stencil action was $1.25\times10^{-10}$. [Branch tracks and endpoint budgets](../investigations/issue-201/results/3559-characteristic-branches.csv)

Applying the complete trial operator to the **original** slow eigenstate gives positive instantaneous growth of +0.00638 (32) and +0.01798 (48). The streaming change and the dissipation change each remove about 0.03 on those fixed states. The negative eigenvalue requires the mode shape to respond. On the 32-point trial eigenmode the outgoing flux contributes −0.41120, the incoming-trace penalty −0.00086, the square −0.05654 and the gradient drive +0.43580. On 48 points these become −0.15135, −0.00014, −0.08826 and +0.15825. The incoming penalty is small on both final states. The large changes in normalized drive and outgoing flux with refinement leave convergence of the slow-mode energy budget open. The potential overlap with CGYRO also falls from 0.970 to 0.934 (32) and from 0.973 to 0.890 (48). [Same-state work and field overlaps](../investigations/issue-201/results/3559-characteristic-budget.csv)

This closure fails the growing slow-mode test. The CGYRO reference connects the radial indices cyclically, whereas the trial imposes zero inflow at the ends of the three-turn chain. The spectral consistency condition below gives a way to distinguish the effect of the boundary from an interior discretization error. [Chain topology](../investigations/issue-201/MATH.md#6-parallel-boundary-conditions-and-chains)

The archived driver directory named above contains copies of the [closure and continuation script](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/characteristic_ends.py) and the [same-state work diagnostic](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/characteristic_budget.py), which compared against the inverse-weight operator and has been removed from the code. From there run `bash run.sh characteristic_ends 32 .001 slow` (also `fast` and `second`), and repeat the slow branch at 48. Run `bash run.sh characteristic_budget 32 .001 slow` and its 48-point counterpart after the continuations.

## Why the energy proof leaves the slow eigenvalue undetermined

The two-field free-energy identity gives an exact design condition on artificial damping. With $H=Kf$ and kinetic quadrature $M$, the square satisfies
$\operatorname{Re}(H^* M D_* f)=-\|Bf\|_J^2-\|BRf\|_J^2$ for **every** state, including states supported at an end. This repairs a real defect in the frozen-coefficient argument. Freezing $P,r,M$ makes them commute with spatial differences, and periodic summation removes the boundary form. Both operations discard terms in the assembled operator. The inverse-weight stencil admits positive work even on the witness that vanishes on the four outer rows. A boundary-only repair would leave that counterexample intact.

### Which boundary condition entered the derivation?

The choice to include only internal triples in $B$ was an extra boundary assumption. One can see its effect on the simplest possible trace. Freeze the geometry at the left face and continue a velocity vector $f_b$ constantly into the first few cells. Then $Bf=BRf=0$ there. The trial square produces zero end update. In the original inverse-weight operator the end rows retain the native damping. For an incoming particle velocity, write $a=\texttt{disp_par}\,|\texttt{dum2_par}|$ and $d=\Delta s$. The first two rows act as

$$
(D_{\rm old} f)_0=\frac{a}{d}(f_1-2f_0),\qquad
(D_{\rm old} f)_1=\frac{a}{12d}(4f_0-6f_1+4f_2-f_3).
$$

Their constant-trace outputs are $-a f_b/d$ and $+a f_b/(12d)$. At a right inflow the indices reverse. The two outgoing rows of native damping vanish. Thus two operators with the *same frozen interior symbol* differ by order $1/d$ on an admissible discrete test vector at the end. For a smooth extension with a nonzero incoming trace the first row retains that leading difference. Whether a physical eigenfunction has such a trace is a separate boundary question. The calculation identifies a term that the interior Fourier argument cannot see. It does not infer a continuum boundary condition by imposing the damping rows in isolation. [Native fourth-difference rows](../gyaradax/operators/stencils.py) · [Square and end-row controls](#a-whole-chain-operator-with-the-frozen-inverse-weight-stencil)

### Which projection measures the change in the slow rate?

Let $L_0$ denote the full inverse-weight generator and $L_1$ the full square plus zero-inflow generator, both acting on the evolved $g$ after field elimination. Write $L_1 v_1=\lambda_1 v_1$ and $w_0^* L_0=\lambda_0 w_0^*$. Multiplying these equations by the opposite vector and subtracting gives the exact finite-displacement identity, provided $w_0^*v_1\ne0$,

$$
\lambda_1-\lambda_0=\frac{w_0^*(L_1-L_0)v_1}{w_0^*v_1}.
$$

The numerator pairs the **original left slow eigenvector** with the defect on the **final right slow eigenvector**. Work on a given state instead pairs the right-hand side with that state's energy conjugate. No identity in the derivation makes these two tests equivalent. For a simple eigenvalue the infinitesimal version uses the original right vector as well, giving $\lambda'(0)=w_0^* L'(0)v_0/(w_0^*v_0)$. A small right residual verifies the eigenpair of the matrix that was assembled. Agreement with a target eigenvalue additionally requires control of the operator defect and of the left-right pairing. [Simple-eigenvalue perturbation theory](https://arxiv.org/abs/1903.00785)

Splitting $L_1-L_0$ by term and receiving row in the finite identity gives the following signed contributions. Each entry gives $(\Delta\gamma,\Delta\omega)$ in GKW units. All columns use the same pair $(w_0,v_1)$, so the contributions add even for a large change.

| Points per turn | Damping on four end rows | Damping on remaining rows | Streaming and parallel electric field on end rows | Full eigenvalue displacement |
|---:|---:|---:|---:|---:|
| 32 | (−0.09942, +0.12454) | (−0.00123, +0.00251) | (−0.00830, +0.00402) | (−0.10894, +0.13108) |
| 48 | (−0.09786, +0.12781) | (+0.00017, +0.00198) | (−0.01132, +0.00646) | (−0.10901, +0.13626) |

The constant-trace calculation predicts a more specific test. With $d_{ij}$ the actual native damping coefficients (including mesh spacing), decompose each end row exactly as $(D_{\rm old}f)_i=(\sum_j d_{ij}) f_i+\sum_j d_{ij}(f_j-f_i)$. The first term is what this row sees on a locally constant continuation of its own $f_i$. Evaluate the defect from removing that term on the full final mode, with its actual variable geometry. Its contribution alone is $-0.10013+0.11904i$ at 32 points and $-0.10372+0.11667i$ at 48. All other changes to the end damping together give $+0.00071+0.00550i$ and $+0.00586+0.01115i$. This locates a leading finite spectral effect in the native response to incoming trace values. It does not establish that this response represents the physical exterior. The 32-point control that replaces only those four damping rows also reproduces the growth reversal independently. The smaller shift obtained by changing streaming *after* installing the square is a different quantity, since that comparison uses a different pair of eigenvectors. These identities attribute the displacement between two Gyaradax operators. The original slow mode already differed from the CGYRO reference before the square was introduced. [Finite defect contributions](../investigations/issue-201/results/3559-slow-mode-defect.csv) · [Independent row substitutions](../investigations/issue-201/results/3559-square-boundary-controls.csv)

### A target spectral problem on an extended chain

For a ballooning mode localized along an extended chain, take the infinite-chain kinetic-field operator, with decay or the appropriate radiation condition at infinity, as the proposed physical target. Localization and isolation of the branch are assumptions to verify. The finite three-turn CGYRO calculation instead supplies a specific cyclic comparison problem with radial upwinding ($N_{\rm radial}=3$, $\texttt{UP_RADIAL}=1$). Agreement with its growth rate and convergence to an infinite-chain rate are distinct claims.

There is a boundary condition derivable from the proposed target. Partition a longer chain into the retained three turns $I$ and exterior $E$, using the same interior coefficients, velocity quadrature and field solve. Away from poles of the exterior resolvent, eliminating $v_E$ gives

$$
v_E=(\lambda I_E-L_{EE})^{-1}L_{EI}v_I,\qquad
\lambda v_I=[L_{II}+\Sigma_E(\lambda)]v_I,\qquad
\Sigma_E(\lambda)=L_{IE}(\lambda I_E-L_{EE})^{-1}L_{EI}.
$$

This is the exact return from the exterior, including phase and velocity dependence. An energy inequality alone admits many different returns. For a candidate three-turn matrix $L_h$ with left slow eigenvector $w_h$, apply its adjoint to this reduced equation at the reference eigenpair. The predicted complex error satisfies

$$
(\lambda_h-\lambda)\,w_h^*v_I
=w_h^*\big[L_h-L_{II}-\Sigma_E(\lambda)\big]v_I .
$$

### What comes back from the omitted turns?

On deck 3559 we placed the characteristic streaming closure and negative-square damping at the outer ends of chains ranging from three to eleven turns in steps of two. Each grid uses 32 cells per turn, the same $32\times8$ velocity quadrature and the same kinetic and electromagnetic operators. Longer GKW exports preserve the sheared geometry, including the signed midplane radial wavenumber. A random-vector comparison on the common interval, excluding four cells at either end, gave relative operator differences below $8\times10^{-15}$. The three-turn solve recovered the archived characteristic eigenvalue. We tracked its slow branch by the normalized complex overlap of $\sqrt{w}g$ on the central three turns, searching around three shifts at each extent. At nine and eleven turns the best central overlaps against the preceding mode were 0.99847 and 0.99933. Ranking the candidates across the entire preceding domain independently selected the same modes, with overlaps of 0.99663 and 0.99833 against runners-up of 0.57596 and 0.83142. The largest selected right-eigenpair residual against the direct kinetic-field action was $9.2\times10^{-11}$ relative.

The table uses GKW units. Each signed pair is $(\Delta\gamma,\Delta\omega)$ for **three turns minus the longer chain**. To obtain the retained-row term we set the exterior state to zero, apply the longer operator, restrict to the central interval and subtract that action from the three-turn action. For the exterior term we apply the longer operator to the exterior state alone and take the negative of its restricted action. Both use the same three-turn left eigenvector and divide by $w_h^*v_I$. The normalized absolute pairing ranged from 0.0291 to 0.0303 across the four projections.

| Turns | Slow rate $(\gamma,\omega)$ | Retained rows | Exterior feedback | Net displacement |
|---:|---:|---:|---:|---:|
| 3 | (−0.03183, −0.35977) | | | |
| 5 | (−0.02809, −0.36223) | (−0.02435, +0.07405) | (+0.02061, −0.07159) | (−0.00374, +0.00246) |
| 7 | (−0.02432, −0.35866) | (−0.02830, +0.09506) | (+0.02079, −0.09617) | (−0.00750, −0.00111) |
| 9 | (−0.02272, −0.36499) | (−0.02322, +0.06545) | (+0.01410, −0.06022) | (−0.00911, +0.00522) |
| 11 | (−0.01651, −0.36327) | (−0.01172, +0.07969) | (−0.00361, −0.07619) | (−0.01532, +0.00350) |

The two projections reconstruct the observed complex error to within $7.3\times10^{-13}$. The central shape persists across these extents. The small net frequency shift results from cancellation between the retained-row change and the exterior feedback. From seven to nine turns growth increased by 0.00161, then from nine to eleven by 0.00621, the largest increment in the scan. The exterior growth contribution changed sign at eleven turns. Its frequency contribution moved back from −0.06022 to −0.07619. The newly added pair of turns contained 0.78% of $\sum w|g|^2$ at both nine and eleven turns, while the total fraction outside the central three increased from 2.41% to 3.20%. These are fractions of the weighted distribution norm squared. The branch is damped at every tested extent. The measured increments and tail fractions leave the limiting rate, including its sign, and the projected boundary response unresolved. Comparison with cyclic CGYRO requires a separate topology and radial-damping control. [Numerical results](../investigations/issue-201/results/3559-exterior-return.csv) · [Reproduction command and diagnostic](../investigations/issue-201/scripts/exterior_return.py)

The [finite-defect diagnostic](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/slow_mode_defect.py), removed from the code with the inverse-weight operator it starts from, runs in the same archived environment as the continuation. Run `bash run.sh slow_mode_defect 32 .001 slow` and its 48-point counterpart. It checks both endpoint eigenpairs and reconstructs their complex displacement from independent operator actions.

## Incoming characteristics after the two-field solve

Assume a finite open interval with homogeneous incoming **characteristic** data. This specifies one local boundary-value problem. An exterior that sends a disturbance back into the interval supplies different data. The following calculation tests the local problem at fixed velocity quadrature for a nonzonal harmonic with kinetic ions and electrons, positive polarization and finite perpendicular wavenumber.

At each position write the solver's Ampère moment as $A_\parallel=a^*g$, the mixed-variable conversion as $f=g+b A_\parallel$ and quasineutrality as $\phi=\rho f/L$. Here $b$ is the signed Gyaradax `g2f_factor`, $L=-\texttt{phi_diag}$, $u=FJ_0$ and $F=(Z/T)F_M$. The symmetric velocity grid gives $\rho b=0$. Hence the energy conjugate is

$$
h=f+u\phi=H g,\qquad H=I+b a^*+u\rho/L.
$$

With the local kinetic weight $M$, the energy density is $g^*MHg/2$. In the coordinates $M^{1/2}g$, the matrix $T=M^{1/2}H M^{-1/2}$ is Hermitian positive definite. The charge and current responses are orthogonal by parity. Their eigenvalues are $1+\rho u/L$ and $1+a^*b=k_\perp^2/\texttt{apar_diag}$, respectively. The other eigenvalues equal one. Both field solves enter the normal modes even though $A_\parallel$ does not appear explicitly in the parallel derivative on $f$.

The parallel equation reads $g_t=U(h'-F'\psi)$, with $\psi=J_0\phi$, $U=\texttt{upar}$ and prime denoting a spatial derivative. At a face with outward normal $n=\pm1$, diagonalize

$$
nT^{1/2}U T^{1/2}=V\Lambda V^*,\qquad z=V^* T^{1/2}M^{1/2}g.
$$

The RHS uses a **plus** derivative, so positive eigenvalues of this outward-normal matrix are incoming. Homogeneous inflow is $z_{\Lambda>0}=0$. In general this imposes linear relations between velocity bins in $g$. Integration by parts gives the parallel energy rate

$$
\sum_b \tfrac12 z_b^*\Lambda_b z_b
-\int \left(\tfrac12 h^*(MU)'h+\operatorname{Re}[h^*MU F'\psi]\right)\,ds .
$$

This retains the geometric volume terms for the parallel calculation alone. The sign of the outgoing boundary work is negative in this convention.

### A cell-centered boundary test

Use face extrapolation $t=(3/2,-1/2)$ in order from the nearest cell inward. Let $N=\Delta s\,\mathrm{diag}(25/24,23/24,1,\ldots,1,23/24,25/24)$. Define $D=N^{-1}(Q+\sum_b n_b t_b^*t_b/2)$ with real skew $Q$. Retain the fourth-order centered links $8/12,-1/12$ and set the two outer nearest-neighbor links to $10/12$. Given the extrapolation and centered stencil, the end link follows by requiring $D1=0$ and the two weights follow by requiring $Ds=1$. Thus the boundary derivative is first-order accurate on smooth data and $ND+D^*N=\sum_b n_b t_b^*t_b$. This is a generalized summation-by-parts discretization on a grid whose nodes lie inside the faces. [Del Rey Fernández, Boom and Zingg (2014)](https://www.sciencedirect.com/science/article/pii/S002199911400076X)

Write $A=MU$. For the variable-coefficient operator use
$$
L_h=\tfrac12 M^{-1}\{A Dh+D(Ah)-(DA)h\}-U(DF)\psi + D_* f .
$$
Here $DA$ and $DF$ differentiate coefficient samples. Use the spatial quadrature $N$ in both the mass and interval weights of the earlier dissipation square. At each face add
$$
(NM)^{-1} t_b^*\left\{\tfrac{n_b}{2}[A_b h_b-t_b(Ah)]-S_b^*\Lambda_{b,+}S_b h_b\right\},
\quad h_b=t_b h,\quad S_b=V_b^* T_b^{-1/2}M_b^{1/2}.
$$
The first term moves the product in the boundary form to the face geometry. The second penalizes the incoming characteristic amplitude. The combined face work is exactly $-(S_b h_b)^*|\Lambda_b|(S_b h_b)/2$. On an admissible exact trace this equals the continuum outgoing work. The square contributes its two nonpositive terms, and the discrete volume work comes from $DA$ and $DF$. The identity applies to arbitrary discrete traces. It makes no sign assumption on work from the equilibrium gradients.

For a manufactured spatial test, project the face charge response into the outgoing subspace on each end. Join these vectors with a linear function plus a sine that vanishes at the faces. A second profile uses a quadratic with a nonzero left outgoing trace, zero right trace and a current-carrying interior component. For both profiles invert $h$ to obtain $g$, run the repository field solve, check recovery of $h$, and compare the combined rows against the analytic $U(h'-F'\psi)$. The end error is the maximum local kinetic norm on the four outer rows divided by the maximum local kinetic norm of that exact RHS on the grid. Recovered flux is the work of the **whole** parallel update including artificial damping, minus the spatial quadrature of the analytic geometric volume work. Thus truncation and damping errors both enter the recovered flux. No eigenvalue enters the test.

| Points per turn | Native end error | Earlier particle-trace end error | Particle projector on new rows | Coupled end error | Coupled relative flux error |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.252 | 2.812 | 4.061 | 0.05413 | 0.02397 |
| 64 | 2.378 | 5.611 | 8.102 | 0.02440 | 0.002757 |
| 128 | 4.757 | 11.236 | 16.207 | 0.01205 | 0.0002744 |
| 256 | 9.529 | 22.481 | 32.403 | 0.005918 | 0.00001653 |
| 512 | 19.081 | 44.979 | 64.801 | 0.002925 | 0.000002377 |

The table uses the two-outgoing-trace profile. At 512 points per turn the coupled operator recovers −4.412678 against the analytic −4.412688. The second profile gives −2.540663 against −2.540641, with end error 0.001768. The same-row control substitutes $M_b(n_bU_b)_+$ for $S_b^*\Lambda_{b,+}S_b$ and keeps every other term fixed. Its end residual grows approximately as $1/\Delta s$ and its relative flux error approaches 0.724 on the first profile. A nonzero penalty on an admissible outgoing trace gives exactly this scaling in the strong residual. The discrete energy check subtracts the square and the discrete geometric work and independently evaluates the extrapolated face form. Both profiles pass it at every resolution.

The refinement uses the analytic circular geometry, the 3559 signed midplane $k_x$, the 32-by-8 velocity grid for each species, and the repository field solve. A repeat on the exported GKW cells at 32, 48 and 64 points per turn uses the same analytic faces and exact cell spacing. At 64 the coupled end errors are 0.024401 (export) and 0.024404 (analytic). This validates a local zero-incoming boundary for the two-field parallel subsystem. A three-turn interval cut from a longer ballooning chain can receive incoming waves. The full slow eigenvalue with this boundary is measured below. [Refinement results](../investigations/issue-201/results/3559-characteristic-refinement.csv) · [Manufactured test](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/characteristic_refinement.py)

To reproduce a row from the repository root, set `PYTHONPATH=.`, `JAX_PLATFORMS=cpu`, `OPENBLAS_NUM_THREADS=1` and `XLA_FLAGS=--xla_cpu_max_isa=SSE4_2`. Run the project Python on `investigations/issue-201/scripts/characteristic_refinement.py CONFIG POINTS`, with the archived `issue201.I85RLq/issue201/out_3559/config.yaml` under the shared work drive. Add `--profile left` for the second profile or `--export PATH_TO_GRID` for the GKW cell data. The CPU instruction-set flag matters on wasp with this JAX build. Its default FP64 vector arctangent differed from NumPy by 1.56 radians on a probe, creating spurious jumps in the analytically generated metric. With the flag the maximum difference was $2.3\times10^{-16}$ or less. At 32 points per turn the relative norm difference between the analytic and exported metric arrays was $1.21\times10^{-5}$ or less. The driver checks the arctangent before evaluating either profile.

### Full eigenvalues with the coupled incoming condition

On the three-turn 3559 grid, the coupled rows keep both previously identified fast artifacts in decay. At 32 points per turn the primary branch ends at $-20.23021-47.78323i$ and the secondary branch at $-14.24055-29.04262i$. Both were already damped at the start of the continuation from the corrected $1/r$ operator. The slow mode is close to marginal on all three meshes. Rates use GKW units.

| Points per turn | Coupled slow γ | Coupled slow ω | Particle-projector slow γ | Particle-projector slow ω |
|---:|---:|---:|---:|---:|
| 32 | +0.001902 | −0.325429 | −0.031602 | −0.360516 |
| 48 | −0.000394 | −0.328365 | −0.033559 | −0.361080 |
| 64 | −0.001505 | −0.327710 | −0.035551 | −0.359758 |

Changing only the incoming projector raises slow growth by 0.03317–0.03405. The derivative, extrapolated trace, dissipation square, field solves and all other kinetic terms are identical in each comparison. The 32-to-64 refinement changes coupled slow growth by −0.00341. At 64 points the growth gap to the matched CGYRO reference (+0.14609) is 0.14759 and the frequency difference is +0.06676. The local boundary test and the full eigenvalue thus answer different questions. The characteristic condition admits the manufactured outgoing traces. Setting incoming amplitudes to zero at a three-turn cut still gives a nearly marginal slow mode. Quantifying the effect of exterior return for this closure requires a separate chain-length comparison.

We used exported cell geometry, analytic face coefficients and straight-line continuation of the full operator. Across the eight tracks the smallest adjacent kinetic overlap was 0.97517 and the largest relative residual against the independent stencil action was $6.53\times10^{-10}$. The stencil check applies the full dense characteristic penalty. The shift-invert matrix compresses the mass-normalized difference from the particle penalty into 78 face moments in total. On random complex states the two actions agreed within $1.88\times10^{-13}$ relative on all three grids. These measurements concern the tracked branches. [Branch tracks and residuals](../investigations/issue-201/results/3559-coupled-branches.csv) · [Slow growth by resolution](../investigations/issue-201/results/3559-coupled-branches.png) · [Measurement script, removed with the inverse-weight operator](/system/user/publicwork/volkmann/issue201-removed-prototypes/investigations/issue-201/scripts/coupled_branches.py)

On the lab hosts, run `bash /system/user/publicwork/volkmann/issue201-coupled.3EzYBX/run.sh 32 slow`. Use 48 or 64 for the finer slow-mode grids, or replace `slow` by `fast` or `second` at 32. Append `--particle-control` for the same-row projector control. The archived launcher selects the FP64 CPU environment and restricted deck.

## Sensitivity of the CGYRO reference

Starting each run from scratch, change only the pitch count (`N_XI`), the energy count (`N_ENERGY`), or both in the matched three-turn deck. The energy cutoff, spatial grid, timestep and geometry are fixed. All four runs met CGYRO’s linear convergence criterion (`FREQ_TOL=1e-6`). A fit to the complex potential over the last 30% of each run reproduced the tabulated growth and frequency within 0.000004 in GKW units.

| Pitch × energy points | Growth γ | Frequency ω |
|---|---:|---:|
| 32 × 8 | 0.14609 | −0.39447 |
| 64 × 8 | 0.14557 | −0.39607 |
| 32 × 16 | 0.14774 | −0.39539 |
| 64 × 16 | 0.14732 | −0.39701 |

The largest growth shift from the baseline was 0.00165, compared with the 0.06861 gap to corrected Gyaradax. All three refined potential profiles had complex overlap above 0.9997 with the baseline CGYRO profile. This checks sensitivity to CGYRO velocity resolution at fixed cutoff. Gyaradax velocity-space convergence still requires its own test. [Rates, field fits and overlaps](../investigations/issue-201/results/3559-cgyro-velocity.csv) · [Analysis script](../investigations/issue-201/scripts/cgyro_velocity_scan.py)

## Where the slow mode gains and loses energy

For a discrete eigenmode with free energy $W$, a term $L_j g$ contributes $\mathrm{Re}\langle f+u\phi,L_j g\rangle_{\rm kin}/(2W)$ to amplitude growth. On the corrected Gyaradax eigenstate the terms close to the independently measured $\gamma$ on both parallel grids. The transport column combines parallel streaming, trapping and the parallel electric-field term.

| Points per turn | Gradient drive | Parallel transport | Corrected parallel dissipation | Net growth | Estimated spatial end flux |
|---:|---:|---:|---:|---:|---:|
| 32 | +0.60392 | −0.50953 | −0.01691 | +0.07748 | −0.49401 |
| 48 | +0.54408 | −0.46433 | −0.00431 | +0.07544 | −0.44872 |

The final column estimates the signed energy flux from the two open ends using linearly extrapolated endpoint traces of the streaming speed and the quadrature-weighted nonadiabatic distribution. It estimates part of the transport column and is excluded from the sum. Using the nearest cell values instead gives −0.49319 and −0.44838. Gradient drive and outward transport are much larger than the net growth. Comparing those two terms with CGYRO on its own eigenstate would distinguish weaker drive from stronger loss. [Signed work and both end-flux estimates](../investigations/issue-201/results/3559-slow-budget.csv)

## Reproducing the linear checkpoint test

The checkpoint driver for the neutral-to-charge correction, the locally weighted retention (`--inverse-r`) and the charge-row weight (`--charge-row`) has been removed from the code. The current operator is the charge-weighted curvature square of `investigations/issue-201/scripts/benchmark_3559.py`. To replay the archived numbers, check out the [last version of the driver](/system/user/publicwork/volkmann/issue201-removed-prototypes/scripts/issue201_charge_filter.py) and its [regression test](/system/user/publicwork/volkmann/issue201-removed-prototypes/tests/unit/test_issue201_charge_filter.py), then from the repository root, with the FP64 JAX environment and a local copy of the restricted 3559 inputs, run

```bash
python -m scripts.issue201_charge_filter "$config" "$checkpoint" --grid "$exported_gkw_grid" \
    --dt .002 --steps 8000 32000 64000
```

Use the saved fast-mode checkpoint (step 8000) and the matching 32-point-per-turn GKW grid. The output gives elapsed time, complex potential growth and frequency, the relative eigenmode residual in φ, and its norm. [Lab input locations](../investigations/issue-201/handover-2026-11-27.md#11-material-that-stays-on-the-lab-hosts)
