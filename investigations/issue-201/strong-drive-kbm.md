# Strongly driven kinetic ballooning mode

The centered charge correction preserves a growing, smooth electromagnetic ballooning mode on a five-turn chain. A separate native instability at the lowest tested binormal wavenumber overtakes it under parallel refinement. Restarting the corrected operator from that fast eigenvector recovers the ballooning mode. The absolute kinetic growth rates differ from both the reduced theory and the published GENE curve. [Aleynikova & Zocco, Fig. 2](https://doi.org/10.1063/1.5000052) · [Measured rates and overlaps](results/strong-drive-kbm.csv)

## Equilibrium and reference

The benchmark reconstructs the hydrogen case with equal temperatures and densities, mass ratio 1836, $R/L_{T_i}=R/L_{T_e}=35$, $R/L_n=2.22$, $q=1.4$, magnetic shear 0.786 and $r/R=0.18$. Section III A gives $\beta_i=\beta_e=\beta_{\rm total}/2$. We interpret the Fig. 2 label as total beta 0.015 and take $\beta_i=0.0075$. Define $P=2\beta_i(35+2.22)$, $\alpha=q^2P$, $h=\hat s\theta-\alpha\sin\theta$, $B/B_0=1/(1+0.18\cos\theta)$, and $k=k_y\rho_s$. For the single $k_x=0$ mode, the benchmark sets the metric to give $b_i=k^2(1+h^2)$ including the local gyrofrequency. The normalized magnetic drifts are $\omega_B=k(\cos\theta+h\sin\theta)$ and $\omega_\kappa=\omega_B+kP/[2(B/B_0)^2]$. This uses the equilibrium pressure gradient of both species in the curvature term as in Eq. 6 and retains the field-strength dependence of Eq. 15. The native and corrected operators use identical coefficients and evolve $\phi$, $A_\parallel$ and $\delta B_\parallel$. For the full-field experiment the damping correction weights the physical gyroaveraged charge moment before elimination of magnetic pressure in the coupled field solve. [Paper and definitions](https://doi.org/10.1063/1.5000052) · [Benchmark implementation](scripts/strong_drive_kbm.py)

All reported frequencies and growth rates use $c_s/R$. The positive ion-diamagnetic frequency in the paper corresponds to the positive imaginary part of the computed time eigenvalue for this choice of field orientation. The strong-drive prediction is $\omega_{*pi}/2=k(35+2.22)/2$. For an independent growth estimate, we minimize the published Eq. 13 quadratic form with zero potential at the two ends and $l_c=qR$. The finite-difference calculation uses 512 intervals per turn. Its lowest eigenvalue is $\omega(\omega-\omega_{*pi})$. At $k=0.1$, increasing from 256 to 512 intervals per turn changes the reduced growth rate by less than 0.0001. The published authors evaluated the form on GENE eigenfunctions. Our reference uses its own eigenfunction. [Reduced solver](scripts/strong_drive_score.py)

## Matched branch under refinement

Each kinetic run uses 32 uniform parallel velocities out to four thermal speeds and 12 Gauss–Legendre magnetic-moment nodes on $[0,14]$. The collisionless FP64 JAX RK4 runs have $\mathrm{disp}_{\parallel}=0.5$, $\mathrm{disp}_{v_\parallel}=0.2$ and step $0.032/N$ in $R/v_{thi}$, with $N$ cells per turn. All four open-chain end rows retain their native stencil. Positive gradients are identical in the two operators. We measure $\lambda$ from the instantaneous derivative and compute $\|Lx-\lambda x\|_2/\|Lx\|_2$ in kinetic space. When several native modes grow together, a time-snapshot basis resolves them and the potential overlap with the independent reduced mode identifies the physical branch. Every kinetic rate in the scan CSV has residual below $5\times10^{-7}$.

| $k_y\rho_s$ | Native $\omega_r/(\omega_{*pi}/2)$ at 16 / 32 / 64 | Corrected ratio at 16 / 32 / 64 | Corrected $\gamma$ at 64 | Reduced $\gamma$ |
|---:|---|---|---:|---:|
| 0.05 | 1.1781 / 1.0630 / 1.0441 | 1.0471 / 1.0419 / 1.0413 | 9.4029 | 10.1020 |
| 0.10 | 1.0740 / 1.0420 / 1.0370 | 1.0419 / 1.0369 / 1.0363 | 9.2499 | 9.9726 |
| 0.20 | 1.0305 / 1.0202 / 1.0187 | 1.0235 / 1.0190 / 1.0185 | 8.6469 | 9.4373 |

At 64 points per turn the largest native-to-corrected shift of the physical branch is 0.27% in frequency and below 0.01% in growth. The minimum paired normalized complex profile overlap is 0.99997 for $A_\parallel$ and above 0.99999 for $\phi$ and $\delta B_\parallel$. The corrected potential overlaps the reduced eigenfunction by at least 0.9996. Absolute frequency differences from the asymptote remain 1.85–4.13% and kinetic growth is 6.9–8.4% below the independently solved reduced model. At $k=0.1$, the published Fig. 2 GENE growth curve reads about 7 by graphical interpolation, compared with our 9.25. We have the published coefficient descriptions and figure, without the authors’ original inputs. This reconstruction does not establish agreement on absolute growth.

At $N=32$, $k=0.1$, halving the time step moves both converged complex rates by less than $10^{-12}$ in $c_s/R$. Extending the chain from five to nine turns moves each by less than $10^{-5}$. Increasing the velocity grid from $32\times12$ to $64\times20$ changes corrected growth by +0.12% and frequency by −0.35%. Interpreting 0.015 as per-species beta gives corrected $(\gamma,\omega_r)=(8.5292,1.9937)$. Doubling only the equilibrium pressure contribution in the curvature drift, while retaining the main beta and metric, gives $(10.2682,1.9240)$. These sensitivity runs show that the drift and field conventions matter for quantitative growth.

## Stock CGYRO at the Fig. 2 parameters

At $k_y\rho_s=0.1$, stock CGYRO (GACODE 1df9cdc) gives $\gamma R/c_s=4.3304$ and ion-direction $\omega_r R/c_s=2.0874$. The input uses the built-in $s$–$\alpha$ equilibrium, $R/a=2.7775$, the gradients and mass ratio above, collisionless kinetic electrons, all three fields, and $\beta_e=\beta_i=0.0075$. We multiply the CGYRO rates by $R/a$ and reverse the frequency sign for the paper's ion-direction convention. [Fine-grid CGYRO input](configs/strong-drive-kbm/input.cgyro)

| Parallel points per turn | Radial harmonics | Pitch × energy points | Time step ($a/c_s$) | $\gamma R/c_s$ | $\omega_r R/c_s$ |
|---:|---:|---:|---:|---:|---:|
| 32 | 6 | 24 × 12 | 0.001 | 4.32889 | 2.08748 |
| 64 | 8 | 48 × 20 | 0.0005 | 4.33037 | 2.08742 |

Both runs met CGYRO's linear convergence criterion. A log-linear fit to the ballooning-potential norm over the last $a/c_s$ reproduced each growth rate within $10^{-6}$ in $c_s/R$. On the fine grid the normalized overlap of the two codes' $|\phi(\theta)|$ envelopes is 0.9958, interpolating the corrected Gyaradax envelope onto the CGYRO ballooning grid and extending it by zero past the endpoints. A coarse control at $\beta_e=\beta_i=0.015$ reached its time limit with an oscillating rate. [CGYRO run archive](/system/user/publicwork/volkmann/issue201-kbm-cgyro.32So4Wts)

The nominal parameters coincide, but there is a specific difference in the finite-ion-gyroradius coefficient. Stock CGYRO's circular metric and local gyrofrequency give $b_i=k^2(1+h^2)/(B/B_0)^2$ for the central radial harmonic. Our Gyaradax reconstruction enforces $b_i=k^2(1+h^2)$. At the outboard midplane these give 0.013924 and 0.010000, respectively. A subsequent ion-only substitution lowers growth from 9.24991 to 8.10888 and closes 23.2% of the gap to stock CGYRO. [Polarization measurement and ablation](three-analytical-checks.md#ion-polarization-in-the-ballooning-case) [CGYRO perpendicular wavenumber](/system/user/publicwork/galletti/gkcodes/cgyro/gacode-gpu/cgyro/src/cgyro_equilibrium.F90:254) · [CGYRO gyroaverage](/system/user/publicwork/galletti/gkcodes/cgyro/gacode-gpu/cgyro/src/cgyro_init_arrays.F90:57) · [Gyaradax benchmark coefficients](scripts/strong_drive_kbm.py)

## Fast-mode restart and ablation

At $k=0.05$ the native operator has at least two additional growing eigenpairs at 32 points per turn. The fastest resolved mode has $(\gamma,\omega_r)=(9.990,-10.495)$. At 64 the fastest resolved mode gives $(12.261,-17.876)$, with residual $1.3\times10^{-10}$ or smaller. At 64, 99.99997% of its $\phi$ Fourier power is at parallel wavelengths shorter than four cells. The four end cells carry less than $2\times10^{-17}$ of its squared potential norm. The smooth native mode has less than $10^{-10}$ of its potential power in the same short-wave band. The snapshot calculation separates the two branches. An independent broadband current launch also excites the fast native response.

All four 64-point runs below start from the same unit-norm native fast eigenvector. The norm is the unweighted Euclidean kinetic-state norm. Time 1 is in $R/v_{thi}$. The final rates use $c_s/R$.

| Damping model | State norm at time 1 | Late growth | Late frequency |
|---|---:|---:|---:|
| Native | 5824.6 | 12.2610 | −17.8765 |
| Weighted square alone | 5729.3 | 12.2539 | −17.8584 |
| Charge weighting alone | 0.014957 | 9.4035 | +0.9689 |
| Weighted square and charge weighting | 0.014960 | 9.4029 | +0.9689 |

The weighted-square restart follows the fast mode. Either charge-weighted restart initially loses amplitude and subsequently selects the smooth growing mode. A broadband current launch with the native parallel damping disabled gives $(9.4037,0.9689)$, independently recovering the same physical branch. The restarts test the observed instability. A full corrected spectrum would be required to rule out additional subdominant growing modes. [Field profiles and restart plot](/system/user/publicwork/volkmann/issue201-kbm.acywvBbP/strong-drive-kbm.png)

## Reproduction

From the repository root, set `PYTHONPATH=$PWD` and use the Gyaradax Python environment. For example, the following commands reproduce a smooth corrected mode and resolve competing native eigenpairs. The latter saves candidate states with their complex rates and residuals. Pass the file for the fastest resolved eigenpair to `--restart` to repeat the ablations.

```bash
export PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false
py=/system/apps/userenv/volkmann/gyaradax_env/bin/python
driver=investigations/issue-201/scripts/strong_drive_kbm.py
work=$(mktemp -d /system/user/publicwork/volkmann/kbm-replay.XXXXXXXX)
"$py" -B "$driver" corrected 64 .05 "$work/corrected-64-.05.npz"
"$py" -B "$driver" native 64 .05 "$work/resolved-64.npz" --resolve --end 12
```

[Scan driver](scripts/strong_drive_kbm.py) · [Scoring script](scripts/strong_drive_score.py) · [Rates and profile overlaps](results/strong-drive-kbm.csv) · [Lab runs, logs and eigenvectors](/system/user/publicwork/volkmann/issue201-kbm.acywvBbP)
