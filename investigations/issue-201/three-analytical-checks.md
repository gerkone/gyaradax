# Three analytical checks for issue 201

## Slab ITG threshold and physical growth

Use a periodic electrostatic slab with Boltzmann electrons, equal ion and electron temperatures, a Maxwellian ion distribution, zero density gradient and no collisions. Launch a density harmonic with $k_\parallel v_{thi}=1$ and $k_y\rho_i=0.05$, where $v_{thi}=\sqrt{2T_i/m_i}$. Choose the sign of the temperature gradient so that the drive $A$ enters the nonadiabatic ion response as $z-A(v^2/v_{thi}^2-3/2)$, with $z=\omega/(|k_\parallel|v_{thi})$ and time dependence $e^{-i\omega t}$. We vary $A$ at fixed wavenumber. [Numata et al., Eqs. 65–67](https://arxiv.org/abs/1004.0279)

Define $b=k_y^2\rho_i^2/2$, $G=e^{-b} I_0(b)$ and $C=-1/2+bG'/G$. Maxwellian integration gives the dispersion function

$$D(z)=2+G\{zZ(z)-A[(z^2+C)Z(z)+z]\}.$$

At marginality the real constant and the coefficient of the plasma dispersion function $Z$ both vanish. This gives $z_c^2=-2C/(2-G)$ and $A_c=2/(Gz_c)$. At the simulated $b=0.00125$, **$A_c=2.00125234$**. In the zero-gyroradius limit the answer is exactly 2. At $A=4$ the finite-$b$ pole is $1.0215001+0.3635109i$. With zero drive it is $1.4459366-0.6027097i$.

| Parallel cells | Threshold, damping off | Threshold, native | Threshold, corrected | Corrected growth at $A=4$ |
|---:|---:|---:|---:|---:|
| 16 | 1.99970 | 2.07037 | 2.05301 | 0.350472 |
| 32 | 2.00116 | 2.01006 | 2.00789 | 0.361839 |
| 64 | 2.00125 | 2.00237 | 2.00209 | 0.363300 |

At 64 cells the corrected threshold is 0.042% high and the corrected growth at fixed $A=4$ is 0.058% low. A separate run at **twice the measured corrected threshold**, $A=4.004188$, gives growth 0.363885 versus 0.364096 from the dispersion relation. The zero-drive corrected pole is $1.4458655-0.6029527i$. At 16 cells the corrected threshold is 2.59% high, large enough to change the stability classification of a near-marginal case. [All poles, thresholds and reference rates](results/electrostatic-itg.csv)

The runs use the JAX field solve and linear RHS at every RK4 stage, $\Delta t=0.025$, 128 parallel velocities over $[-6,6]$, 24 Gauss–Legendre magnetic-moment points over $[0,18]$, and a closed Fourier line. Both active damping cases use the RMS velocity scaling and unit parallel dissipation. The corrected case applies the periodic negative square and inverse charge weight, with the unit Boltzmann-electron susceptibility included in the quasineutrality diagonal. This is the electrostatic extension of the investigation stencil. A matrix-pencil fit to the potential selects the positive-frequency pole with largest residue on $[9,20]$. Changing to $[12,23]$ and rank four from five changes every complex pole by less than $2\times10^{-10}$. Both windows precede the velocity recurrence near 67. Thresholds use linear interpolation between the two adjacent drives with opposite fitted growth. The fit-window check does not measure drive interpolation error. [Driver](scripts/electrostatic_slab.py) · [Scorer and dispersion relation](scripts/electrostatic_slab_score.py)

## Ion polarization in the ballooning case

At $k_y\rho_s=0.1$, the normalized ion contribution to the uneliminated quasineutrality diagonal is $1-e^{-b_i}I_0(b_i)$. A 65-point-per-turn Gyaradax grid puts a cell exactly at the outboard midplane. Its original ion row gives **0.009925415**. Scaling the local ion gyroradius by $B_0/B(\theta)$ gives **0.013779710**. From the stock fine CGYRO archive we recover $b_i=0.013924$ using the exported central-harmonic $k_\perp$, $B$ and reference gyroradius. Reconstructing the ion term of its field sum, $\sum_{E,\xi} w_E w_\xi(1-J_0^2)$, gives **0.013779466**, within 0.0018% of the continuum result. This uses the archived energy weights and the code's Gauss–Legendre pitch rule. [CGYRO field sum](/system/user/publicwork/galletti/gkcodes/cgyro/gacode-gpu/cgyro/src/cgyro_field.F90:797) · [Archive reader and scorer](scripts/kbm_polarization_score.py)

The Gyaradax substitution changes the ion $J_0$, $2J_1/x$ and Maxwellian gyroaverages throughout the RHS, the coupled field solve and the charge correction. The electron gyroaverages, bare perpendicular Laplacian in Ampère's law, drifts, gradients and equilibrium are held fixed. This isolates an ion-gyroradius sensitivity on the [existing strong-drive benchmark](strong-drive-kbm.md).

| 64 points per turn | Growth $\gamma R/c_s$ | Ion-direction $\omega_rR/c_s$ |
|---|---:|---:|
| Corrected Gyaradax, original ion gyroaverages | 9.24991 | 1.92854 |
| Corrected Gyaradax, local-field ion gyroaverages | 8.10888 | 1.90984 |
| Stock CGYRO | 4.33037 | 2.08742 |

The change closes **23.2%** of the original growth difference, leaving **3.77851** in $c_s/R$. Frequency moves slightly farther from CGYRO. The two Gyaradax complex potential profiles have overlap 0.99953. On the local-field run the kinetic eigenpair residual is $3.1\times10^{-13}$ or smaller at 64 points. The corresponding growth is 8.10399 at 32 points and 8.10894 at 65. The fraction measures this one substitution at these parameters. Other coefficient changes could interact with it. [Rates, profiles and discrete polarization](results/kbm-ion-polarization.csv)

## Neutral-pair streaming

Launch the same Maxwellian density harmonic in two equal-mass, equal-temperature kinetic species of opposite charge. Use the same electrostatic slab with both gradients, collisions, and artificial damping zero. The potential vanishes by species symmetry, and Fourier transforming the parallel Maxwellian gives $n_k(t)/n_k(0)=\exp(-t^2/4)$. Evolve the full distributions with the normal JAX RK4 driver, $\Delta t=0.01$, and sample both complex density harmonics and the peak absolute potential every 0.1 through time 4. On 64 cells the measured densities at times 1, 2 and 4 are **0.77880199, 0.36788172 and 0.01831609**.

| Parallel cells | Maximum absolute density error, either species | Maximum potential, unit launch |
|---:|---:|---:|
| 16 | $5.73\times10^{-4}$ | $2.56\times10^{-13}$ or smaller |
| 32 | $3.63\times10^{-5}$ | $2.15\times10^{-13}$ or smaller |
| 64 | $2.28\times10^{-6}$ | 0 at all saved samples |

The leading density error follows directly from the fourth-order centered streaming derivative. For spacing $h=2\pi/N$, replace the continuum wavenumber 1 by $k_{\rm eff}=(8\sin h-\sin 2h)/(6h)$ in the Gaussian. The maximum absolute error against this spatially discrete prediction is below $1.1\times10^{-10}$ at all three resolutions. The equal-mass launch checks charge cancellation during streaming. The unequal-species damping mechanism on 3559 has its own restart test. [Both species and sampled potential](results/neutral-streaming.csv) · [3559 restart](e1-weak-polarization.md#restart-from-the-original-3559-fast-mode)

## Reproduction

The raw JAX traces and logs are in the [lab archive](/system/user/publicwork/volkmann/issue201-three.VkeYKtHl). From the repository root, select an available GPU and use the Gyaradax environment. The two scorers also run on CPU using the saved archives.

```bash
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
py=/system/apps/userenv/volkmann/gyaradax_env/bin/python
r=investigations/issue-201
out=$(mktemp -d /system/user/publicwork/volkmann/issue201-three.XXXXXXXX)
for n in 16 32 64; do
    "$py" -B "$r/scripts/electrostatic_slab.py" streaming "$n" "$out/streaming-$n.npz"
    "$py" -B "$r/scripts/electrostatic_slab.py" itg "$n" "$out/scan-$n.npz"
    "$py" -B "$r/scripts/electrostatic_slab.py" itg "$n" "$out/twice-$n.npz" --twice-from "$out/scan-$n.npz"
done
for n in 32 64 65; do
    for convention in paper local-B; do
        "$py" -B "$r/scripts/strong_drive_kbm.py" corrected "$n" .1 "$out/$convention-$n.npz" --ion-flr "$convention"
    done
done
"$py" -B "$r/scripts/electrostatic_slab_score.py" "$out" "$out"
cg=/system/user/publicwork/volkmann/issue201-kbm-cgyro.32So4Wts
"$py" -B "$r/scripts/kbm_polarization_score.py" "$out" "$cg" "$out/kbm-ion-polarization.csv"
```
