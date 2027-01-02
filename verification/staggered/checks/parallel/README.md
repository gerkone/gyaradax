# Parallel dynamics with independent predictions

Four [cases](../cases.py) isolate spatial dispersion, instability, velocity quadrature, dissipation, variable streaming speed and nonlinear transfer. They probe the [staggered operator](../../README.md) in FP64 without time stepping or fitting.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m verification.staggered.checks run harmonics --set model=K7
python -m verification.staggered.checks run harmonics --set model=K1 --options closure=1.25 spatial=0.0025
python -m verification.staggered.checks run onset
python -m verification.staggered.checks run transit --set coupled=False
python -m verification.staggered.checks run triads --set zonal=False em=False
```

The identities hold at any resolution and compare with exact matrices or products of the scheme. The accuracy errors compare with the continuum and depend on the grid, so a coarse grid can hold every identity and still have a large error. Each value is the largest over all harmonics, frequencies, times or parents of the case.

## harmonics

The slab has unit length and $F=1/(2\pi)$, giving unit fundamental transit frequency at reference thermal speed. For each harmonic $0\le j\le\lfloor n_s/2\rfloor$ inject every velocity basis vector. Place its even part at centres with phase $e^{i\theta l}$ and its odd part on faces with phase $e^{i\theta(l-1/2)}$, $\theta=2\pi j/n_s$. Remove the appropriate phase from each output, including $A_\parallel$. The largest remainder along the turn is `leakage`. Velocity reversal relates negative and positive harmonics in this nonrotating slab. At even Nyquist the chosen face phase fixes the representative.

[Discrete](response.py) independently builds the velocity grid with the [corrected perpendicular weights](../../formulation.md#perpendicular-velocity-quadrature), gyroaverages, polarization and Ampère skin term. Let $x=\sqrt{nT w/F_M}\,g$, $V=v_R v_\parallel$, $U$ be the mass-scaled field lift, $D$ the symmetric field diagonal including pressure coupling, $P=D^{-1}U^T$ and $H=I+UP$. Each row of $U$ contains $\sqrt{nT w F_M}\,(Z/T)$ times the active gyroaveraged potentials. The exact-wavenumber finite velocity generator is

$$
L_j=-i\left[jVH-\omega_*^T UP\right].
$$

[Probe](probe.py) measures the field matrix, conservative generator and loss separately. The predictions never use the measured parallel derivative or field coefficients. The identities `field`, `generator` and `loss` compare these matrices, and `conservative_work` checks that $HL_j$ is skew without a drive. The loss reference assembles the [closure](../../formulation.md#closure-of-unresolved-scales) on the signed velocity grid at the actual harmonic, including zero. With spatial damping it diagonalizes the signed field-coupled streaming matrix and compresses each parity after forming its full weight. `loss_gain` is the largest growth of the energy norm from the loss. `fastest_loss`, `charge_source` and `current_source` are diagnostics: the largest amplitude decay rate, and the operator norms for generating charge and mixed current from a state without either.

| `model` | Physics |
|---|---|
| `K1`, `K4`, `K7` | Adiabatic electrons, with an ion temperature gradient in K4 and also a constant magnetic drift in K7 |
| `K2`, `K5`, `K6` | Kinetic electrons, with a density gradient in K5 and an electron temperature gradient in K6 |
| `K3` | Two ion species and kinetic electrons |
| `A`, `B`, `AB` | Vector potential, compression or both at finite beta |
| `AB-ITG` | `AB` with an ion gradient |

Use `--set` for `k`, `te`, `me`, `beta` and `drive`, where `None` takes the default of the wave model. The drive of `AB-ITG` is in units of the K4 threshold, which is only a scale for this electromagnetic case, with default 2.4. K7 replaces $jV$ in the generator and forcing by $jV+\omega_d$, where $\omega_d=k_\perp (T/Z)(v_\parallel^2+v_\perp^2/2)$ in species thermal units. The solver's adiabatic layout requires one kinetic ion and only the electrostatic potential. For other species mixtures construct a [Slab](response.py) with a wave model and the active fields.

The accuracy errors use the damping of the operator. Compare `--options closure=0 spatial=0` with a damped run at the same grid to separate the effect of the damping from that of the velocity grid.

* `response` and `species_charge` apply a harmonic external field to each active channel at $\omega/\max(1,j)=0.5+0.5i$, $1+0.5i$ and $2+0.5i$. Solve $(-i\omega I-L_j)x=-i(jV-\omega_*^T)U$ and compare $I+Px$ and the gyroaveraged charge of each species with the independent [dielectric solve](dispersion.py). The worst individual entry counts. Each error is divided by the magnitude of the continuum entry with a roundoff floor $\sqrt{\epsilon_{64}}$ times a characteristic scale. Let $d_i$ be the absolute diagonal of the continuum field matrix before adding the frequency response. The scale is $\sqrt{d_j/d_i}$ for field $i$ driven by field $j$ and $\sqrt{d_j n_a Z_a^2/T_a}$ for species charge.
* `root_count` is the difference between the growing eigenvalues of the measured matrix and the zeros of the Maxwellian field determinant. Both counts exclude growth below $0.04\max(1,j)$. Zeros are counted by winding in $|\Re z|<6v_{max}$, $0.04<\Im z<4v_{max}$ with $z=\omega/\max(1,j)$ and $v_{max}=\max_a\sqrt{T_a/m_a}$. The counts at perpendicular orders 24 and 48 and at 256 and 512 samples per edge have to agree, otherwise the grid is unresolved. The samples are uniform in the inverse hyperbolic sine of the changing coordinate. Finite contour sampling cannot certify completeness. Damped Landau poles are not eigenvalues of a conservative finite velocity grid.
* `growth`, `frequency` and `polarization` appear where one root and one growing eigenvalue exist. The frequency error is relative to the complex frequency. For the polarization choose the reference field $j$ maximizing $d_j |a_j|^2$ and divide both vectors by their own amplitude in that channel. The error is the largest over the field ratios, normalized like the response.

The velocity dimension is $d=n_{species} n_v n_\mu$. The dense eigensolves cost $O(d^3)$ per harmonic and the batched probe uses $O(n_s d^2)$ memory.

## onset

For $j>0$ the K4 threshold is $j a_c$ with $a_c$ from [K4 marginality](../../../../docs/validation/waves.md). Form the affine drive dependence of the generator from the measured matrices at drive 0 and $a_c$. `critical_drive` is the drive at which the leading growth divided by $j$ reaches `margin` ($10^{-6}$), relative to the threshold, for the harmonic farthest from one. A neutral finite spectrum has no negative growth to bracket, so the margin is positive. The difference from one includes the margin, the velocity grid and any bias of the closure. The case is unresolved without a unique crossing below twice the threshold.

## transit

Use $\xi(s)=2\pi s+\epsilon\sin(2\pi s)$, $F=(d\xi/ds)^{-1}$ and $|\epsilon|<1$ (`warp`). The magnetic field is constant. A fundamental in $\xi$ has exact speed independent of the warp. With `coupled=True` a kinetic wave follows the independent finite velocity exponential $e^{L_1 t}$ with both electrostatic and magnetic fields. With `coupled=False` a pair of opposite perturbations cancels in the field solve and follows $e^{i(\xi-Vt)}$. At times 0, 0.5 and 1 compare the lossless right-hand side with the exact derivative on both grids. The field solve and the energy work are identities. `rate` is the relative error of the right-hand side and `upper_band_rate` its part in the upper quarter of the Fourier modes. The cubic metric interpolation has fourth-order pointwise accuracy for smooth data. Compare even and odd grids separately.

## triads

[Triads](triads.py) exercises the self-consistent bracket on two kinetic species. Zonal daughters use $(1,1)+(1,-1)$ and sidebands use $(1,1)+(-1,1)$ in perpendicular index units. The perpendicular box excludes the other daughter. Scan every signed pair of parallel harmonics with even and odd velocity parents. Electrostatic odd-odd parents have no potential. With `em=True` the scan includes the odd-odd return. The velocity grid is fixed at six parallel velocities and three magnetic moments with cutoff five.

The identity `stencil` compares the full rate, including conjugates and leakage, with the independent convolution times the gain of the interpolation. For even-even parents the gain is one, which `even_product` checks separately. A mixed product multiplies the even leg by $C(\theta)=[9\cos(\theta/2)-\cos(3\theta/2)]/8$. The odd-odd return multiplies by $C(\theta_p+\theta_q)$ using the unwrapped sum. `smooth_product` is the error against the pointwise product for parents up to the fundamental, with fourth-order error at small wavenumber. All errors use the norm of the exact sampled rate as denominator.

Two diagnostics describe the grid scale. `resolved_product` is the largest error against pointwise sampling where the daughter does not exceed Nyquist. `aliased_product` is the largest output, relative to the sampled product, where the Galerkin product vanishes because the daughter lies beyond Nyquist. The two Nyquist signs coincide on centres and differ on faces. The scan includes both signs at the cutoff. Agreement with the cubic rule does not establish exact mixed transfer or removal of aliases.
