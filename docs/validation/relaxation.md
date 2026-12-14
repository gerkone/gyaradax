# Collision relaxation and acoustic waves

These experiments separate two collision models. C3 applies the shared
test-particle operator to one nonzero perpendicular Fourier component. C4–C7
use the linearized Landau operator at the constrained SBP origin. All cases
use FP64 and zero numerical dissipation. A velocity grid is written as
$(N_\parallel,N_\mu,V)$ with cell centers on $[-V,V]$ in parallel speed
and $[0,V]$ in perpendicular speed, both in species thermal units.

## C3. Isotropic shell

Start from $\exp[-((u-3)/0.35)^2]$ in a stationary unit ion Maxwellian.
Enable pitch scattering, energy scattering and drag, without moment restoration.
Use the production collision RHS alone. Run with both closed and zero-extended
outer boundaries. A nonzero $P_2$ moment measures angular contamination.

For the reference, substitute $f=e^{-u^2}h$ into the radial equation. Its
conductance at a face is $e^{-u^2}P(3/2,u^2)/(2u)$, with $P$ the regularized
lower incomplete gamma function. A symmetric tridiagonal eigensolve integrates
the shell volumes up to speed 8. Compare 1024 and 2048 cells. Record the
weighted absolute distribution difference divided by initial continuum mass,
the four moments (mass, mean speed, mean squared speed and standard deviation),
and any negative mass. The production integration uses RK4 with step halving
through $t\nu=64$.

## C4, C5 and C7. Two-species relaxation

Both species have unit density and temperature, charges $+1,-1$ and masses
$1,m_e$. The ion-ion frequency override is one. Preserve the individual
Coulomb logarithms. A uniform electrostatic perturbation admits a spatially
constant current. The production weak stiffness $K$ gives the symmetric
generator $-M^{-1/2}KM^{-1/2}$ acting on $M^{1/2}\delta f/F_M$. In a uniform
slab only one velocity block is needed. Reflection in parallel velocity commutes with the collision
matrix. Verify this symmetry, then diagonalize the even and odd blocks
on the GPU. Reconstruct the full distribution from both blocks and compare
its exponential with two RK4 step sizes in the same eigensystem.

* C4 uses opposite flows with zero total momentum.
* C5 uses opposite temperature perturbations proportional to $u^2-3/2$.
* C7 combines flow, temperature, pressure anisotropy, heat flux and fourth-degree
  polynomials with different amplitudes for each species.

The perturbations are linearized. The temperature coefficients describe
perturbations around a common background. The independent initial rates are
$D\sigma^2$ and $4D/(1+m_e)$ for relative flow and temperature respectively,
where $\sigma^2=1+1/m_e$ and $D=(2/3)\sqrt{2/\pi}\,\gamma_{ie}/\sigma$.
These follow by contracting the difference of the two Maxwellian perturbation
gradients with the relative velocity tensor. For the temperature mode only
the center-of-mass velocity perpendicular to the relative velocity contributes.

The independent Galerkin calculation in `landau_reference.py` uses normalized
probabilists' Hermites in $\sqrt{2}u_\parallel$ and Laguerre polynomials in
$u_\perp^2$. Expand the gradients in Cartesian Hermites. For standard normal
relative velocity $W$, integrate the tensor using

$$
 U(W) = \frac{2}{\sqrt{\pi}}\int_0^\infty
 (I-2t^2 WW^T)e^{-t^2|W|^2}\,dt .
$$

Gaussian expectations can be taken analytically before quadrature. Setting
$u=\sqrt{2}t/\sqrt{1+2t^2}$ then leaves a polynomial on $[0,1]$ for each
matrix element. This integration needs neither a close-ring cutoff nor a
velocity box. The checks include four null directions, positivity of the
remaining spectrum, analytical rates and invariance of low-degree blocks
under order refinement.

Use the maximum over sampled times. Divide distribution errors by the initial
weighted norm, and first-row errors by the initial norm on that row. The
moment vector includes all Hermite–Laguerre coefficients through degree four
for each species. Report the projected launch amplitude separately. Raw
quadrature errors at time zero are retained. The change with reference order
is a sensitivity measure, without a rigorous error bound.

## C6. Constrained sound wave

Use a uniform slab with $k_\parallel v_{Ti}=1$ and frequency overrides
$0.01,0.1,1,10,100$. Launch the right-going fluid perturbation with density
one, common flow $\sqrt{5/[3(1+m_e)]}$ and temperature $2/3$. Project out
charge and parallel current. Select the fundamental eigenvector of the
periodic SBP derivative nearest the continuum wavenumber. In this invariant
subspace the projected streaming and collision matrices can be evolved by
powering the RK4 polynomial. Compare with the production stage and complete
RK4 replays. The replays use a single spatial eigenvector, so they do not
measure the error of representing a sampled plane wave by that vector.

There are two distinct measurements.

1. For the transient, compare complex density, flow and temperature through
   $t=4$ on 65 samples. The log-amplitude and unwrapped phase slopes from
   $0.5$ to $4$ depend on the fit interval. At the two lowest collisionalities
   use the extended streaming reference. It evaluates streaming on a separate
   parallel quadrature spanning $[-12,12]$ while retaining the collision
   projection in the finite polynomial basis. Repeat with twice the quadrature
   count and half the step, then change the collision basis degree separately.
2. For dispersion, select the spectral eigenvector with largest overlap with
   the fluid launch. Check its stability at degrees 18, 22 and 26. Use shifted
   inverse iteration on the finite velocity grid, check its residual and
   overlap, and compare the real and imaginary parts separately. At 0.01 and
   0.1 the selected reference pole moves with truncation. Exclude these two
   pole estimates from accuracy claims.

## Cell quadrature checks

The [constrained Landau operator](../numerics/sbp-origin.md#collisions-on-the-energy-box)
integrates the wider physical velocity cells with a two-point Gauss rule
in each direction. The table gives signed errors for the initial C4 and C5
rates and C6 damping magnitude at $\nu=100$, plus the maximum relative C7
moment-vector error. All entries use $m_e/m_i=0.00027245$, a degree-26
reference for C6 and C7, and 33 spatial nodes for C6. The rate references
are analytical.

| Velocity grid | C4 drag | C5 exchange | C6 damping | C7 moments |
|---|---:|---:|---:|---:|
| 32 × 12, V = 3 | +0.069% | +0.365% | −5.323% | 2.483% |
| 48 × 24, V = 4 | −0.003% | −0.051% | −2.578% | 0.629% |
| 64 × 32, V = 4 | +0.019% | −0.018% | −1.490% | 0.358% |
| 80 × 40, V = 4 | +0.025% | −0.021% | −0.978% | 0.232% |

At 32 × 12 the previous cutoff gave −3.963% for C4 and +1.261% for C5.
The new C4 and C5 errors are below 1% at all three tested mass ratios on
this grid. The maximum C4 distribution error at physical mass is still
1.12%. Small initial rate errors alone do not certify a velocity grid.
At 80 × 40 the C6 damping error reaches −0.994% with the degree-34
reference, too close to the 1% target to infer a reliable margin.
Use a fresh output directory when changing the quadrature because cached
matrices are keyed by mass and grid.

## Reproduction

Run in the project environment with a fresh output directory. The first
three commands after setup prepare velocity matrices and spectral references
on the host. The subsequent campaign drivers require a GPU. The final
drag diagnostic is host-only. The largest grid has a dense 14,400-square
velocity block and needs substantial memory.

```bash
export PYTHONPATH=.
OUT=$(mktemp -d /tmp/gyaradax-relaxation.XXXXXXXX)
python -m scripts.validation.landau_run prepare "$OUT"
python -m scripts.validation.landau_run reference "$OUT"
python -m scripts.validation.landau_run reference "$OUT" --orders 30 34 --mass 0.04 0.00027245
python -m scripts.validation.radial_relaxation "$OUT"
python -m scripts.validation.landau_run relax "$OUT"
python -m scripts.validation.landau_run wave "$OUT"
python -m scripts.validation.landau_run wave "$OUT" --grids 1 --ns 17 65
python -m scripts.validation.landau_run stage "$OUT" --grids 0 1 --ns 17 --mass 0.25 0.00027245
python -m scripts.validation.acoustic_replay "$OUT"
python -m scripts.validation.acoustic_modes "$OUT" --grids 0 1 2 3 4 5 6 7 8 9 10
python -m scripts.validation.streaming_reference "$OUT"
python -m scripts.validation.streaming_reference "$OUT" --orders 30 34 --mass 0.04 0.00027245
python -m scripts.validation.drag_budget
```
