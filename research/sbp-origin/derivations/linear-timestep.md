# A modal timestep for the coupled linear stage

Let $g'=Lg$ denote one evaluation of the discrete linear stage. The input is the evolved distribution $g$. The stage solves for its fields, forms the physical distribution, and applies all enabled linear terms, including profile drives, collisions, and dissipation. Thus $L$ includes the actual velocity quadrature, parallel closure, boundary conditions, and electromagnetic response. Magnetic shear enters through these coefficients and the twist-and-shift links.

For an eigenmode with $Lg=\lambda g$, an explicit Runge–Kutta method advances its amplitude by $R(h\lambda)$. Define $r$ so that the closed left half-disk of radius $r$ belongs to the method's stability region. If $B\ge\rho(L)$, every mode with $\operatorname{Re}\lambda\le0$ then satisfies $|R(h\lambda)|\le1$ at

$$
h=\mathtt{fac\_dtim\_est}\;r/B,\qquad 0<\mathtt{fac\_dtim\_est}\le1 .
$$

A zero operator yields an infinite linear limit, so the input timestep still caps the step. The magnitude bound also limits $|h\lambda|$ on growing modes. Their physical growth and phase accuracy require timestep convergence checks. Nonnormal operators can exhibit transient amplification even with every damped eigenmode inside the stability region.

## Estimating the radius without assembling the matrix

Choose a unit left eigenvector $u$ for an eigenvalue of maximum modulus. For any vector $w$ and integer $m>0$,

$$
\|L^m w\|_2 \ge |u^*L^m w|=\rho(L)^m |u^*w|.
$$

For a fixed operator and an independent standard complex Gaussian $w$, $|u^*w|^2$ has the exponential distribution of mean one. Consequently

$$
B=\left(\frac{\|L^m w\|_2}{\epsilon}\right)^{1/m},\qquad
\Pr\{B<\rho(L)\}\le 1-e^{-\epsilon^2}\le\epsilon^2.
$$

This argument also applies to defective matrices and repeated eigenvalues. The implementation uses $m=256$ and $\epsilon=10^{-8}$. The projection margin contributes a factor of $10^{8/256}\approx1.075$ to the radius. The probability of underestimation is at most $10^{-16}$ **under the independent Gaussian model in exact arithmetic**. The production calculation uses a reproducible pseudorandom probe with seed zero. A fixed probe has no deterministic guarantee for an operator chosen to be orthogonal to it. This use of Gaussian projections is related to randomized matrix norm estimation. [Halko, Martinsson and Tropp, §4.1](https://arxiv.org/abs/0909.4061)

The calculation rescales the vector after each stage application and accumulates its log scale. Its setup cost is 256 linear RHS evaluations and its work vectors have the shape of one distribution. The resulting radius is stored in the precompute and reused across steps and solver blocks. Rebuild the precompute when changing the linear operator. Changing the timestep, safety factor, or integrator only changes how the stored radius is used.

On the native kinetic benchmark, increasing $m$ from 128 to 256 raised the classical RK4 cap from 0.00155921 to 0.00170850 with the same 0.95 safety factor. The warmed probe on one H200 took 0.55 s and 1.10 s, respectively. At $t=0.256$, the two settings required 165 and 150 steps. Median warmed integration times over three runs were 13.20 s and 12.00 s. Relative potential errors against a 786-step reference were 0.0162% and 0.0223%. At $t=0.064$ the same comparison gave 9.66% and 12.29% against a 393-step reference.

## Integrator radii

For the low-storage tableau in `explicit_rk.py`, the stage polynomials satisfy $P_1=1$, $P_{j+1}=1+a_jzP_j$, and $R=1+z\sum_j b_jP_j$. The maximum modulus principle reduces the half-disk check to the imaginary diameter and the semicircle. On the diameter, $|R(iy)|^2$ is a real polynomial in $y$. On the semicircle write $z=r e^{i\theta}$ and $R(z)=\sum_k c_k z^k$. For $x=\cos\theta\in[-1,0]$,

$$
 |R(z)|^2=\sum_k d_k^2 + 2\sum_{j>0}T_j(x)\sum_k d_k d_{k+j},
 \qquad d_k=c_k r^k ,
$$

where $T_j$ is a Chebyshev polynomial. Evaluating endpoints and all real stationary points on both boundaries gives the limiting radius. Checking the diameter includes RK4M's gap on the imaginary axis. The first loss of stability occurs on the oblique arc for classical RK4 and on the negative real axis for RK4M.

| Method | Radius used for the proposed stage step |
|---|---:|
| Classical RK4 | 2.61558 |
| Six-stage RK4M | 3.22336 |
| Relaxed RK4 | 1.63733 |

Relaxed RK4 uses the classical stages and a state-dependent final multiplier $\gamma$. For a scalar mode the multiplier has denominator $|R(z)-1|^2$ and numerator $N=2\sum_j b_j\operatorname{Re}[(P_j-1)^* z P_j]$. Its energy identity gives $|1+\gamma(R-1)|^2-1=2\gamma\operatorname{Re}(z)\sum_j b_j |P_j|^2$. A positive multiplier therefore suffices for modal stability on the left. [Ketcheson (2019)](https://doi.org/10.1137/19M1263662)

Writing $s=|z|$ and $x=\cos\theta$ gives

$$
48 N/s^2=48+48sx+s^2(32x^2-4)+s^3(16x^3-2x)+4s^4x^2+s^5x.
$$

On $s\in[0,1.63733],\ x\in[-1,0]$, every coefficient in the tensor Bernstein basis of degrees $(5,3)$ is positive (minimum $2.5285\times10^{-4}$). The first zero on the negative real axis is at $s=1.6373373$. The nonzero roots of $R(z)-1$ lie outside this disk. The stationary mode uses $\gamma=1$. For a superposition on a nonnormal operator the multiplier depends on the state, and the stepper checks its validity using the actual energy inner product. The modal radius describes the proposed step $h$. The solver records $\gamma h$ as elapsed time.

## High-shear regression

For the undriven electrostatic `sbp_4_2` box at $\hat s=3$, the coupled estimate gives $B=2372.000$ and $h=0.001047555$ at the default safety factor. The independently measured fast damped mode crosses the RK4 boundary at $h=0.00133167$. A 512-step FP64 run with automatic timestep selection and per-mode renormalization disabled reached $t=0.5363482$ and $W/W_0=0.212478$. The energy analysis gives the grid, species parameters, and independent reference calculation. [Electrostatic SBP reference](sbp-timestep.md#check-on-the-high-shear-box)
