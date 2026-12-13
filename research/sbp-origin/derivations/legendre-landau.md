# Proposal for a speed and Legendre representation of the SBP origin

**Decision pending.** Test whether a native harmonic representation of a populated $k_x=k_y=0$ plane reduces time to a fixed physical time at matched accuracy. Keep the [staggered cylindrical operator](https://github.com/gerkone/gyaradax/blob/5294ea2/gyaradax/operators/sbp_landau.py) as the first reference. The [earlier prototype](landau.md) used different quadrature.

The present perpendicular bracket gives zero when any leg of its triad is the origin, since the two input wave vectors are then collinear or one vanishes. The linear stage is diagonal in perpendicular mode at the origin. A separate origin state is therefore possible. A homogeneous run initialized with a zero origin cannot exercise this proposal. Include a populated plane in every physics and timing test.

Assume fixed isotropic Maxwellians in one rest frame. Allow different species temperatures and omit the background equilibration source as in the [reference weak form](https://github.com/gerkone/gyaradax/blob/5294ea2/docs/numerics/sbp-origin.md#collisions-on-the-energy-box). Restrict the change to this plane. Finite perpendicular wave numbers introduce pitch-dependent gyroaveraging, as in [Frei et al.](https://arxiv.org/abs/2104.11480). Relative background flows, anisotropy and nonlinear collisions also require a new coupling analysis.

## Unknowns and symmetry

Use speed $r=|\mathbf v|$ and pitch cosine $\xi=v_\parallel/r$, and represent $h=\delta f/F$ (with the appropriate field response for the stage) by
$$
h_a(s,r,\xi)=\sum_{\ell=0}^{L-1}h_{a\ell}(s,r)\sqrt{2\ell+1}\,P_\ell(\xi).
$$
Here $r$ denotes total speed throughout. Give each species its own grid in $r/c_a$ with $c_a=\sqrt{2T_a/m_a}$. Take a spherical velocity cutoff independent of $s$ for each species, or the full half-line with suitable tails. The finite spherical domain has zero normal collision flux in the weak form. The orbit preserves speed. The previous cut in $(v_\parallel,\mu)$ is not a sphere, so changing the truncation requires convergence checks. The angular basis is orthonormal under $d\xi/2$.

Rotating both velocities leaves the collision bilinear form unchanged, including the unequal-temperature term. Different angular degrees therefore decouple by orthogonality of spherical harmonics. The axisymmetric distribution needs only $m=0$. The spatial quadrature factor multiplies both the weak collision form and its mass, and cancels in the strong rate. When the plasma parameters are uniform along the field line, every $s$ uses the same collision matrices, even when $B(s)$ varies. The stage inputs and fields can still vary with $s$.

For $S_k$ evolved species give species $a$ its own $R_a$ radial coefficients. Start with one common angular truncation $L$. Put $D_* = \sum_a R_a$ and stack the species in each harmonic. Each diagonal block combines self collisions with all test-particle terms from other species. A rectangular $R_a\times R_b$ off-diagonal block gives the response of $a$ to the perturbation of $b$. A fixed bath contributes only to the diagonal of its target. Cross-grid integration is part of assembly.

## Collision application on H100 and H200

$$
Y_\ell=A_\ell X_\ell,\qquad A_\ell=-M_{0,\ell}^{-1}K_\ell,
\qquad A_\ell\in\mathbb R^{D_*\times D_*},\quad X_\ell\in\mathbb R^{D_*\times b}.
$$

Here $M_0$ is the physical Maxwellian mass and $K$ the positive-sign weak stiffness. Fold the radial mass solve into the strong rate once. If assembling a weak stage instead, apply the species normalization of the reference before dividing by the stage mass. Keep the physical and stage energy metrics distinct for unequal densities and temperatures.

Use $b=n_s$ for real data and $b=2n_s$ for complex linear states, packing real and imaginary parts as independent columns. One strided batch of $L$ FP64 matrix products costs $2LD_*^2 b$ FLOPs and stores $8LD_*^2$ bytes of coefficients. With two species, $R_a=32$, $L=b=32$, this gives 32 products of a $64\times64$ matrix with a $64\times32$ matrix, 1 MiB of coefficients and 8.39 million FLOPs. Four species at the same resolution use 4 MiB. These are example shapes only.

If each array moves once, intensity is $D_*b/[4(D_*+2b)]$ FLOP/byte, only 4 in the first example. Small batches can underfill Hopper. Benchmark a batched dot first, then consider FP64 MMA tiles and fusion with the orbit and moment reductions. Include packing, launches and synchronization. There are no GPU measurements yet.

## Conservative assembly

For physical velocities $x,y$ let $d_{ab}p=\nabla_x p_a/m_a-\nabla_y p_b/m_b$. Use the same positive quadrature for both directions of each unordered pair, with the physical pair strength and a factor $1/2$ for a self pair. The weak integrand is

$$
F_a(x)F_b(y)\,(d_{ab}p)^T U(x-y)
\left[d_{ab}h+(h_a+h_b)(y/T_b-x/T_a)\right],
\qquad U(w)=(I-\hat w\hat w^T)/|w|.
$$

Represent $1,r^2$ in degree zero and $r$ in degree one exactly. The individual number tests have zero gradients. Total parallel momentum gives a zero gradient difference and total energy gives $x-y$, annihilated by $U$. In a closed connected mixture this gives $S_k+1$ left invariants in degree zero and one in degree one. Check for extra null modes. At equal temperature $K$ is a positive semidefinite Gram matrix. At unequal temperatures retain both directed responses and test left conservation without enforcing those same right null vectors. With a fixed bath include the bath exchange in the balance.

Test high-order radial elements and Maxwell-weighted polynomials. Enforce regularity $h_\ell=O(r^\ell)$ near zero and monitor the mass condition number at high degree. Split pair integration at equal **physical** speeds. For example, the heat-exchange kernel $2\min(r,q)^2/[3\max(r,q)]$ has a derivative jump there. In a preliminary unit-temperature test with masses 1 and 1.5, 22 Gauss nodes per speed and cutoff $4c_a$, unsplit integration missed the exchange by about 0.3% despite roundoff conservation. Splitting both domains at the crossing and cutoff left a relative error of $6.9\times10^{-7}$ against the infinite-domain Maxwellian integral. Vary cutoff and quadrature independently.

For an independent angular quadrature at speeds $r,q$, fix the two directions $u=(1,0,0)$ and $v=(t,\sqrt{1-t^2},0)$. Average the orientation of the pitch axis. At each direction take the normalized harmonic, its in-plane tangential derivative along increasing polar angle in this plane, and its normal derivative. With $d=|ru-qv|$, write $s_t=\sqrt{1-t^2}$ and $\lambda=\ell(\ell+1)$. The diagonal covariance of these three quantities at one direction is $\mathrm{diag}(1,\lambda/2,\lambda/2)$. Differentiating the addition theorem gives the block between directions
$$
\begin{pmatrix}
P_\ell&-s_tP_\ell'&0\\
s_tP_\ell'&tP_\ell'-(1-t^2)P_\ell''&0\\
0&0&P_\ell'
\end{pmatrix}.
$$
Contract the bracket components along the two directions perpendicular to $x-y$, namely $(q s_t,r-qt,0)/d$ and $(0,0,1)$. Use $dt/(2d)$ in magnitude, which becomes $dd/(2rq)$ from $|r-q|$ to $r+q$. This removes the integrable singularity for $r=q>0$. Positive quadrature on this interval preserves the Gram form. Very close unequal speeds can require many nodes. For the scan alternative below use analytic angular integrals or control the quadrature mismatch between local and nonlocal terms.

## Keeping the origin in harmonic coordinates

The [SBP origin](https://github.com/gerkone/gyaradax/blob/5294ea2/docs/numerics/sbp-origin.md) evolves independently of other Fourier modes for the current model. A separate origin state can stay in this basis through all RK stages. The [existing volume path](https://github.com/gerkone/gyaradax/blob/5294ea2/gyaradax/backends/cuda_kernels/kernels/sbp_volume.cu#L176) updates a nodal plane and its moments. A native harmonic state requires changing how that plane is stepped, how fields and moments are reported, and how restarts and diagnostics are represented. Keep one authoritative state. The remaining Fourier modes need no velocity coordinate change. Repeated interpolation to and from the original grid would add cost and can erase unresolved modes. Native checkpoint and restart are preferable.

Here is a compatible orbit construction. At speed $r$, let $F=\mathbf b\cdot\nabla s$ have constant sign, $A=\operatorname{diag}(1/B)$ and $S$ the skew periodic weak SBP derivative with $S1=0$. Let $X$ and $D$ be the orthogonal Legendre projections of multiplication by $\xi$ and $(1-\xi^2)\partial_\xi$. Both have only adjacent angular couplings. In the $\mathrm{norm}/(B|F|)$ spatial mass, the weak **advection** operator, up to $r\,\operatorname{sign}(F)$, is
$$
\mathcal L=AS\otimes X+\tfrac12(SA-AS)\otimes D.
$$
It enters the evolution with a minus sign. This is a discretization of $B^{-1}\xi\partial_s+\tfrac12 \partial_s(B^{-1})(1-\xi^2)\partial_\xi$. The commutator is symmetric, $X=X^T$, and $D+D^T=2X$. Hence $\mathcal L$ is skew. It annihilates an isotropic constant. With $e_0$ the first unit vector, $e_0^T D=2e_0^TX$ implies
$$
(I\otimes e_0^T)\mathcal L=SA\otimes e_0^T X,
$$
the cellwise density continuity identity. For a Galerkin radial discretization the weak speed multiplication matrix must also be symmetric and the field lift the appropriate adjoint. The commutator uses the same spatial stencil as $S$ with entry factors $A_j-A_i$.

Charge uses $\ell=0$, current $\ell=1$, and the pressure-balance moment uses $\ell=0,2$ since $1-\xi^2=2(1-P_2)/3$. Rebuild the force, constraints, field energy and damping in this metric. Preserve the electrostatic global current constraint and the local electromagnetic multiplier. The even-$n_s$ electrostatic issue is a spatial derivative issue and survives a velocity basis change. Magnetic trapping, the passing/trapped boundary and high-$\ell$ pitch-angle scattering stiffness require direct convergence and timestep tests. The full orbit couples degrees, so exponentiating collision blocks alone does not integrate the full stage exactly.

## Stability and comparison

Pitch scattering alone has eigenvalues $-\nu_D(r)\ell(\ell+1)/2$. For classical explicit RK4 this gives a local negative-real-axis step limit near $5.57/[\nu_D(r)L(L-1)]$. Measure the constrained spectrum and stable step, including low speeds, electron streaming and high-charge impurities. If necessary test an implicit collision stage with precomputed solves for $I-\gamma\Delta t A_\ell$ at fixed step. Use a Schur complement for the current multiplier and pressure response. A fully implicit orbit would additionally couple adjacent harmonics.

1. Reproduce the reference drag, recoil and heat exchange in a uniform field. Compare both discretizations independently with Maxwellian theory. Include physical electron mass, equal and unequal temperatures, two similar-mass ions, an impurity and a fixed bath. Audit the null space, dissipation and first radial cells.
2. Check continuity, force adjointness, charge, current, energy and restart through the full constrained RK stage. Compare acoustic waves, parallel conductivity and mirror relaxation with and without magnetic compression. Refine $L$ independently near the trapped boundary $|\xi|=\sqrt{1-B/B_{\max}}$. Converge speed, cutoff, spatial grid and timestep separately. Equal numbers of degrees of freedom do not imply equal errors.
3. At common errors record setup time, peak memory, synchronized stage time, stable step and wall time to the same physical time. Include cylindrical grids from $32\times12$ through $64\times32$, multiple field-line sizes and species counts, and non-tile-aligned shapes. Separate the populated-origin cost from whole-simulation time. Adopt a second representation only if the end-to-end benefit justifies the extra field, restart and diagnostic paths.

## Alternative for larger radial grids

For target and source velocities $x=r u$, $y=q v$ with unit vectors $u,v$, put $t=u\cdot v$, $d=|x-y|$. The nonlocal tensor is
$$
U(x-y)=-\nabla_x\nabla_y d.
$$
For $r<q$ the ordinary Legendre expansion $d=\sum d_\ell P_\ell(t)$ has coefficients
$$
d_\ell(r,q)=\frac{r^{\ell+2}q^{-\ell-1}}{2\ell+3}
-\frac{r^\ell q^{1-\ell}}{2\ell-1}.
$$
Exchange $r,q$ for $q<r$. This follows by multiplying the expansion of $1/d$ by $r^2+q^2-2rqt$ and using the recurrence for $tP_\ell$. At $\ell=0$ it gives $q+r^2/(3q)$. Double angular averaging against normalized harmonics gives the additional factor $1/(2\ell+1)$.

The key point is that **each ordered radial region has two separable terms**. Differentiating a product of two radial functions, one per side, preserves separation. Here is the contraction explicitly. In the $a\leftarrow b$ field-particle part of the positive-sign weak form $K$, the source is
$$
-\nabla_y h_b/m_b+(1/T_b-1/T_a)y h_b ,
$$
since $U(x-y)x=U(x-y)y$. Take $-1/m_b$ outside and write $\beta=m_b(1/T_a-1/T_b)$. For a term $f(r)g(q)P_\ell(t)$ of $d$, define
$$
D_{\ell,\beta}[g,h](q)=g'(q)[h'(q)+\beta q h(q)]
+\ell(\ell+1)g(q)h(q)/q^2 .
$$
Integration of angular gradient products gives $\ell(\ell+1)$, with no radial integration by parts. The term in $K$ for a target test $p$ and a source trial $h$ is proportional to
$$
\frac{D_{\ell,0}[f,p](r)\,D_{\ell,\beta}[g,h](q)}
{(2\ell+1)m_a m_b}.
$$
Include the expansion coefficient, radial Maxwellian measures and physical pair coupling. The two minus signs cancel. This works for self and cross field terms. The local test-particle contribution has both trial and test on the target and is assembled separately. The observed rank here applies to a single ordered region in a single harmonic before the radial mass inverse. It is not a global rank-two approximation.

For each species pair and harmonic, sort or merge the radial quadrature nodes by **physical** speed. This permutation is fixed. Accumulate the two source moments from below and the two from above each target. Evaluate the matching target factors, handle equal speeds once with the regular angular limit, and apply the transpose of the local test reconstruction. Overlapping basis supports require care when working with assembled entries instead of quadrature nodes. With compact radial reconstruction, a banded local operator and a linear-work radial mass solve, this takes $O(L R b)$ work for two species at a fixed number of samples per coefficient. High-degree global radial transforms would change this count.

For stability, propagate scaled sums using ratios of adjacent speeds raised to nonnegative powers. For example $F_i=\sum_{j\le i}(r_j/r_i)^\ell a_j$ satisfies $F_i=a_i+(r_{i-1}/r_i)^\ell F_{i-1}$. Affine maps compose associatively, so a warp or thread block can perform an inclusive scan. Use reverse scans for the other side. Handle small $\ell$ and the zero-speed limit analytically. Factoring common powers and combining the two terms carefully is important near equal speeds and high degree. Compare dense and scan applications on rough inputs as well as smooth functions. A diagonal or banded mass and local radial trial functions matter for this variant.
