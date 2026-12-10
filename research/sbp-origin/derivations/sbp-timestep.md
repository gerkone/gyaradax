# A classical RK4 timestep for field-coupled SBP streaming

This derivation covers the linear electrostatic system with kinetic electrons, a symmetric parallel-velocity grid, local quasineutrality, and the common-norm SBP closures. The numerical example includes the mirror term, magnetic drift, characteristic penalties at open ends, and parallel curvature damping. It uses zero profile drive, collision frequency, and perpendicular and velocity-space dissipation. This gives an independent deterministic timestep bound for this system. The solver uses the [general coupled linear estimate](linear-timestep.md).

## Put one linked chain in free-energy coordinates

Fix $k_y$ and follow the reciprocal $k_x$ links. Index every spatial sample $(s,k_x)$ on that chain by $i$. Each sample carries a vector over species, $v_\parallel$, and $\mu$. Use the following quantities from the discrete stage operator.

- $N_i=\Delta s\,w_i$ is the SBP quadrature weight, $M_i$ is the diagonal kinetic mass, and $P=NM$. The Parseval factor is constant on a chain and cancels.
- $H_i$ maps the evolved $g_i$ to the energy variable $h_i$. Here $f=g$, $\phi_i=r_i^*g_i/\ell_i$, and $H_i=I+b_i r_i^*/\ell_i$, where $b_i=(Z F_M/T)J_0$, $r_i$ is the charge quadrature, and $\ell_i$ is the active polarization diagonal. Exclude the inactive origin.
- $C_i=M_i^{1/2} H_i M_i^{-1/2}=I+u_i u_i^*$ is Hermitian positive definite. The charge quadrature is a positive scalar multiple of $M_i b_i$ in this metric. Both the quadrature and the field column are even in $v_\parallel$.

With $x=P^{1/2}g$, the discrete free energy is $W=x^* C x/2$. Thus $y=C^{1/2}x$ has Euclidean energy $W=\|y\|_2^2/2$. All adjoints and operator norms below are Euclidean in the indicated scaled coordinates.

## Include the twist-and-shift join in the derivative

Write $Q=ND$ for the assembled dimensionless first derivative with its central interface penalties. At an internal join, the coupling from the next block to the current block is $t_R t_L^*/2$ and the reciprocal coupling is its negative adjoint. Hence $Q+Q^*$ contains only the signed trace forms at physical ends. This is the SBP interface cancellation. [Carpenter, Nordström and Gottlieb](https://ntrs.nasa.gov/citations/19980019583)

The code factors the streaming coefficient as $U_i=a_i V$, with $a_i=\max_v |U_i(v)|$ and a common signed diagonal velocity matrix $V$. Put $S=(Q-Q^*)/2$. The kinetic scaling in `sbp_parallel_rhs` applies $\sqrt{M a}$ on the input $h$ and $\sqrt{M a}/M$ on the output. Substitution of $y$ therefore gives the conservative streaming matrix

$$
 B=\operatorname{diag}\sqrt{a/N}\ S\ \operatorname{diag}\sqrt{a/N},
 \qquad J=C^{1/2}(B\otimes V)C^{1/2},\qquad J^*=-J.
$$

Here $B$ has units of inverse time. The endpoint symmetric part of $Q$ is retained below together with the characteristic penalty. The geometry, block weights and interpolation across the join are already inside $B$.

## Reduce the coupled frequency calculation to a spatial matrix

In an orthonormal even/odd velocity basis, $C=\operatorname{diag}(C_e,I)$ and $V$ exchanges parity. Write $V_+$ for its diagonal map from odd to even coordinates on the paired half-grid. Reordering the components gives

$$
 J=\begin{pmatrix}0&T\\-T^*&0\end{pmatrix},
 \qquad T=C_e^{1/2}(I\otimes V_+)(B\otimes I).
$$

Squaring $J$ gives diagonal blocks $-TT^*$ and $-T^*T$. Thus the largest orbit frequency is exactly $\omega_{\rm orb}=\sigma_{\max}(T)$. To upper-bound it, calculate the local speed factor

$$
 c_i^2=\lambda_{\max}(V_+^* C_{e,i} V_+).
$$

In this electrostatic case the local matrix is diagonal plus a positive rank-one update. For any odd velocity vector $z$, let $w=(B\otimes I)z$. Then $\|Tz\|^2\le\sum_i c_i^2\|w_i\|^2$, which yields

$$
 \omega_{\rm orb}\le\widehat\omega_{\rm orb}
 =\sigma_{\max}\!\left(\operatorname{diag}(c_i) B\right).
$$

The final singular value only involves the spatial samples on one chain. This form keeps a large field response at the particular cells where it occurs. For constant $a,C,N$, the frequency factors into the spectral norm of the spatial derivative times the field-coupled characteristic speed. With $C=I$ it recovers bare streaming.

Classical RK4 has $R(z)=1+z+z^2/2+z^3/6+z^4/24$ and $|R(iu)|^2=1+u^6(u^2-8)/576$. Since $J$ is skew-Hermitian, $\Delta t\le2\sqrt{2}/\widehat\omega_{\rm orb}$ gives free-energy contractivity for the conservative orbit alone.

## Include the other terms in the undriven linear step

In $y$ coordinates write the chain operator as $L=J+K-D_f-D_\delta$. Here $K$ is the remaining skew-Hermitian part and $D_f,D_\delta$ are positive semidefinite. The following bounds use the terms in `sbp_parallel_rhs` and the undriven electrostatic drift in the JAX backend.

- **Mirror, field gradient and magnetic drift.** Call the code's cell-local `remainder(h)` map $R_0$, and put $R_m=M^{1/2}R_0 M^{-1/2}$. The local matrix is $K_i=C_i^{1/2}[(R_m-R_m^*)/2-i\,\operatorname{diag}(k\cdot v_d)] C_i^{1/2}$. Thus $\|K\|=\max_i\|iK_i\|_2$.
- **Open-end loss.** For an end with outward sign $n_f$, the net loss in trace coordinates is $P_f=P_{\rm incoming}-n_f V/2$. The characteristic split makes it positive semidefinite. Specifically, with face field metric $C_f$, it equals $C_f^{-1/2}|C_f^{1/2}n_f V C_f^{1/2}|C_f^{-1/2}/2$. Write $F_f y=\sum_i t_{f,i}\sqrt{a_i/N_i}\, C_i^{1/2} y_i$. Then $D_f=\sum_f F_f^*P_f F_f$. The trace supports of distinct physical ends are disjoint for these block sizes, so $d_f=\|D_f\|$ is the largest eigenvalue across the small face matrices $P_f^{1/2}(\sum_i t_{f,i}^2 a_i C_i/N_i)P_f^{1/2}$. A periodic chain has $d_f=0$.
- **Parallel curvature damping.** Let $\delta$ be the code's undivided second difference on the chain, including its zero row at a missing neighbour. Set $G=\operatorname{diag}(\mathtt{disp\_par}\, M |U|_{\rm diss}/12)$ and $A=G^{1/2}\delta P^{-1/2}$. The implemented inverse field map gives $D_\delta=C^{-1/2} A^* A C^{-1/2}$. Since $C\succeq I$ here, a computable upper bound is $d_\delta=\max_v \|A_v\|_1\|A_v\|_\infty$, where $A_v$ acts on space at one velocity and species.

For any normalized eigenvector, the real and imaginary parts of $y^* L y$ now give the enclosure

$$
 -d\le\operatorname{Re}\lambda\le0,\qquad
 |\operatorname{Im}\lambda|\le\omega,\qquad
 d=d_f+d_\delta,\qquad \omega=\widehat\omega_{\rm orb}+\|K\|.
$$

Choose the largest $h$ for which $|R(hz)|\le1$ throughout this rectangle. By the maximum modulus principle only the edges need checking. On each edge $|R|^2$ is a real polynomial of degree at most eight, so evaluate its endpoints and its stationary points. The scaled rectangles are nested, allowing bisection. Take the minimum $h$ over all active chains, then apply the safety factor. This is a sufficient **modal** CFL bound. On a nonnormal damped chain, one-step free-energy contractivity would additionally require $\sigma_{\max}(R(hL))\le1$. A physical drive, other dissipative operators, or a different RK polynomial requires its own contribution to the stability analysis.

## Check on the high-shear box

The FP64 case uses `sbp_4_2`, $q=1.5$, $\hat s=3$, $\epsilon=0.18$, 16 parallel cells, 65 radial modes, two binormal modes, and an $8\times4$ velocity grid for each of two species. The geometry uses `ikxspace=5` and `krhomax=1.4/15`. In ion/electron order the masses are $(1,0.000272)$, the thermal speed ratios are $(1,60.6)$, the charges are $(1,-1)$, and both species have unit density and temperature. Parallel damping uses `disp_par=1`. The first nonzero code $k_y$ is $0.08379617$. The 69 active chains comprise 64 zonal chains and five nonzonal chains.

| Quantity | Result |
|---|---:|
| Limiting conservative frequency, direct parity-block solve | 2172.8471 |
| Upper bound from the spatial matrix | 2176.9347 |
| Mirror, field-gradient and drift norm on the limiting chain | 194.5586 |
| Open-end loss norm and curvature loss bound | 613.5186 and 279.6628 |
| Conservative-orbit step, with safety factor 0.95 | 0.00123431 |
| Full undriven rectangle step, before safety factor | 0.00109002 |
| Full undriven step, with safety factor 0.95 | **0.00103552** |
| Measured RK4 crossing on the fast damped eigenmode | 0.00133167 |
| Former separate-rate timestep estimate | 0.00195435 |

The spatial frequency bound exceeds the direct frequency by 0.19%. Two mirror-related twist-and-shift chains attain it. The fast damped mode of the actual stage RHS has $\lambda=-75.793+2168.926i$. Applying the reconstructed energy-coordinate matrix and the stage RHS to the same random complex state on one limiting chain gave a relative difference of $2.5\times10^{-15}$. A fixed-step run of that RHS for 512 classical RK4 steps at the full bound with safety factor reached $t=0.5301841$ and $W/W_0=0.216243$. This check used the analytic endpoints and disabled per-mode normalization.
