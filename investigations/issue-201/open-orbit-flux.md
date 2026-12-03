# Orbit energy on an open field line

The boundary condition determines which part of the orbit work to keep. We prescribe **zero incoming characteristics** at the ends of a finite, nonzonal field line. On a trace satisfying that condition, the discrete orbit loses exactly the energy carried by the outgoing characteristics. On a general grid state, weak enforcement of the boundary condition also removes energy proportional to the squared incoming amplitude. Both statements hold for complex states before time integration.

## From the closed identity to the open identity

Let $g$ be the mixed state, $f$ the physical distribution, and $h=Hg$ its energy conjugate. Write $M$ for the local positive kinetic quadrature and $N$ for the diagonal spatial quadrature, including the cell spacing. The local field solve commutes with $N$. With $J=NM$ and $H$ self-adjoint and positive in $M$, the discrete energy and orbit contribution are
$$
W=\tfrac12 g^*JHg,\qquad
\dot W_{\rm orb}=\operatorname{Re} h^*J Lh .
$$
Here $L$ returns an update to **$g$** given **$h$**. For a closed line the earlier correction prescribed $JL+L^*J=0$. Let $B_b h$ now extract the characteristic amplitudes at face $b$, and let $\Lambda_b$ be the diagonal matrix of signed speeds in those coordinates. The extension prescribes
$$
JL+L^*J=-\sum_b B_b^*|\Lambda_b|B_b .
\tag{1}
$$
This follows by polarization of the quadratic work identity derived below. In particular, if one fixes the skew part of a reference $L_0$, the unique corrected operator is
$$
L=L_0-\tfrac12(L_0+J^{-1}L_0^*J)
       -\tfrac12 J^{-1}\sum_b B_b^*|\Lambda_b|B_b .
\tag{2}
$$
Equation (1) alone leaves the reversible transport undetermined. Skewing a one-sided stencil can satisfy (2) and still give an inconsistent strong derivative on outgoing waves. We specify that part using a cell-centered summation-by-parts derivative and test its action on smooth outgoing solutions. [Closed-line correction](skew-orbit.md#orbit-work) · [Earlier two-field face calculation](../../docs/issue-201.md#incoming-characteristics-after-the-two-field-solve)

## Field solve and face characteristics

Set $F=(Z/T)F_M$, $\psi=J_0\phi+C_B B_\parallel$, and $h=f+F\psi$. The local solves give $\phi=q^*f$, $B_\parallel=r^*f$, $A_\parallel=c^*g$ and $f=g+bA_\parallel$. Thus
$$
H=(I+FJ_0q^*+FC_B r^*)(I+bc^*).
$$
Here $q^*,r^*$ are the rows **after** the coupled electric and magnetic-pressure solve. Omit a field's column and moment when it is absent. This product follows the actual order of the field solve and includes the parallel current response. Define $T=M^{1/2}HM^{-1/2}$. The implementation checks Hermitian symmetry and positivity in every cell. Only the span of the normalized field columns and moment rows requires a check, since $T$ equals the identity on its orthogonal complement.

The principal parallel equation uses the signed RHS convention $g_t=U\partial_s h+\cdots$. For the benchmark geometry $U=-f_{\rm fun}(s)v_{\rm th}v_\parallel=a(s)V$. Choose $a=\max |U|$ over the species and velocity bins at each cell. Then $a>0$ and $V$ is a constant real diagonal. Set $C=\sqrt{aM}$ and trace $x=Ch$ to the face. The continuum boundary power is $n_b x_b^*Vx_b/2$, with $n_b=-1$ on the left and $+1$ on the right.

Use the linear face trace $t_b=(3/2,-1/2)$ from the nearest two cells inward. Set $x_b=t_b Ch$ and $T_b=t_b T$, checking again that $T_b$ is positive definite. Freeze coefficients at that face and diagonalize
$$
n_bT_b^{1/2}VT_b^{1/2}=Y_b\Lambda_bY_b^*,\qquad
S_b=Y_b^*T_b^{-1/2},\qquad z_b=S_b x_b=B_b h .
$$
In frozen coefficients $T_b^{-1/2}x$ is proportional to the energy-normalized state. Its outward-normal principal matrix is the displayed Hermitian matrix times the positive scalar $a_b$. We have put the factor $a_b$ in the squared trace amplitude, so $\Lambda_b$ uses speeds divided by $a_b$. In particular $S_b^*\Lambda_b S_b=n_b V$. A **positive** $\lambda$ propagates into the domain because the derivative appears with a plus sign on the RHS. Homogeneous incoming data require $(z_b)_{\lambda>0}=0$. A projector based on the sign of each particle's velocity generally acts on different amplitudes. [Field elimination and manufactured two-field controls](../../docs/issue-201.md#incoming-characteristics-after-the-two-field-solve)

## A stencil that realizes the balance

Take $N=\Delta s\,\mathrm{diag}(25/24,23/24,1,\dots,1,23/24,25/24)$ and define
$$
D=N^{-1}\Big[Q+\tfrac12\sum_b n_b t_b^*t_b\Big].
$$
The upper first and second diagonals of the skew matrix $Q$ are $8/12$ and $-1/12$, with the outermost first-neighbor links changed to $10/12$. The lower diagonals follow by antisymmetry. Direct substitution gives $D1=0$, $Ds=1$ and $ND+D^*N=\sum_b n_b t_b^*t_b$. The interior derivative is fourth order and the face rows are first order. [Cell-centered stencil derivation](../../docs/issue-201.md#a-cell-centered-boundary-test) · [Generalized summation by parts](https://doi.org/10.1016/j.jcp.2014.01.038)

To include geometry and mirror trapping, first write the undamped orbit in the continuum as
$$
U\partial_s h-U(\partial_s F)\psi+u_{\rm trap}\partial_{v_\parallel}f .
$$
This uses the native force coefficient $UF$. A symmetric split of the principal derivative has the action
$$
M^{-1}CV\partial_s(Ch)
 = U\partial_s h+\tfrac12 M^{-1}\partial_s(MU)\,h .
$$
The extra multiplier is real and diagonal. Its compensating term therefore drops out when taking the skew part of the remainder. For the other terms define
$$
Rh=-U(DF)\psi[h]+u_{\rm trap}D_v f[h],\qquad
R_{\rm skew}=\tfrac12(R-J^{-1}R^*J).
$$
The local inverse $f[h]=(I+FJ_0q^*+FC_Br^*)^{-1}h$ enters **inside** this adjoint. $D_v$ is the existing centered velocity derivative with zero exterior samples. This retains the closed correction's assumption of zero net flux at the velocity cutoff.

The reason to skew the *combined* volume operator follows from collisionless characteristics. Write $\mathcal V=U\partial_s+u_{\rm trap}\partial_{v_\parallel}$ at fixed magnetic moment. In a stationary Maxwellian equilibrium $\mathcal V F=0$, since the orbit conserves total particle energy. Also $\partial_{v_\parallel}\psi=0$ for the gyroaveraged electric and magnetic-pressure potentials used here. Consequently the unsplit physical orbit is
$$
\mathcal V f+UF\partial_s\psi
 =\mathcal V h-(\mathcal V F)\psi-Fu_{\rm trap}\partial_{v_\parallel}\psi
 =\mathcal V h .
$$
If $m$ is the continuous kinetic weight underlying $M$, phase-volume conservation and Maxwellian stationarity give $\partial_s(mU)+\partial_{v_\parallel}(m u_{\rm trap})=0$. Integration of $m\,\mathcal V|h|^2/2$ then leaves exactly the signed spatial face flux, with the assumed vanishing velocity-boundary flux. Streaming or trapping considered separately can have nonzero volume work. Taking the skew part of the combined discrete remainder enforces their cancellation. The split uses an explicit derivative of the equilibrium coefficient because the discrete derivative has no exact product rule. In varying geometry this also changes the finite-resolution interior stencil relative to the cyclic implementation. The four-row Cyclone intervention identified the source of growth. Equation (3) specifies a whole-chain discretization independently of those modes.

Let $P_b=S_b^*(\Lambda_b)_+ S_b$, where $(\lambda)_+=\max(\lambda,0)$. The implemented orbit operator is
$$
Lh=M^{-1}C\left[VD(Ch)-N^{-1}\sum_b t_b^*P_b\,t_b Ch\right]+R_{\rm skew}h .
\tag{3}
$$
The penalty is applied only to the incoming characteristic amplitudes. On a smooth admissible trace the linear extrapolation error is $O(\Delta s^2)$ and its lifted contribution is $O(\Delta s)$ at the edge. For a cyclic connection the face terms cancel and the prescribed work reduces to the earlier closed identity. [Open orbit implementation](../../gyaradax/operators/open_orbit.py)

**Proof of the work identity.** The remainder has zero real work by construction. Since $V$ commutes with $D$ and $N$, the summation-by-parts identity gives $\operatorname{Re}x^*NVDx=\sum_b n_b x_b^*Vx_b/2$. Lifting the face penalty contributes $-\sum_b x_b^*P_bx_b$. Combining the terms gives
$$
\dot W_{\rm orb}
=\sum_b z_b^*\big[\Lambda_b/2-(\Lambda_b)_+\big]z_b
=-\tfrac12\sum_b z_b^*|\Lambda_b|z_b .
$$
The negative-speed summands are the physical outgoing energy flux. The positive-speed summands are the cost of enforcing zero incoming data on a discrete trace that violates them. An interior state with zero face traces has zero orbit work. For a mode $g(t)=e^{\lambda t}g_0$, $\dot W=2\operatorname{Re}(\lambda)W$. Consequently the orbit alone admits no growing eigenmode. Adding magnetic drift of the form $-i\omega_d h$ with real diagonal $\omega_d$ preserves the bound. A cut through a longer chain that receives waves from outside requires incoming data from the exterior.

## Cyclone and verification

On the three-turn Cyclone harmonic with zero artificial damping, evaluate both RHS operators on each *original coupled eigenvector*. Entries below are contributions to $\dot W/(2W)$ in the deck's time units. The signed native and corrected columns use the same spatial quadrature. The two loss columns are positive magnitudes summed over both faces.

| Native checkpoint | Native orbit work | Corrected orbit work | Outgoing flux | Weak inflow loss |
|---|---:|---:|---:|---:|
| Dominant | +1.123914 | −96.889888 | 0.005916 | 96.883972 |
| Second | +0.800407 | −49.427600 | 0.022094 | 49.405506 |

The old eigenvectors have large incoming characteristic traces. The corrected numbers measure their instantaneous energy change at restart. The driven eigenvalues measured below use eigenvectors of the corrected full RHS. For the **zero-gradient** version of this undamped deck, the only other term is the real-frequency magnetic drift above. Thus (1) bounds the entire semi-discrete spectrum of that harmonic, independently of whether a mode overlaps either checkpoint. The budget script also checks this reduction against the assembled zero-gradient RHS on a complex state exciting every kinetic bin. The relative discrepancy in the kinetic norm was $1.1\times10^{-16}$. [Checkpoint budgets](results/cyclone-open-orbit-work.csv) · [Budget driver](scripts/open_orbit_budget.py)

### Driven Cyclone eigenvalues

The comparison uses the original three-turn Cyclone deck with its ion and electron gradients, all three electromagnetic fields, zero artificial damping, and the highest binormal harmonic ($k_\theta\rho=0.846076$). Both ends have zero incoming characteristics. Rates below are eigenvalues of the continuous-time discrete generator in the deck's GKW time units.

| Cyclone branch | Native growth | Corrected growth | Native frequency | Corrected frequency |
|---|---:|---:|---:|---:|
| Fast, dominant in the saved state | +1.123914 | −0.763223 | +1675.05897 | +1679.89497 |
| Second fast mode | +0.800408 | −5.495625 | +1714.64833 | +1722.70371 |
| Low-frequency growing mode | +0.297773 | +0.302865 | +1.27201 | +1.28885 |

For the fast pairs we followed the electron block at fixed magnetic moment from native to corrected coefficients, selecting successive eigenvectors by overlap. Continuations in steps of 0.01 and 0.005 reached the same two frequencies. We used the endpoints as seeds for inverse iteration with the complete field-coupled RHS and verified all six eigenpairs independently against their respective assembled generators. The largest absolute kinetic defect $\|Ag-\lambda g\|/\|g\|$ was $2.35\times10^{-9}$. The normalized potential overlap of the two slow modes was 0.99958. These three targeted pairs leave the rest of the driven spectrum unmeasured. Restarting the actual fast checkpoints also gives energy loss. The quantitative late-time RK4 decay depends appreciably on timestep at these frequencies, so the table uses direct generator eigenvalues. [Rates, defects and overlaps](results/cyclone-open-poles.csv) · [Kinetic states, time histories and reproduction scripts](/system/user/publicwork/volkmann/issue201-paired.8aMQfHGl)

### Independent GX check of the slow mode

The archived three-turn GX Cyclone calculation gives an independent estimate of the surviving low-frequency mode. The highest harmonic is $k_y\rho_s=0.7$ in GX and $k_\theta\rho=0.846076$ in the Gyaradax deck. GX used 32 poloidal points per turn, 48 Hermite moments and 16 Laguerre moments, with hypercollisions enabled. For this deck the GX-to-GKW rate factor is $C=1.964187074644368$. Multiplying rates by $C$ and dividing times by $C$ puts the two calculations in the same units. The ion diamagnetic frequency magnitude is $C(k_y\rho_s)(a/L_n)=C(0.7)(0.8)=1.100$. The corrected frequency is about 17% above this analytical scale. [GX input deck](/system/user/publicwork/galletti/xcode/runs/cbc_ke/gx/cbc_ke.in) · [Deck-specific conversion](/system/user/publicwork/galletti/xcode/runs/cbc_ke/meta.json)

The late-time GX frequency and growth diagnostics oscillate. For a superposition of two complex exponentials, the logarithmic derivative is $(a+bq)/(1+q)$, where $q=r\exp[(b-a)(t-t_0)]$. We fitted this expression to $\gamma+i\omega$ at $k_x=0$ over $11\le t\le18$, with complex parameters $a,b,r$ and $t_0$ the first fitted time. The table gives the faster-growing fitted component. Holding the fit fixed through $18<t\le20.36$ gave a complex-rate RMS prediction error of 0.00680. Varying the start time over 9, 11, 13 and 15 with the end fixed at 20.36 gave $\gamma=0.29593$–$0.29742$ and $\omega=1.28500$–$1.28593$. [GX diagnostic extract](results/cyclone-gx-ky07.csv) · [Fit and held-out check](scripts/fit_cyclone_gx.py)

| Slow-mode quantity (GKW units) | GX fit, $t=11$–18 | Corrected Gyaradax | Difference relative to GX |
|---|---:|---:|---:|
| Growth rate $\gamma$ | 0.296670 | 0.302865 | +2.09% |
| Frequency $\omega$ | 1.285593 | 1.288853 | +0.25% |

The agreement supports the identification of the surviving driven branch at the available resolutions. The window scan measures sensitivity to the fit interval at one GX resolution. Continuum errors and the damping rates of the two fast modes require separate cross-code checks. To reproduce the fit, run `python investigations/issue-201/scripts/fit_cyclone_gx.py` from the repository root. The CSV contains the late-time samples of `Grids/time` and the real-frequency and growth components of `Diagnostics/omega_kxkyt[:, -1, 0, :]` in the archived file's GX units. [Archived GX output](/system/user/publicwork/galletti/xcode/runs/cbc_ke/gx/cbc_ke.out.nc)

### Circular zonal residual and regression checks

The circular zonal density launch that motivated the stationary-orbit constraint uses a periodic line, $q=1.3$, $\epsilon=0.05$, $k_r\rho_{\rm thi}=0.025$, 48 poloidal cells, 24 magnetic moments and unit parallel damping. The corrected generator uses the cyclic work identity, the poloidally coupled zonal field solve and the protected stationary moment. The open Cyclone harmonic uses the open-face work identity and has no zonal stationary moment. These are boundary-specific implementations of the same free-energy prescription in the linear investigation drivers. The production solver still selects its native RHS. A replay of both zonal operators on the 320-velocity grid gives a normalized potential averaged over $80\le t\le200$ of 0.05803402 native and 0.07045455 corrected, against the independently calculated stationary value 0.07041913. The corrected moment stayed within $1.2\times10^{-15}$ of launch. [Zonal runs at both velocity resolutions](results/zonal-native-corrected.csv) · [Zonal operator and replay](skew-orbit.md#circular-zonal-constraint)

The regression tests solve an independent generalized characteristic eigenproblem for a coupled two-speed slab, check outgoing and incoming powers separately on arbitrary complex data, and refine a quadratic profile with outgoing waves at both faces. On 16, 32 and 64 cells the maximum strong residual was 0.11148, 0.05574 and 0.02787. The corresponding absolute flux errors were 0.01058, 0.002651 and 0.000663, giving second-order convergence of outgoing power. Electromagnetic tests exercise the local field solve with and without magnetic compression and check that replacing the orbit removes precisely the undamped native streaming, parallel forces and trapping. The separate artificial damping and physical drive in each investigation driver keep their own budgets. The work bound applies in continuous time. [Regression tests](../../tests/unit/test_open_orbit.py)

The open 3559, Waltz and strong-drive restart drivers select the replacement with the model argument **open-flux**. The CGYRO-matched 3559 driver accepts **--closure open --skew-orbit**. For the archived 3559 checkpoint driver, use its staged solver and compare.py as in the earlier replay, with the current orbit.py and open_orbit.py in that solver's operators directory. One-step FP64 RK4 runs exercised both 3559 entry points, the Waltz beta 0.005 deck and the strong-drive case at $k_y\rho_s=0.1$. The scope is a single open linear kinetic chain with local field solves. The closed zonal benchmark uses its own nonlocal field inverse. [3559 benchmark](scripts/benchmark_3559.py) · [Archived restart setup](skew-orbit.md#open-chain-replay)

To reproduce the Cyclone rows and regression checks from the repository root, use the project FP64 Python environment.

~~~bash
export PYTHONPATH=. JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1
export XLA_FLAGS=--xla_cpu_max_isa=SSE4_2
out=/system/user/publicwork/volkmann/issue201-overnight-20261202/outputs
deck=/system/user/publicwork/galletti/xcode/runs/cbc_ke/gyx_conv/dp0_s64/config.yaml
python investigations/issue-201/scripts/open_orbit_budget.py --check-undriven "$deck" \
    "$out/review-0700-dominant-pole-0.npz" "$out/review-0700-second-pole-0.npz"
python -m pytest -q tests/unit/test_open_orbit.py tests/unit/test_issue201_cyclic.py
~~~
