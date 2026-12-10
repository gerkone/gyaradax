# A modal step for classical RK4 on the coupled linear stage

Use the polynomial \(p(z)=zR(z)\) to enclose the spectrum at a trial step. The factor \(R\) responds to the RK4 crossing. The factor \(z\) removes the unit multiplier of a stationary mode. One probe gives a region in the complex plane that can be used for every smaller step. It costs 640 forward stage applications with the parameters below, plus up to 32 to choose the trial. A second, potentially expensive step is needed if the estimate must come with a proof that it is within 10% of the first crossing. Its cost is given separately.

## What the step measures

Let \(L=\bigoplus_k L_k\) be the fixed, finite-dimensional, complex-linear stage on the active state, with \(k\) indexing \(k_y\). Each application includes the field solves, parallel closure, SAT, dissipation, collisions and drives used in time stepping. Use the actual evolved variable \(g\). If the stage is only real-linear on its stored coordinates, use its real representation and apply its complexification to a complex probe. That can require two real stage calls per complex application. All counts below use complex applications.

Write \(R(z)=\sum_{j=0}^4 z^j/j!\). For \(\cos\theta\le0\), let \(r(\theta)=\inf\{s>0:|R(se^{i\theta})|>1\}\). For a nonzero damped or neutral eigenvalue set \(c(\lambda)=r(\arg\lambda)/|\lambda|\). Set \(c(0)=+\infty\). The desired limit is \(h_*=\min_{\operatorname{Re}\lambda\le0}c(\lambda)\), with empty minimum \(+\infty\). For a positive, finite input cap \(D\), the operational target is \(H_*=\min(D,h_*)\). Report the margin against \(h_*\) with the input and nonlinear caps inactive. A tangency without an exit does not end the interval.

The guarantee is modal. Every damped or neutral eigenvalue satisfies \(|R(t\lambda)|\le1\) for every \(0\le t\le h_{\rm est}\) on the success event. There is no asserted power bound \(C\). A Jordan block at zero already permits growth of powers with all its multipliers equal to one. Physical growth, phase error, transient energy amplification and embedded error control are distinct observables.

## Why use this enclosure

**Powers of \(L\).** Even an exact spectral radius gives only \(r_0/\rho(L)\) with the inward half-disk radius \(r_0=2.61558\). It loses both the angle of the binding eigenvalue and its ordering against other clusters. A finite list of Ritz values may choose a trial step. Narrowing a certified disk to the observed Ritz angles requires independent evidence that it contains all the omitted eigenvalues in those sectors. The existing implementation uses 256 powers and rescales each application. [Coupled modal estimate](/system/user/volkmann/gyrokinetics-jax/docs/numerics/linear-timestep.md) · [Current stage probe](/system/user/volkmann/gyrokinetics-jax/gyaradax/solver/cfl.py)

**Numerical range.** Given a positive definite \(H\) on the active variables, set \(A=H^{1/2}LH^{-1/2}\). The support in direction \(\phi\) is the largest eigenvalue of \((e^{-i\phi}A+e^{i\phi}A^*)/2\). An action costs one forward and one adjoint application, plus metric operations. A Lanczos Ritz maximum gives a lower bound. Constructing an outer polygon requires upper bounds on every support. Check the entire scaled polygon. If \(hW(A)\) is inside the RK4 region, applying the Crouzeix and Palencia inequality to the polynomial \(R(hz)^n\) gives \(\|R(hL)^n\|_H\le1+\sqrt2\) for every \(n\). Tadmor gives this numerical-range stability criterion for RK methods. Intersecting the polygon with the closed left half-plane retains a modal enclosure for damped modes but loses that full-operator power conclusion. [Crouzeix and Palencia](https://doi.org/10.1137/17M1116672) · [Tadmor, Theorem 4.2](https://doi.org/10.1002/cpa.22238)

For an energy estimate, \(g^*Hg/2\) must equal the discrete positive free energy with the fields eliminated, including quadrature, SBP weights and the field response on active coordinates. The electrostatic calculation gives \(H=P^{1/2}CP^{1/2}\) in its stated setting. Extending it to electromagnetic blocks or another closure requires checking the corresponding energy identity. Drives enter the directional Hermitian parts of the full operator. Dropping them can move eigenvalues in either coordinate. The documented high-shear rectangle already gives \(0.00109002\) before the safety factor against \(0.00133167\). This is a reason to test a spectral enclosure first. [Electrostatic energy derivation](/system/user/volkmann/gyrokinetics-jax/docs/numerics/sbp-timestep.md) · [Solver coordinates and fields](/system/user/volkmann/gyrokinetics-jax/docs/numerics/index.md)

**Powers of \(R(hL)\).** The spectral mapping is the one wanted at the trial step. However, an exact zero mode gives radius at least one, and a physically growing mode can give radius above one at a good step. Accepting \(\log\rho(R(hL))/h\) below a positive physical growth rate can admit a damped eigenmode with spurious amplification between one and the physical threshold. Subtracting a growth rate from \(L\) changes the RK4 polynomial applied to each damped eigenvalue. The filtered enclosure below needs neither a growth-rate threshold nor a converged eigenvector. [SBP and RK stability review](/system/user/volkmann/gyrokinetics-jax/investigations/literature/sbp-timestep-limits.md) · [Embedded control review](/system/user/volkmann/gyrokinetics-jax/investigations/literature/rk-step-control.md)

## A matrix-free lower bound on the crossing

For block \(k\), choose any finite positive scale \(\tau_k\). A concrete pilot uses at most 32 Arnoldi applications, ranks all damped Ritz values by first exit, and takes the smaller of the earliest candidate and \(D\). An empty list, breakdown without a candidate, or unusable pilot gives \(\tau_k=D\). A previously measured positive scale is also sufficient. The pilot has no acceptance residual. Missing an outer ladder mode or exchanging the two damped clusters changes only the test scale. [Earlier Arnoldi experiment](/system/user/volkmann/gyrokinetics-jax/investigations/gene-cfl/README.md)

Set \(P_k=p(\tau_k L_k)\), with \(p(z)=zR(z)\). For \(q\) fresh independent standard circular complex Gaussian vectors \(w_j\) in the block, measure \(Y_k=\max_j\|P_k^m w_j\|_2\). Each complex coordinate has mean squared modulus one. Do not normalize the initial probe unless its norm is restored. For a block failure allocation \(0<\delta_k<1\), put

\[
\epsilon_k=\sqrt{-\log(1-\delta_k^{1/q})},\qquad U_k=(Y_k/\epsilon_k)^{1/m},\qquad E_k=\{z\in\mathbb C:|zR(z)|\le U_k\}.
\]

Conditional on the pilot, select a unit left eigenvector \(u\) of \(P_k\) for an eigenvalue of largest modulus. For every probe, \(\|P_k^m w_j\|_2\ge\rho(P_k)^m |u^*w_j|\). Each \(|u^*w_j|^2\) has the exponential law of mean one. The probability that all \(q\) projections have modulus below \(\epsilon_k\) equals \(\delta_k\). Hence \(\Pr\{\rho(P_k)>U_k\}\le\delta_k\). Polynomial spectral mapping gives \(\tau_k\sigma(L_k)\subset E_k\) on the complementary event. This uses one left eigenvector in the proof, even for a defective matrix. The calculation uses none. The confidence cost does not depend on cluster spacing or the number of modes.

The set \(E_k\) is compact because \(p\) has nonzero leading coefficient. Compute its safe scale

\[
s(U)=\inf_{\substack{z\ne0,\ \operatorname{Re}z\le0\\ |zR(z)|\le U}}\frac{r(\arg z)}{|z|},\qquad a_k=\min(D,\tau_k s(U_k)).
\]

Equivalently, a proposed \(b\in[0,D]\) passes if there are no real \(x,y,t\) with \(x\le0\), \(|p(x+iy)|^2\le U_k^2\), \(0\le t\le b/\tau_k\), and \(|R(t(x+iy))|^2>1\). These are real polynomial inequalities of fixed degree. They define a monotone test in \(b\), including all components of the enclosure and all earlier steps. Exact real root or sign isolation is one definition of the scalar operation. A production scalar implementation can round \(U_k\) up, return a verified lower endpoint for \(a_k\), and count its loss in the margin test below. A sampled boundary or a bisection on whether the endpoint alone is stable does not establish this test.

Every damped \(\lambda\) in block \(k\) now satisfies \(a_k\le c(\lambda)\) on the enclosure event. With \(a=\min_k a_k\) and \(\sum_k\delta_k\le\Delta\), the union bound gives \(\Pr\{a\le H_*\}\ge1-\Delta\). The probability covers all subsequent step choices using these same sets. Reusing an enclosure in the scalar calculation needs no fresh probe. Choosing another filter from the validation data and probing it again requires an additional failure allocation or an independent validation policy.

There is a positive lower bound even when the polynomial enclosure is loose or the scalar optimization is inconclusive. For \(p(z)=\sum_{j=1}^5 b_jz^j\), choose \(M=1+\max(U,|b_1|,\ldots,|b_4|)/|b_5|\). Every point of \(E\) solves \(p(z)-v=0\) for some \(|v|\le U\). The polynomial root bound gives \(|z|\le M\), so \(\min(D,\tau r_0/M)\) is available immediately. Zero measured output gives \(U=0\), whose set includes all roots of \(p\). It does not justify declaring \(L=0\). For unavailable validation data use exact block completion below instead of inserting a finite guess for \(U\).

## Physical growth and finite-power slack

Only the subset \(\operatorname{Re}z\le0\) enters the scalar step test. The derivation never requires the propagator to contract on a growing mode. A growing eigenvalue with \(|\tau_k\lambda|\le d\) contributes at most \(d\sum_{j=0}^4 d^j/j!\) to \(\rho(P_k)\). A slow physical mode can therefore be screened with this explicit inequality. A fast oscillatory growing mode needs its full complex argument in \(p\). A small positive real part alone gives no bound on its frequency. Such a mode or nonnormal transient growth can enlarge \(U_k\). The margin procedure below prevents either from forcing an arbitrarily small returned step.

For a finite-power margin diagnostic, define \(F_k=\|P_k^m\|_F\) and choose \(0<\gamma_k<1\). Since \(\mathbb E\|P_k^m w\|_2^2=F_k^2\), Markov's inequality and a union bound give \(U_k\le V_k=(F_k\sqrt{q/\gamma_k}/\epsilon_k)^{1/m}\) except with probability at most \(\gamma_k\). For a normal block, \(F_k^2=\sum_{\lambda\in\sigma(L_k)}|p(\tau_k\lambda)|^{2m}\), counting multiplicity. This gives a check on the contribution of the dense cluster even before introducing nonnormality. The upper tail predicts tightness. It is separate from the safety probability. For \(b>0\) define

\[
B_k(b)=\inf_{\substack{\cos\theta\le0\\ v\ge\tau_k r(\theta)/b}} |vR(ve^{i\theta})|.
\]

If \(V_k<B_k(b)\), then \(a_k\ge\min(b,D)\) for the exact scalar operation on that upper-tail event. The strict comparison excludes every scaled point whose first exit could precede \(b\). One may substitute the measured \(U_k\) in this comparison. With all block inequalities satisfied for \(b=\alpha H_*\), the fast lower estimate has relative deficit at most \(1-\alpha\) on the joint event, whose failure probability is at most \(\Delta+\sum_k\gamma_k\). This gives a finite-grid test of a proposed margin. The supplied crossings do not specify \(F_k\).

For example, take \(L=\lambda I+KN\) with \(N^2=0\) and \(N\ne0\). Write \(v=\tau\lambda\). Then \(p(\tau L)^m=p(v)^m I+m\tau K p(v)^{m-1}p'(v)N\). At a generic \(v\) the second term can be made arbitrarily large with the eigenvalue and its first crossing fixed. Thus eigenvalues and relative cluster spacings alone cannot yield an unconditional 10% bound for this probe. A computed lower step and an independent upper bound on the crossing can yield it.

## Closing the margin and bounding the work

Maintain bounds \(a\le H_*\le b\) on the enclosure event. Start with the block lower bounds and \(b=D\). Any independently established upper bound on a block's first exit can reduce \(b\). For instance, proof that a damped eigenvalue has \(|R(t\lambda)|>1\) gives \(H_*\le t\), so replace \(b\) by \(\min(b,t)\). A Ritz crossing, a small residual or growth of a single trajectory cannot serve as this witness. A supplied measured crossing can guide the pilot without being used as a proof.

Use \(\eta=0.95\) and target deficit \(\mu=0.10\). If \(a=D\) is certified, return \(D\). Otherwise, as soon as \(\eta a\ge(1-\mu)b\), return \(h_{\rm est}=\eta a\). It follows immediately that \((1-\mu)H_*\le h_{\rm est}\le\eta H_*\). Apply \(\eta\) once, including when integrating with the existing safety-factor setting. A different user factor changes the stated margin. The certified-input exception returns \(H_*=D\) with zero deficit.

If the bracket remains wide, complete one unresolved block. A practical ordering is the block of earliest pilot crossing, followed by the blocks with the smallest current lower bounds. Replace its lower bound by \(H_k=\min(D,h_{*,k})\) and update \(b\leftarrow\min(b,H_k)\). Recompute \(a\) across all blocks and test again. Blocks already certified above the threshold need no further work once a sufficiently small upper witness is available. If inconsistent bounds are detected, discard the conflicting stochastic bounds and complete their blocks. The probability proof only needs the simultaneous enclosure event.

A deterministic matrix-free completion for a block of dimension \(d_k\) uses a full orthonormal basis. Apply \(L_k\) once to each basis vector. In a Krylov construction, an exact breakdown closes the current invariant span. Continue from an orthogonal complement until the span is full. Store the coefficients of \(Q^*L_kQ\), or simply use the coordinate basis. The complete finite matrix has exactly the block spectrum by similarity. Use its characteristic polynomial, isolate its roots, classify the sign of their real parts including exact zeros, and find the first exit by the scalar sign test on each damped ray. No iterative eigenvector acceptance is involved. Dimension, multiple eigenvalues and closure type do not change the count of \(d_k\) stage applications. This is a full spectral calculation with quadratic storage for the block. It is a worst-case backstop, potentially prohibitive on a large production block. Exact algebraic operations here presume exact data with decidable signs, for example algebraic matrix entries. For inexact data, validated cluster enclosures and one-sided crossing bounds suffice whenever they close the bracket.

After all blocks are completed \(a=b=H_*\). Thus the strict design returns a positive step in every outcome under the finite-operator, exact-arithmetic assumptions, with failure probability at most \(\Delta\) for the joint modal and margin guarantee. If fast validation is skipped entirely, full completion is deterministic. If a modest fixed stage budget independent of \(d_k\) is compulsory, the fast estimate \(\eta a\) alone still has the stated safety probability and its measured margin bracket is \(1-\eta a/b\) as an upper bound on the deficit. It does not inherit the 10% theorem when the bracket is wide. This distinction matters when comparing setup costs with embedded error control.

Recommended first comparison uses one validation probe, \(m=128\), \(\Delta=10^{-16}\), and \(\delta_k=\Delta/K\) for \(K\) active blocks. This is a design choice to measure. A Horner application of \(p(\tau L)\) costs exactly five forward stage calls. Thus each block uses \(5mq=640\) validation calls, at most \(\min(32,d_k)\) pilot calls, and zero adjoint calls. With \(I\) the set of blocks completed, a conservative serial count in block applications is

\[
\sum_{k=1}^K [\min(32,d_k)+5mq]+\sum_{k\in I}d_k.
\]

All \(k_y\) blocks can share a full-grid stage call if their independent vectors are packed into the existing layout. Local dot products, scalings and Arnoldi updates must stay per block. The packed fast phase takes at most \(32+640\) full-grid calls. Sequential completions take at most \(\sum_{k\in I}d_k\) additional full-grid calls if only the full stage is exposed. Simultaneous completion of a preselected set takes \(\max_{k\in I}d_k\) calls with inactive columns masked. Timing a reduced block application and timing a full-grid call measure different work. Root isolation, orthogonalization, storage, field coefficient setup and compilation are outside the stage counts.

## Accounting for the earlier half-disk estimate

Let \(\lambda_b\) bind the first exit, \(r_b=h_*|\lambda_b|\), \(\rho=\rho(L)>0\), \(A_m=\|L^m w\|_2/\rho^m\), and \(f\) be the old safety factor. With an inactive input cap, the exact identity for the old estimate is

\[
\frac{h_*}{h_{\rm old}}=\frac1f\frac{r_b}{r_0}\frac{\rho}{|\lambda_b|}\epsilon^{-1/m}A_m^{1/m}.
\]

For K1 the proposed first factors are approximately \(2.76566/2.61558\) and \(565.7/544.4\), the latter only if the competing cluster actually attains the full spectral radius, including growing modes. These are the reported 5.7% and 3.9% *increases* on different denominators. The projection factor is \((10^8)^{1/256}\), the reported 7.5% increase. The factors multiply. The fractional step deficit is one minus the reciprocal of the whole product. The remaining factor includes probe overlap, multiplicity and nonnormal growth, and \(A_m\) can be below one. It is not independently known from the K1 crossing data. The old default \(f=0.95\) contributes another explicit factor. The reported change from 128 to 256 powers and the ratio \(0.00104755/0.00133167\) are different observations. Neither isolates a K1 finite-power penalty.

For \(q\) probes use the exact \(\epsilon\) above. For fixed allocation \(\delta\), fixed \(q\), and allowed projection inflation \(1+\xi>1\), the least positive integer exponent is \(m_q=\max(1,\lceil\log(1/\epsilon)/\log(1+\xi)\rceil)\). The smallest stage count for this *part* of the margin is obtained by minimizing \(q m_q\) over positive integers \(q\). Only \(q\le m_1\) can improve on one probe. The same calculation applies to \(p\), at five calls per power. Raising \(\epsilon\) beyond its stated quantile would spend more failure probability. Optimal total work for a target step also depends on the finite-power norms, geometry and any block completions. It cannot be inferred by optimizing the projection factor alone.

## Expected margins on the reference blocks

With the input cap inactive, the strict design returns between \(0.90h_*\) and \(0.95h_*\) on the joint success event. Completing all relevant blocks gives \(0.95h_*\). The table gives that endpoint and a separate prediction for the fast calculation. For the latter, use the reference crossing as trial scale for a retrospective test, set \(F(z)=|zR(z)|\), and first consider only the listed modes. Write \(U_{\rm listed}\) for the largest resulting \(F\). The spectral-only prediction for the fast returned fraction is \(\eta s(U_{\rm listed})\) when the listed modes attain the full filtered radius and the power bound is tight. This is a conditional prediction, not a statistical mean. The measurable prediction with a finite probe is \(\eta s(U_k)\) for \(\tau_k=h_*\) on a single block. Other blocks can reduce the global result.

| Case | Interval for the strict step | \(U_{\rm listed}\) at \(\tau=h_*\) |
|---|---|---|
| K1 | \([0.90,0.95]\times0.0050839377\) | \(\max\{F(\tau(-189.695+510.311i)),F(\tau(-149.863+545.517i))\}\) |
| E1 | \([0.90,0.95]\times0.0016731935\) | \(\max\{F(\tau(-574.752+1552.23i)),F(\tau(-454.07+1659.31i))\}\) |
| Z3 | \([0.90,0.95]\times0.0424396901\) | \(F(i\tau\,66.6458)\) |
| Z1 | \([0.90,0.95]\times0.0183253333\) | \(F(i\tau\,154.3452)\) |

Conjugates give equal \(F\). At an exact binding crossing \(F(\tau\lambda_b)=\tau|\lambda_b|\). On the imaginary axis \(|R(iy)|^2=1+y^6(y^2-8)/576\), so the exact neutral endpoint has \(F=2\sqrt2\). For K1 and E1 the competing clusters cross later at \(0.0050906\) and \(0.0016747\), despite their larger moduli. Either cluster can set the filtered radius. The scalar enclosure tests both without resolving their spacing. To predict an actual fast deficit, check the interior ladder, the other angles and blocks, the probes and the nonnormal powers. The reported eigenvalues alone specify neither that deficit nor the frequency of full completion. Howes has no resolved reference crossing. Use its value near \(0.00185\) only to choose a trial scale.

## Checks for implementation

1. Verify complex linearity and block independence on the actual active state. Include field solves, native and SBP closures, collisions, drives, twist-and-shift links and the packed zonal coordinates. Check the cost convention if complexification is needed.
2. Verify the scalar first-exit computation on the quoted half-disk minimum, the rays at \(-0.35\) and \(-0.26\), the imaginary identity and both competing crossings. Use the full measured complex values when available. Bound scalar rounding inward for the returned step.
3. Compute \(U_{\rm listed}\), \(s(U_{\rm listed})\), the four table endpoints and \(B_k(b)\) at the margin threshold. Compare with full spectra on tractable blocks. Check disconnected polynomial sets, a grazing contact, \(U=0\), an exact zero mode and an empty damped spectrum.
4. On K1, recover the actual maximum modulus, \(f\), \(A_m\) and the probe normalization from the same run. Evaluate the multiplicative attribution above. Report the high-shear deficit and the 128 versus 256 change independently.
5. Draw the validation probe independently after selecting trial scales. Generate its full complex Gaussian norm, use per-block log rescaling, and record \(U_k\), the scalar lower bound and the global bracket. A fixed seed reused on an operator selected using that seed lacks the advertised probability model.
6. On small blocks compare full polynomial radii, actual powers and probe bounds. Include a large Jordan coupling, a stationary mode, a slow growing mode and a fast oscillatory growing mode. Record when a physical mode dominates the filter, how often the bracket closes, and which blocks require completion.
7. Test a missed outer ladder mode and the competing damped clusters with a deliberately poor pilot. Resolve Howes independently before reporting its margin. For each case report pilot, validation and completion counts, packed versus block calls, peak storage, scalar enclosure cost and warmed wall time.
8. State the arithmetic model of the implementation. For a machine-level certificate, enclose the error in the actual stage powers and Gaussian measurements, use an upper endpoint for \(Y_k\), and verify any upper crossing witness. Unvalidated floating-point roots or classifying \(\operatorname{Re}\lambda\) with a tolerance can invalidate the theorem. A NaN stage with no valid operator or alternative access falls outside the assumptions.
9. In the embedded-control comparison, keep the same linear operator and physical end time. Count estimator setup and rejected RHS calls, record active input and nonlinear caps, and report errors in the growing mode frequency and growth rate at matched times. A modal margin alone predicts neither accuracy nor total cost.

## Open questions

Can the full stage expose a rigorously invariant short chain that supplies a cheap upper crossing witness on K1, E1 or Howes? Frequent full completion would make the strict design too expensive for these grids. How tight are the polynomial sets at one pilot scale, and does a different \(m\) reduce total stage calls including completions? Does the electromagnetic free-energy metric give a tighter independent lower bound on any limiting block? What validated rounding and sign information is available for nearly neutral modes? The four measured first crossings settle none of these implementation questions.
