# Shared-current tracking theory

**Question.** As a single current sweeps a transmon through 4.5–5.5 GHz, how far does the filter zero move from the transition? The measured quantity needed for this question is the frequency difference at the **same physical current**. This document develops a static design hypothesis. Parameter values for a particular qubit, actuator and chip are still required.

## From two junctions to one flux-dependent potential

Use $h$ in J s, $\hbar=h/(2\pi)$, positive elementary charge $e$ in C, and flux quantum $\Phi_0=h/(2e)$ in Wb. Angles are in radians, $f$ is in Hz and $\omega=2\pi f$ in rad/s. Inductance and mutual inductance are in H, capacitance in F, current in A and energy in J. Use $j=q,n$ for the qubit and notch loops. The junction current law $I=I_c\sin\varphi$ and voltage law $V=(\Phi_0/2\pi)\dot\varphi$ give $IV=d[-E_J\cos\varphi]/dt$, hence $E_J=(\Phi_0/2\pi)I_c$. These are equilibrium Josephson relations. [Josephson (1962)](https://doi.org/10.1016/0031-9163(62)91369-0)

In a negligibly screening loop at normalized external flux $u=\Phi/\Phi_0$, take junction phases $\varphi+\pi u,\varphi-\pi u$. Adding their cosine potentials gives a cosine and a sine of the common phase. Define $E_\Sigma=E_{J1}+E_{J2}$, signed imbalance $d=(E_{J1}-E_{J2})/E_\Sigma$, $D(u)=1-(1-d^2)\sin^2(\pi u)$ and $G_d(u)=D(u)^{1/4}$. The complex sum $E_{J1}e^{i\pi u}+E_{J2}e^{-i\pi u}$ has magnitude $E_\Sigma\sqrt D=E_\Sigma G_d^2$ and phase $\gamma$. Consequently $U=-E_{\rm eff}\cos(\varphi+\gamma)$ where $E_{\rm eff}=E_\Sigma G_d^2$. A change of phase origin removes $\gamma$ for a static spectrum. A time-dependent change would add terms to the Hamiltonian. Equal junctions give $G_0=\sqrt{|\cos\pi u|}$. At half flux, $G_d=\sqrt{|d|}$, with finite restoring curvature only for nonzero imbalance. The sign of $d$ affects the phase but the static eigenfrequencies depend on $|d|$. [Koch et al., Sec. II E, Eqs. 2.15–2.18](https://arxiv.org/pdf/cond-mat/0703002)

## Transmon transition and an independent spectral calculation

Let $C_\Sigma$ be total island capacitance including junction, shunt and coupling contributions. With integer excess Cooper-pair number $n$, gate offset $n_g=Q_g/(2e)$ and offset charge $Q_g$ in C, electrostatic energy $(2en-Q_g)^2/(2C_\Sigma)$ gives $E_C=e^2/(2C_\Sigma)$. Quantization with $[\hat\varphi,\hat n]=i$ on the compact phase coordinate gives

$$
H_q=4E_C(\hat n-n_g)^2-E_{{\rm eff},q}(u_q)\cos\hat\varphi.
$$

Here $\varphi$ denotes the shifted phase and $e^{\pm i\hat\varphi}|n\rangle=|n\pm1\rangle$. Use integer states $-N,\ldots,N$, with diagonal entries $4E_C(n-n_g)^2$, nearest off-diagonals $-E_{{\rm eff},q}/2$ and zero matrix elements beyond the cutoffs. There is no wraparound link in charge space. Diagonalize the real symmetric tridiagonal matrix. For ordered eigenenergies $E_m$, $f_q=f_{01}=(E_1-E_0)/h$ and the anharmonicity in Hz is $(E_2-2E_1+E_0)/h$. Check increasing $N$, charge at the truncation boundaries, and $n_g$ periodicity in the converged result. Independent check: solve $[-4E_C\partial_\varphi^2-E_{\rm eff}\cos\varphi]\psi=E\psi$ on a phase grid with $\psi(\varphi+2\pi)=e^{-2\pi i n_g}\psi(\varphi)$ after gauging away $n_g$. Refine phase-grid spacing independently. [Koch et al., Sec. II A and Appendix B](https://arxiv.org/pdf/cond-mat/0703002)

For $E_{\rm eff}/E_C\gg1$, expand the potential near its minimum through $-\!E_{\rm eff}\varphi^4/24$. The quadratic oscillator has level spacing $\sqrt{8E_C E_{\rm eff}}$, with zero-point phase $(2E_C/E_{\rm eff})^{1/4}$. The diagonal fourth moment of $a+a^\dagger$ in oscillator level $m$ is $6m^2+6m+3$. Substitution gives

$$
E_m\simeq-E_{\rm eff}+\sqrt{8E_C E_{\rm eff}}(m+1/2)-E_C(6m^2+6m+3)/12.
$$

Taking the difference of the lowest two levels yields

$$
f_q\simeq A G_{d_q}(u_q)-b,\qquad A=\sqrt{8E_C E_{\Sigma,q}}/h,\quad b=E_C/h.
$$

Both $A$ and $b$ are in Hz. Pure harmonic theory contains only the first term. The quartic correction also gives anharmonicity $\simeq-b$. Higher powers contribute frequency errors of order $(E_C/h)\sqrt{E_C/E_{\rm eff}}$ in the large-ratio expansion. Charge dispersion, important near a symmetric half-flux point, is absent from this expansion. Check the ratio **at every bias** and benchmark the approximation against converged eigenvalues on the intended branch. [Koch et al., Sec. II C and Appendix C](https://arxiv.org/pdf/cond-mat/0703002)

## Notch and shared actuator

Small oscillations of the filter SQUID about its stable zero-transport-current minimum give $L_J=(\Phi_0/2\pi)^2/E_{{\rm eff},n}=L_0/G_{d_n}^2$. Here $L_0=\Phi_0/(2\pi I_{\Sigma,n})$ and $I_{\Sigma,n}$ is the sum of the two filter critical currents. With a fixed branch capacitor $C_n$, the series reactance vanishes at

$$
f_n=B G_{d_n}(u_n),\qquad B=(2\pi\sqrt{L_0 C_n})^{-1}.
$$

The protective shunt arrangement and the extension to unequal filter junctions are proposed design choices. The inductance derivation assumes quasistatic flux, small phase excursions and negligible parasitic or geometric reactance. The existing independently tunable shunt model uses equal junctions. Xiao uses a distributed midpoint-loaded resonator with a different mode equation. [Xiao et al., supplementary Eqs. S6–S9](https://arxiv.org/pdf/2507.06988v2)

Assume a linear magnetic response on one branch. For a single commanded current $I$, signed mutual inductance $M_j$, static offset $\Phi_{j0}$ and fixed coil orientation,

$$
u_j(I)=u_{j0}+m_j I,\qquad u_{j0}=\Phi_{j0}/\Phi_0,\quad m_j=M_j/\Phi_0\quad [\mathrm A^{-1}].
$$

For $M_q\ne0$, eliminating $I$ gives $u_n=r_M u_q+c$, $r_M=M_n/M_q$, $c=u_{n0}-r_M u_{q0}$. Geometry, trapped flux or fixed prebias can set these constants. The single experimental trajectory is a **line** in the two-flux plane. The absolute $M_q$ sets the current range and sensitivity to current noise. The ratio and relative offset determine the trajectory as a function of qubit flux. Shifting the current origin trades one offset for another. Each device's period in current is $\Phi_0/|M_j|$ when $M_j\ne0$. A zero mutual inductance leaves that device static. Count any independent bias hardware explicitly, even if held fixed during a sweep.

## Error, derivatives and exact tracking

Choose signed error $\epsilon=f_q-f_n$ in Hz. Within the quartic approximation write $G_q=G_{d_q}(u_q)$ and $G_n=G_{d_n}(u_n)$. Then

$$
\epsilon=A G_q-b-BG_n,\quad
\epsilon'=A m_q G_q'-B m_n G_n',\quad
\epsilon''=A m_q^2 G_q''-B m_n^2 G_n''.
$$

On the left primes mean current derivatives (Hz/A and Hz/A²). On the right they mean derivatives with respect to the respective dimensionless flux. For each loop,

$$
D'=-\pi(1-d^2)\sin(2\pi u),\quad D''=-2\pi^2(1-d^2)\cos(2\pi u),
$$


$$
G'=\tfrac14D^{-3/4}D',\qquad G''=\tfrac14D^{-3/4}D''-\tfrac3{16}D^{-7/4}(D')^2.
$$

Apply these only where $D>0$. Equivalently use $d f/d\Phi= (d f/du)/\Phi_0$. For nondegenerate charge eigenstates, the Hellmann–Feynman derivative is $d f_q/du=-(dE_{{\rm eff},q}/du)(\langle\cos\hat\varphi\rangle_1-\langle\cos\hat\varphi\rangle_0)/h$ in the static shifted basis. This provides a slope test independent of finite differencing.

* **Same flux and asymmetry.** On a genuinely tuning interval $\epsilon=(A-B)G-b$. The harmonic terms coincide throughout if $A=B$. For finite $b$, the constant and variable parts cannot both vanish. Matching zero-flux frequencies imposes $B=A-b$ and leaves $\epsilon=b(G-1)$. Over $G\in[s,1]$ with $s<1$, the best freely chosen amplitude for minimum worst absolute error is $B=A-2b/(1+s)$, found by setting the two endpoint errors equal and opposite. The residual bound is $b(1-s)/(1+s)$. This bound uses only amplitude freedom and permits endpoint mismatch.
* **Scale of the correction.** As an illustration, take $b=0.25$ GHz and $f_q(0)=5.5$ GHz, so $A=5.75$ GHz and $s=(4.5+0.25)/5.75$. Matching at zero flux gives $-43.5$ MHz error at the lower end. The amplitude-only minimax error is 23.8 MHz. These are quartic-approximation examples. The minimax choice puts the notch below 5.5 GHz at the upper endpoint, so a separate full notch-coverage requirement changes that optimization.
* **Different junction asymmetries at the same flux.** Set $x=G_q$ on an open monotone interval. $G_n^4=a+kx^4$ with $k=(1-d_n^2)/(1-d_q^2)$ and $a=1-k$. An identity $(Ax-b)^4=B^4(a+kx^4)$ would require the cubic coefficient $-4A^3b$ to vanish. Changing imbalance therefore cannot exactly cancel finite charging energy in this approximation. With $b=0$, equality on an interval requires matching amplitude and $|d|$ for tunable curves. The constant, single-junction limit has no tuning span.
* **Full transmon.** At fixed $n_g$ the static gap is a function of $E_{\rm eff}/E_C$. For positive Josephson energy the lowest two charge eigenvalues on the physical branch are simple, smooth analytic functions. For identical flux laws the ideal LC frequency is proportional to $\sqrt{E_{\rm eff}}$. Equality on an open interval would extend by analyticity along positive $E_{\rm eff}$, where the large-$E_{\rm eff}$ expansion already has a nonzero constant correction. Even unequal asymmetries at identical flux give a notch proportional to $(a+k(E_{\rm eff}/E_{\Sigma,q})^2)^{1/4}$, with no constant term at large energy for $k>0$. The continuation is a mathematical identity test, independent of whether the extrapolated bias is physically attainable. This argument assumes the ideal two-junction Hamiltonian, constant capacitances and a tuning interval. Use numerical spectra for the **size** of a finite-interval error.
* **Unequal mutuals and offsets.** These can alter the local slope and place devices at different curvatures. If both slopes are nonzero, simultaneous frequency and slope matching requires $B=(AG_q-b)/G_n$ and $r_M=A G_q'/(B G_n')$ evaluated at the chosen point. This is a constraint on hardware and fixed biases. One sweet spot and one nonzero slope cannot match there when both mutuals are nonzero. Two simultaneous sweet spots match slopes automatically. Matching curvatures there imposes an additional condition $A m_q^2 G_q''=B m_n^2 G_n''$. Unequal periods generally make alignment drift across lobes. In harmonic theory identical shapes can still coincide under period translations or sign reversal. For general affine maps test the functional identity over the interval or bound its residual. Local calibration alone gives no global guarantee.
* **Finite interval.** Taylor's theorem gives $|\epsilon(I)|\le|\epsilon_*|+|\epsilon'_*|w+\tfrac12 w^2\sup|\epsilon''|$ for $|I-I_*|\le w$ on a smooth branch. Thus a value-and-slope match can certify a useful interval only with a curvature bound and a physically derived allowable mismatch. At a common zero-flux maximum $G''(0)=-\pi^2(1-d^2)/2$. Even after matching frequency there, unequal amplitudes, asymmetries or mutuals generally leave a quadratic residual. Common current fluctuations give $\delta\epsilon\simeq\epsilon'\delta I$. Differential loop offsets instead enter as $A G_q'\delta u_{q0}-B G_n'\delta u_{n0}$. At a sweet spot use quadratic sensitivity.

## Which design freedoms are independent?

| Quantity varied | Independent combination and consequence |
|---|---|
| Qubit critical-current sum and capacitance | $A$ and $b$ depend on $E_{\Sigma,q}$ and $C_\Sigma$. Changing $E_C$ changes both $A\propto\sqrt{E_C}$ and $b\propto E_C$ at fixed $E_\Sigma$. Holding a chosen zero-flux transition $F$ instead requires $E_{\Sigma,q}/h=(F+b)^2/(8b)$ to this order. Reducing $b$ lowers residual error and reduces anharmonicity. |
| Different charging energies | Two hypothetical transmons with a common shape have difference $(A_1-A_2)G-(b_1-b_2)$. Matching one frequency leaves a changing mismatch when $b_1\ne b_2$. The filter capacitor sets its classical resonance and impedance. Treating it as an adjustable transmon charging-energy subtraction would change the model. |
| Filter $L_0,C_n,I_{\Sigma,n}$ | Only two of these are independent. $L_0$ is fixed by the current sum. Their product $L_0 C_n$ sets $B$ and their ratio sets impedance and rejection width. A larger zero-flux frequency alone gives no readout guarantee. |
| Junction imbalance | At fixed current sum the junctions have currents $I_\Sigma(1\pm d)/2$. Imbalance changes curvature and raises the half-flux floor, potentially costing coverage. Junction area may correlate critical current with capacitance. |
| Mutuals and offsets | $r_M,c$ shape the relative flux map, $m_q$ sets the current scale. Only one current varies during operation. Both offsets, a new current origin and an independent offset trajectory cannot all count as independent tuning freedoms. |

A physical assessment needs $E_C,E_{\Sigma,q},d_q,n_g,C_n,I_{\Sigma,n},d_n,M_q,M_n$, fixed offsets, available current range and uncertainties. Combining the resulting $\epsilon(I)$ with the exact bare-port mismatch inequality is the next design test. [Notch design analysis](notch_design_analysis.md)
