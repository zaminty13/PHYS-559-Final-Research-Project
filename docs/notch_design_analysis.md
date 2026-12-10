# Can the shunt notch pass readout and still reject a displaced qubit?

**Conditional yes for the ideal circuit.** A fixed 150 fF branch capacitor and a SQUID with 5.5824 nH zero-flux inductance can tune the zero from 5.5 to 4.5 GHz. At independently specified notch settings this example passes at least 92.57% of incident readout power and gives at least 27.55 dB attenuation for a probe within ±10 MHz of the zero. Whether one current actually keeps the qubit inside that window is the separate tracking problem. The project has specified a readout threshold but has yet to specify a required attenuation or an admissible distribution of tracking errors.

## Exact response, bandwidth and the component trade

Assume equal, real, matched $Z_0=50\ \Omega$ ports, a zero-length through connection and a lossless series $L,C$ branch to ground. At each static bias $L$ is in H, $C$ in F and all frequencies below are in Hz. Let $X=2\pi fL-1/(2\pi fC)$ in ohms, $f_n=1/(2\pi\sqrt{LC})$ and $T=|S_{21}|^2$. The shunt node sees both lines. Voltage continuity and the shunt current give $S_{21}=2iX/(Z_0+2iX)$, hence

$$
T=\frac{y^2}{1+y^2},\quad y=\frac{2X}{Z_0}=\frac{f-f_n^2/f}{W},\qquad W=\frac{Z_0}{4\pi L}=\pi Z_0 C f_n^2.
$$

Rejection in dB is $A=-10\log_{10}T$. Half power occurs at $y=\pm1$, giving $f_\pm=(\sqrt{4f_n^2+W^2}\pm W)/2$. Their difference is exactly $W$ and their geometric mean is $f_n$. At a **fixed resonance**, $L\to sL$ and $C\to C/s$ preserve $LC$, raise $\sqrt{L/C}$ by $s$, narrow $W$ by $s$ and raise loaded $Q=f_n/W$ by $s$. During a flux sweep of **one physical capacitor**, $W\propto f_n^2$, so a constant linewidth across biases would describe a different design.

The original 1 pF, 1.0132 nH branch has $f_n(0)=5$ GHz, $W=3.927$ GHz, and $T(7\ {\rm GHz})=0.43255$. Increasing the junction current alone raises the ceiling but lowers $L$ and broadens the stopband. Reducing $C$ alone raises the ceiling but leaves $W$ at zero flux fixed. Meeting both requirements therefore calls for a higher branch impedance and the appropriate product $L_0 C$.

## Continuous readout requirement

Write $F=4.5$ GHz and $G=5.5$ GHz for the intended interval of notch centers, and $R=6.9$ GHz for the lower readout edge. For $f>f_n$, $y=(f/f_n^2-1/f)/(\pi Z_0 C)$ grows with $f$ and falls with $f_n$. Thus the global worst readout power for $f_n\in[F,G]$ and readout in 6.9–7.1 GHz occurs at $(G,R)$. The requirement $T\ge0.90$ is exactly $y\ge3$, or $X\ge75\ \Omega$. Therefore

$$
C\le C_{\max}=\frac{R/G^2-1/R}{3\pi Z_0}=176.495696\ {\rm fF}.
$$

For a 5.5 GHz zero-flux maximum this is equivalent to $L_0\ge4.744394$ nH and total critical current $I_\Sigma=\Phi_0/(2\pi L_0)\le69.3673$ nA. Recalculate the bound using the **actual** highest notch setting if offsets, tracking error, tolerance or design headroom extend it above 5.5 GHz.

## Finite mismatch and best achievable rejection

At fixed tuning let $\delta=f_q-f_n$. Substitution gives

$$
y=\frac{\delta(2f_n+\delta)}{W(f_n+\delta)}\simeq 2\delta/W.
$$

The exact acceptance interval for a chosen illustrative attenuation $A_*>0$ is $|f_q-f_n^2/f_q|\le W/\sqrt{10^{A_*/10}-1}$. The narrow-detuning form is $|\delta|\lesssim W/[2\sqrt{10^{A_*/10}-1}]$. This ties a tracking tolerance in MHz to a directly observable power fraction and the local linewidth. It also explains why a narrower notch improves readout at the expense of finite-error rejection.

For all $|\delta|\le D<F$, the largest $|y|$ for a fixed center occurs at $-D$. At that endpoint $|f/f_n^2-1/f|=D(2f_n-D)/[f_n^2(f_n-D)]$ decreases with $f_n$ (equivalently it is $D[1+f_n/(f_n-D)]/f_n^2$). Thus the conservative worst pair is $(F,F-D)$. The fixed capacitor must satisfy both bounds

$$
C_{\min}(D,A_*)=\frac{\sqrt{10^{A_*/10}-1}}{\pi Z_0}
\left[\frac1{F-D}-\frac{F-D}{F^2}\right]\ \le C\le C_{\max}.
$$

This defines a two-sided error guarantee at every center, including a lower test probe just outside the nominal qubit interval. For an actual qubit restricted to $[F,G]$, use its exact pair $(f_q(I),f_n(I))$. Even the in-band pair $(4.51,4.5)$ GHz, in qubit/center order, limits a 30 dB guarantee at 10 MHz with the allowed capacitor.

At the existing research stress point $D=10$ MHz, 20, 30 and 40 dB correspond to transmitted powers 1%, 0.1% and 0.01%. They illustrate possible requirements without selecting a new pass/fail criterion.

| Attenuation at ±10 MHz | Minimum $C$ | Compatible with readout upper bound? |
|---|---:|---|
| 20 dB | 62.631 fF | Yes |
| 30 dB | 198.953 fF | No |
| 40 dB | 629.429 fF | No |

At larger allowed $C$, rejection improves at fixed mismatch. Consequently **28.961 dB** is the best possible two-sided ±10 MHz guarantee at $C=C_{\max}$ for this family, exactly on the readout limit. At that boundary the largest uniform two-sided error magnitudes for 20, 30 and 40 dB are 28.123, 8.872 and 2.806 MHz respectively (positive roots of the exact inequality on the lower side). No choice of current ratio can change these bounds at a given pair of frequencies. It can reduce the mismatch one needs to tolerate.

## Example with readout margin

Choose $C=150$ fF for an illustrative point below $C_{\max}$ and set the zero-flux maximum to 5.5 GHz. With a symmetric pair $L_0=5.582434$ nH and $I_\Sigma=58.95385$ nA, or 29.4769 nA per junction. At the lower endpoint $L=8.33919$ nH and $u=\arccos[(4.5/5.5)^2]/\pi=0.266542$. This interval fits inside the previous illustrative positive-branch cutoff of 0.45. The resulting widths run from 477.129 MHz at 4.5 GHz to 712.749 MHz at 5.5 GHz. Worst readout power is 0.925707 at 6.9 GHz. I checked the 150 fF example independently using the existing connected scikit-rf network at 41 notch settings, both 10 MHz offsets and 51 readout frequencies per setting. The network returned 0.9257074083 minimum readout power and 27.55009737 dB minimum mismatch attenuation. The monotonicity argument above extends the readout result between samples. Direct substitution using unscaled series reactances gives the following worst attenuation across settings.

| Symmetric mismatch budget | 1 MHz | 10 MHz | 25 MHz | 50 MHz |
|---|---:|---:|---:|---:|
| $C=150$ fF | 47.55 dB | 27.55 dB | 19.62 dB | 13.71 dB |
| $C=176.495696$ fF | 48.96 dB | 28.96 dB | 21.02 dB | 15.07 dB |

For the 150 fF example, a 30 dB guarantee requires $D\le7.542$ MHz. The 43.5 MHz endpoint error in the illustrative same-flux transmon calculation would exceed even its 20 dB uniform allowance of 23.913 MHz. The two calculations use ideal components. Single-line feasibility requires evaluating the frequencies jointly under one command. [Tracking theory](shared_control_theory.md)

## Which changes could help in hardware?

| Change | Physical effect and constraint |
|---|---|
| Junction sum and filter capacitance | $f_n(0)\propto\sqrt{I_\Sigma/C}$ and $W(0)\propto I_\Sigma$. A smaller current narrows the notch. A suitably smaller $C$ restores or raises the resonance. Current and inductance describe the same degree of freedom. |
| Asymmetry | At given $I_\Sigma$, the ceiling and zero-flux width stay fixed. The minimum frequency becomes $f_{\max}\sqrt{\lvert d\rvert}$. Full half-lobe reach down to 4.5 GHz from 5.5 requires $\lvert d\rvert\le(4.5/5.5)^2$. A shorter usable bias interval imposes the stronger condition $G_d(u_{\max})\le4.5/5.5$. Asymmetry changes the tuning curve and bias sensitivity. |
| Mutual-inductance ratio and static offset | Shift which $L$ each qubit operating point sees. They can improve tracking on one lobe. Neither changes the physical ceiling, nor the $T(f)$ at a specified $L,C$. One fixed offset and one current trajectory must serve the whole interval. |
| External coupling | Direct shunting fixes the loading once $Z_0,L,C$ are chosen. An ideal impedance transformer reflecting the branch as $Z_{\rm seen}=a^2 Z_{\rm branch}$, with voltage ratio $a$, would narrow $W$ by $a^2$ and preserve the ideal zero. It acts like a rescaling of $L,C$ and retains the same tradeoff. A real coupling capacitor, tapped line or multi-element coupler changes the circuit. Derive its full response, loss and shifted pole/zero before counting it as an independent design improvement. |
| Internal loss | With series loss $R_s$ in ohms, the center power is $[2R_s/(Z_0+2R_s)]^2$. Even **aligned** 30 dB would require $R_s\le Z_0/[2(10^{30/20}-1)]\simeq0.816\ \Omega$. Finite detuning further tightens the bound. |
| Realizability | Small critical currents reduce allowable microwave branch current. Check $I_{\rm RF}\ll I_{\rm eff}$ on every bias, loop screening $2\pi L_{\rm loop}I_\Sigma/\Phi_0\ll1$ as a conservative scale, process spread, capacitance to ground and junction capacitance across the SQUID. Compare $1/(2\pi\sqrt{L_J C_J})$ to the whole probe band with the actual effective junction capacitance $C_J$. Reactive loading, parasitic modes and loss can erode both margins. Layout and calibration data are needed to evaluate them. |

The existing **component choice** fails both full tuning coverage and aligned readout screening. The existing **connection topology** admits a conditional design window. Under equivalent bare-port screening, Yan's adapted four-stage design already gives at least 55.91 dB throughout the entire candidate band with fixed components. A design advantage for one shared line would need an explicit cost or performance comparison and eventually the connected environment in Milestone 5.
