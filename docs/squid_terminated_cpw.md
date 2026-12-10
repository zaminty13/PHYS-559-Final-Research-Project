# A SQUID-terminated coplanar waveguide as a shunt notch

**8 December 2026 · local filter-development study.** Under the same shared-current sweep, the archived lumped filter tracks to 0.541 MHz. Adding a 100 pH coil gives 48.96 MHz maximum error. Replacing the coil with an illustrative 2 ps, 50 Ω coplanar waveguide (CPW) gives 648.30 MHz with the original junctions. Changing only the junction sum to restore the previous zero-flux peak brings this to **13.12 MHz**, with **96.49%** minimum readout power and **23.23 dB** worst nominal rejection. This example misses the historical ±10 MHz tracking allowance. It demonstrates how the spatial arrangement of the inductance and capacitance affects the prediction. Selecting a physical layout still requires device data.

## Circuit and design choices

~~~text
  matched 50 Ω port 1 ──────────●────────── matched 50 Ω port 2
                                │
                               C_s       series coupling capacitor
                                │
                               L_s       optional ordinary series coil
                                │
                            CPW Z_c, τ   lossless, one-way delay
                                │
                           ┌────┴────┐
                         L_J(u)     C_p  local RF capacitance, when supplied
                           └────┬────┘
                              ground
~~~

The original shunt branch has a series capacitor and SQUID inductance. At resonance the branch is a short, the two through ports share a voltage node, and power is reflected. The order of two ideal lumped series elements does not affect the two-port response. In the new layout the capacitor explicitly **couples the through line to the near end** of the stub, and the SQUID grounds its far end. When the line length and extra elements vanish, this layout recovers both complex scattering coefficients of the original circuit.

| Alternative | Physical role |
|---|---|
| Add an ordinary coil in series with the SQUID | Minimal model for a localized lead or series inductor with negligible shunt capacitance. Its inductance adds to the Josephson inductance. |
| Terminate the feedline itself in a SQUID | A lossless one-port has unit reflection magnitude and a tunable reflection phase. A second port and a coupling topology are needed to define forward transmission. |
| Connect a SQUID-terminated stub galvanically to the through tee | Provides a DC path to ground. Its transmission zeros solve \(Z_{\rm in}=0\). An input-open stub or an isolated resonator eigenfrequency does not in general produce a through notch. |
| Couple the terminated stub through \(C_s\) | Chosen here. The shunt branch can short at a finite frequency where the transformed stub cancels the coupling capacitor. Both ports and the DC blocking capacitor are explicit. |

The ordinary line inductance includes its geometric and kinetic contributions. For distributed parameters \(L'\) in H/m and \(C'\) in F/m, \(Z_c=\sqrt{L'/C'}\) and \(\tau=\ell\sqrt{L'C'}\) in seconds. The integrated values are \(L'\ell=Z_c\tau\) and \(C'\ell=\tau/Z_c\). Each line case uses \(L_s=0\) so its inductance is counted once. A SQUID **loop** inductance is a third physical quantity. It changes the flux–phase relation through circulating-current screening and cannot generally be inserted as a series lead. The present SQUID law assumes negligible screening.

The original transmon, its charge-basis calibration and the affine flux map come from [models/transmon.py](../models/transmon.py) and [shared_control/actuator.py](../shared_control/actuator.py). The study freezes \(u_f=r u_q+b\) using the same [`E-local5` trial definition](../shared_control/tracking.py) that produced the [archived cases](../results/shared_control/tracking/cases.csv), with \(r=1.024178612998627\), \(b=0\), and \(u=\Phi/\Phi_0\). For zero qubit offset \(u_q=M_q I/\Phi_0\). Absolute mutual inductances are unknown. The one current moves the numerical qubit from 5.5 to 4.5 GHz as the qubit flux rises from 0 to 0.260280 and the filter flux from 0 to 0.266573. All trials use this trajectory. The transmon's exploratory \(E_C/h=250\) MHz applies only to the qubit.

## Static boundary and measured quantity

Use \(e^{+i\omega t}\), \(\omega=2\pi f\), \(f\) in Hz, \(\Phi_0=h/(2e)\), and \(\varphi_0=\Phi_0/(2\pi)\) in Wb. With symmetric sinusoidal junctions, negligible loop screening, zero transport bias and a fixed flux during each RF probe,
\[
 I_{\rm eff}=I_\Sigma|\cos(\pi u_f)|,\qquad
 L_J=\varphi_0/I_{\rm eff},\qquad E_J=\varphi_0 I_{\rm eff}=\varphi_0^2/L_J .
\]
\(I_\Sigma\) is the sum of the two zero-flux critical currents. Currents in the CPW point from tee to termination. For node flux \(\phi(x,t)\) in Wb, \(V=\partial_t\phi\) and \(I=-(1/L')\partial_x\phi\). At \(x=\ell\), current continuity gives
\[
 I(\ell,t)=\phi(\ell,t)/L_J+C_p\,\partial_t^2\phi(\ell,t),\qquad
 Y_J=(i\omega L_J)^{-1}+i\omega C_p .
\]
This is the static, linearized SQUID boundary. At the near end, \(V_{\rm tee}=V(0)+[1/(i\omega C_s)+i\omega L_s]I(0)\). The literature supplies the terminating boundary. The capacitive tee and the resulting two-port calculation are the design studied here. [Johansson et al., Sec. II, Eqs. 6, 10 and 15](https://arxiv.org/pdf/1007.1058)

With \(Z_J=1/Y_J\), \(\theta=\omega\tau\), the line input and total shunt impedances are
\[
 Z_{\rm in}=Z_c\frac{Z_J+iZ_c\tan\theta}{Z_c+iZ_J\tan\theta},\qquad
 Z_b=1/(i\omega C_s)+i\omega L_s+Z_{\rm in}.
\]
Current conservation at the tee gives \(S_{21}=2Z_b/(2Z_b+Z_0)\) and \(S_{11}=-Z_0/(2Z_b+Z_0)\) for real, equal \(Z_0=50\,\Omega\) ports. A branch short gives \(S_{21}=0\). A branch open gives \(S_{21}=1\). \(T=|S_{21}|^2\) is incident power transferred to the second matched port. Rejection \(A=-10\log_{10}T\) is reported at the qubit probe, so the worst rejection is the **minimum** \(A\).

For numerical stability, the [model](../filters/squid_terminated_cpw/model.py) propagates numerator and denominator through the sine/cosine transfer matrix without division at tangent or plasma poles. For \(a=\omega L_J,\ b_J=1-\omega^2 L_J C_p\), it uses \(N=a\cos\theta+Z_c b_J\sin\theta,\ D=b_J\cos\theta-(a/Z_c)\sin\theta\), so \(Z_{\rm in}=iN/D\). The frequency of interest is the **first positive through zero**. Define
\[
 \psi=\theta+\operatorname{atan2}(a/Z_c,b_J),\qquad
 \alpha_s=\operatorname{atan2}(1-\omega^2 C_sL_s,\omega C_sZ_c).
\]
The equation \(\psi-\alpha_s=0\) brackets the fundamental without crossing a pole of the residual. This difference starts at \(-\pi/2\) and increases with frequency for positive passive components. Higher shorts occur at integer multiples of \(\pi\), opens at \(\psi=(k+1/2)\pi\). Reactance increases between poles. These properties give the minimum or maximum power over a continuous frequency window from its endpoints and any interior shorts or opens. No monotonic-readout assumption from the lumped filter is needed.

## Controlled comparisons

All branches use \(C_s=150\) fF. The archived zero-flux notch is **5.499635013 GHz**, slightly below the 5.5 GHz qubit. It implies \(L_J(0)=5.583175\) nH and \(I_\Sigma=58.9460\) nA. The example CPW has \(Z_c=50\,\Omega\), \(\tau=2\) ps, \(L'\ell=100\) pH and \(C'\ell=40\) fF. Impedance and delay are *exploratory*, with no measured chip length or substrate velocity assumed. The phase at the original peak is only 0.0691 rad. Even here the shunt electric energy matters because the inductive load reactance is several times \(Z_c\). For an inductive termination \(iX_J\), short-line expansion gives \(Z_{\rm in}\simeq i[X_J+\theta(Z_c+X_J^2/Z_c)]\). Adding only \(Z_c\tau\) omits the load-dependent term.

The peak-matched line changes only \(I_\Sigma\), from 58.946 to 76.054 nA, or 38.027 nA per equal junction. Its new \(L_J(0)=4.327244\) nH. This is a separate fabrication case. For a target peak the required load angle is \(\alpha_s-\omega\tau>0\) on this fundamental. With \(C_s=150\) fF, \(Z_c=50\,\Omega\) and \(L_s=0\), the limiting delay is **38.12 ps**. At equality the target requires a perfectly shorted termination. At longer delays even a perfect short places the fundamental below the target. The length sweep extends to 45.46 ps, a bare quarter wave at the original peak. There the original junctions give a 1.920 GHz zero at zero flux, while a coil having the same integrated 2.273 nH gives 4.636 GHz.

| Case, fixed \(r,b\) | First zero range (GHz) | Max / RMS tracking error (MHz) | Min readout power (%) | Worst nominal rejection (dB) | Worst imposed / additional ±10 MHz (dB) |
|---|---:|---:|---:|---:|---:|
| Archived lumped design, recomputed | 4.49946–5.49964 | 0.541 / 0.204 | 92.58 | 52.89 | 27.55 / 27.11 |
| Add 100 pH series coil, original junctions | 4.47273–5.45104 | 48.96 / 37.64 | 93.21 | 17.21 | 27.44 / 15.64 |
| 2 ps CPW, original junctions | 3.97873–4.85170 | 648.30 / 585.16 | 99.16 | 0.32 | 23.40 / 0.31 |
| 2 ps CPW, peak matched | 4.51312–5.49964 | 13.12 / 8.40 | 96.49 | 23.23 | 25.58 / 18.36 |
| Peak-matched fabrication case with −1% junction energy | 4.49078–5.47257 | 27.43 / 18.08 | 96.70 | 20.21 | 25.50 / 17.54 |
| Same with +1% junction energy | 4.53535–5.52656 | 35.35 / 32.12 | 96.27 | 14.84 | 25.67 / 12.76 |
| Peak-matched junctions plus illustrative 7.773 fF terminal capacitance | 4.42564–5.39425 | 105.75 / 89.54 | 97.62 | 8.16 | 24.90 / 7.25 |

For each of 1,025 biases, \(\Delta=f_n-f_q\). RMS weights uniformly in \(f_q\), and the readout minimum covers the full 6.9–7.1 GHz interval. Nominal rejection probes the actual \(f_q\). Imposed detuning probes \(f_n\pm10\) MHz without deterministic mismatch, while additional detuning probes \(f_q\pm10\) MHz with the filter fixed. The calculations include the entire interval between either pair of probe endpoints. Only the archived LC trial passes both the historical tracking and readout requirements in this sample. Plenty of readout power can pass even when the notch has moved away from the qubit. The matched line's largest mismatch and weakest nominal rejection occur at the 4.5 GHz qubit, where the zero sits 13.12 MHz above it. The additional-error floor there falls to 18.36 dB.

The ±1% trials scale both filter junction energies and critical currents together with fixed imbalance, geometry, capacitances, bias and qubit. None of the displaced cases is recalibrated. Real junction area changes can alter both critical current and capacitance. This is a one-factor sensitivity test and supplies no process yield. The terminal-capacitance case uses a value derived from the plasma screen below as a stress point. No device capacitance was fitted. The ideal infinite-depth zero itself has no measured depth specification. An isolated resonator frequency, a bare two-port rejection and a connected qubit relaxation rate are three different observables. [All cases](../results/squid_terminated_cpw/cases.csv) · [Paired operating points](../results/squid_terminated_cpw/tracking.csv)

## How classical is the filter SQUID?

The Josephson energy follows directly from the junction curvature. The charging energy \(E_C=e^2/(2C_{\rm eff})\) depends on the capacitance of the **common junction-phase coordinate**. For two identical parallel junctions in a stiff-flux, negligible-loop-inductance model, their barrier capacitances add. Pads, grounded/floating islands and attached modes can dress the coordinate. In a closed independent node basis, the charging coefficient follows the corresponding quadratic form of the inverse capacitance matrix. The grounded, coupled, distributed circuit can additionally require a mode-participation or impedance reduction. Needed inputs include junction areas and specific capacitance (or measured total junction capacitance), the pad/stray matrix, line geometry or measured \(Z_c,\tau\), and the actual connections and loading. The 150 fF series coupling capacitor and the transmon's island capacitance each have a different circuit role.

\(C_p\) in the RF load is the capacitance directly in parallel with \(L_J\). A local plasma estimate is \(f_p=1/(2\pi\sqrt{L_J C_p})\). The actual loaded mode frequencies follow the complete boundary condition above. At probe \(f\), the ratio of capacitive to inductive susceptance magnitudes is \(\omega^2 L_J C_p=(f/f_p)^2\). A 0.10 bound limits this *admittance* correction to 10% and permits an 11.1% increase in terminal reactance. The code accepts separate explicit charging and RF capacitances. When absent it leaves the corresponding energy ratio or plasma frequency blank. The default RF calculation drops \(C_p\) as an approximation.

| Filter SQUID scale | Original junctions, 5.5 → 4.5 GHz qubit | Peak-matched CPW junctions, same sweep |
|---|---:|---:|
| \(I_{\rm eff}\) (nA) | 58.95 → 39.46 | 76.05 → 50.91 |
| \(E_J/h\) (GHz) | 29.28 → 19.60 | 37.77 → 25.28 |
| \(E_J/E_C\) per fF of \(C_{\rm eff}\) | 1.511 → 1.012 | 1.950 → 1.305 |
| Minimum \(C_{\rm eff}\) for ratio ≥10 throughout (fF) | 9.88 | 7.66 |
| Minimum \(C_{\rm eff}\) for ratio ≥50 throughout (fF) | 49.42 | 38.30 |
| Maximum \(C_p\) for admittance correction ≤0.10 through 7.1 GHz at every bias (fF) | 6.02 | 7.77 |

Ratios 10 and 50 illustrate the energy scale. Neither is an experimentally established pass criterion. The calculation gives \(C_{\rm eff,min}=R e^2/(2E_J)\) for target ratio \(R\), and \(C_{p,\max}=0.10/[(2\pi\,7.1\,{\rm GHz})^2 L_J]\). The lowest \(E_J\) occurs at the 4.5 GHz qubit for both designs. **If both capacitances describe the same local capacitor**, then the plasma screen permits at most \(E_J/E_C=6.09\) at that bias for the original junctions, or 10.15 for the peak-matched line. The latter barely admits the illustrative ratio 10 and excludes 50. This conditional tension motivates measuring the junction and reducing the embedding circuit. The actual device's \(E_C\), ratio and phase fluctuations remain undetermined. For the illustrative constant \(C_p=7.773\) fF, the matched line's isolated local plasma estimate falls from 27.44 to 22.45 GHz. Even at that relatively high plasma frequency, the notch shifts appreciably. [Flux-dependent energies, bounds and drive limits](../results/squid_terminated_cpw/junction_regime.csv)

**Drive is a separate test.** Linearizing \(I_{\rm eff}\sin\delta\) requires small oscillating junction phase \(\delta\) and \(I_{J,\rm pk}\ll I_{\rm eff}\). For one driven matched port, KCL gives \(2V^+=2V_{\rm tee}+Z_0 I(0)\). Using \(I(0)=D I_J\), \(V_{\rm tee}=i[N+(\omega L_s-1/\omega C_s)D] I_J\) yields the complex transfer \(I_J/V^+\). For incident power \(P\), \(V^+_{\rm rms}=\sqrt{Z_0P}\). An illustrative peak phase of 0.1 rad corresponds in the linear model to \(P_{0.1}=(0.1 I_{\rm eff})^2/[2Z_0|I_J/V^+|^2]\). At a **7.0 GHz** drive the tightest such incident power over the matched CPW sweep is **5.23 fW (−112.81 dBm)** at the 5.5 GHz qubit. This is at the bare through port. A readout resonator, chip wiring and calibrated on-chip power would be needed to map it to a laboratory drive setting. No nonlinear compression threshold or switching power has been measured.

## SQuADDS assessment

SQuADDS can search geometry-linked qubit, cavity and coupled qubit–cavity designs from targets such as qubit frequency and anharmonicity, cavity frequency, coupling and linewidth. Its planar capacitance tools could supply a candidate pad capacitance matrix from an applicable layout. Those are concrete routes to priors for \(C_\Sigma,g,\kappa\) and hence a dispersive model. Filter barrier capacitance, flux-line mutuals, return geometry, CPW delay and kinetic inductance still require information about **this** device. I found no verified database record for this exact terminated tee. Exporting an identified, geometry-matched design with its units, reference planes and provenance would be a useful later integration. [SQuADDS design queries](https://lfl-lab.github.io/SQuADDS/source/tutorials/Tutorial-1_Getting_Started_with_SQuADDS.html) · [SQuADDS data and planar-capacitance tools](https://pypi.org/project/SQuADDS/)

The current Windows project environment is Python 3.14.7 with pandas 3.1.1. SQuADDS is absent from this environment. SQuADDS 0.5.3 declares Python ≥3.11 and lists 3.11–3.13 classifiers. The inspected 0.5.3 project metadata requires pandas <3 and brings additional database, simulation and scientific packages. A normal installation would require changing the existing pandas version. Python 3.14 installation was not tested. This milestone uses the existing SciPy, NumPy, Matplotlib and scikit-rf environment, with no SQuADDS runtime integration or commercial solver. [Distribution metadata](https://pypi.org/project/SQuADDS/0.5.3/) · [Developer package requirements](https://raw.githubusercontent.com/LFL-Lab/SQuADDS/master/pyproject.toml)

## Next decision for a connected system

The most informative next calculation is a **common loaded transmon–readout–filter circuit** for the shunt candidate, a no-filter control and the passive Yan design. Use the same qubit, coupling and target readout performance. First obtain the actual tee and resonator attachment geometry, \(L',C',\ell\), junction \(I_c,C_J\), pad and coupling capacitance matrix, loop inductance, signed mutuals/offsets, bare qubit/readout spectra, port impedances, loss rates, and delivered readout power. Useful measurements are a calibrated complex \(S\)-parameter sweep versus flux at low power, a power sweep, and the readout frequency/linewidth at known bias. These constrain quantities which the current two-port fit cannot identify independently.

1. Calculate \(g\) from the coupling network and zero-point matrix elements, or fit a measured avoided crossing. Use angular rates throughout this step. In the weakly dispersive transmon limit \(\chi\simeq g^2\alpha_q/[\Delta(\Delta+\alpha_q)]\), where \(\Delta=\omega_{01}-\omega_r,\ \alpha_q=\omega_{12}-\omega_{01}\), and \(2\chi\) is the state-dependent readout frequency difference. Verify against dressed transitions and check the dispersive conditions at every qubit bias.
2. Extract the readout-like pole of the loaded network. With the \(e^{-i\omega t}\) pole convention, \(\widetilde\omega_r=\omega_r-i\kappa/2\). \(\kappa=\omega_r/Q_L=\kappa_{\rm ext}+\kappa_{\rm int}\) is an energy decay rate. Identify the readout participation where modes hybridize. The present branch zero and notch bandwidth give no loaded readout linewidth.
3. Compute the radiative environment **at the qubit port**, including the readout coupling and dissipative ports. For weak loading in the harmonic limit, \(\Gamma_P\simeq{\rm Re}\,Y_{\rm env}(\omega_q)/C_\Sigma\). More generally use the qubit transition matrix element and bath spectral density or the dressed open-system poles. Separate internal losses from radiative loss and validate the single-mode far-detuned limit \(\Gamma_P\simeq(g/\Delta)^2\kappa_{\rm ext}\) for a flat bath. \(T_{1,P}=1/\Gamma_P\). [Houck et al., admittance and spontaneous emission](https://arxiv.org/abs/0803.4490) · [Blais et al., circuit QED](https://arxiv.org/abs/2005.12667)
4. Agree on a minimum \(T_{1,P}\), acceptable \(\kappa,\chi\), and calibration policy. Find the largest relative frequency displacement that meets those requirements at **every** bias. Introduce measured uncertainties and correlations, including junction area, after the nominal connected model is validated. This procedure would replace the exploratory ±10 MHz allowance. The present study computes none of those three connected-system observables.

## Reproduction and validation

From the repository root, with the existing virtual environment:

~~~powershell
.\.venv\Scripts\python.exe -m filters.squid_terminated_cpw.simulate
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
~~~

Pass `--out DIRECTORY` to the simulation for a second output tree. [Study script](../filters/squid_terminated_cpw/simulate.py) · [Plotting](../filters/squid_terminated_cpw/plotting.py) · [Focused tests](../tests/test_squid_terminated_cpw.py)

| Outputs under `results/squid_terminated_cpw/` | What to inspect |
|---|---|
| [Tracking figure](../results/squid_terminated_cpw/tracking.png) · [case metrics](../results/squid_terminated_cpw/cases.csv) · [sweep data](../results/squid_terminated_cpw/tracking.csv) | Qubit frequency and first zero on one trajectory, notch versus flux, signed error, frequency-weighted RMS and two-port performance. |
| [Transmission figure](../results/squid_terminated_cpw/transmission.png) · [complex spectra](../results/squid_terminated_cpw/spectra.csv) | Complex \(S_{11},S_{21}\) and transmitted power at two fixed biases. The figure clips display below −70 dB. Raw coefficients retain numerical residuals at ideal zeros. |
| [Inductance figure](../results/squid_terminated_cpw/linear_inductance.png) · [length sweep](../results/squid_terminated_cpw/length_sweep.csv) | Series coil and distributed line with equal total inductance, from zero delay through a bare quarter wave. |
| [Energy and capacitance figure](../results/squid_terminated_cpw/junction_regime.png) · [junction data](../results/squid_terminated_cpw/junction_regime.csv) | Filter \(E_J\), conditional charging and plasma bounds, and 7 GHz incident-power estimates. Empty energy or plasma fields indicate missing inputs. |

The baseline was **165 passed**. The full suite now has **175 passed, zero failed or skipped**, including 10 focused tests. Tests cover the old complex two-port and DC limits, known series-inductance and parallel-capacitance resonances, pole versus short, multiple modes in a band, unreachable fundamental, energy units, missing capacitances, drive normalization and invalid inputs. A separately wired scikit-rf tee uses a physical line section and explicit lumped elements, including a 72 Ω line between 50 Ω measurement ports. It checks complex scattering and extracts the first minimum independently. An inverse travelling-wave propagation check verifies the current through the Josephson inductance, including its separation from the capacitive current.

The 257-to-1,025-bias comparison changed RMS by at most 91 Hz. A separate 4,097-bias check changed RMS by at most 5.63 Hz and returned the same worst errors, rejection floors and readout minima for the seven trials. Using an independent load-reflection propagation formula at those biases gave \(|S_{21}|<3.1\times10^{-14}\) at the proposed zeros. Finite probe sweeps of 101 readout frequencies and 41 points per detuning interval agreed with the continuous-band power extrema to \(6\times10^{-15}\) absolute power fraction. These are numerical checks of the chosen linear topology. Measured layout, losses and excitation remain the determinants of physical validity.

All five new CSVs and four figures reproduced byte-for-byte into a separate directory. All 80 pre-existing result files retain their pre-milestone hashes.
