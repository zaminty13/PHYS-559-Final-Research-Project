# Shared-current frequency tracking across 4.5–5.5 GHz

**Milestones 4A–4C · filter-development · 18 November 2026.** In a lossless, quasistatic two-port model, five of 21 one-current trials keep the notch within 10 MHz of every qubit setting and deliver at least 90% of incident power throughout 6.9–7.1 GHz. All five use 150 fF. A symmetric design with zero offset and coupling ratio 1.025 covers the entire center-frequency interval, has 1.920 MHz maximum tracking error, and gives 41.88 dB minimum actual rejection. A local slope match yields 52.89 dB but only 27.11 dB with an additional ±10 MHz displacement. Neither model matches the adapted passive Yan filter on both nominal worst-case metrics. Required protection and fabrication feasibility remain open.

## Physical model and evidence

Write energies divided by Planck's constant h (J s) in ordinary Hz. Flux quantum Φ₀=h/(2e) in Wb uses elementary charge e in C. Normalized flux u=Φ/Φ₀, offset charge n_g in Cooper pairs, integer excess pair number n, phase φ in radians, total island capacitance CΣ in F, charging energy E_C=e²/(2CΣ) in J. For negligibly screening loops with two sinusoidal junctions, define imbalance d=(I₁−I₂)/(I₁+I₂), D_d(u)=cos²(πu)+d²sin²(πu) and summed Josephson energy EΣ=Φ₀(I₁+I₂)/(2π). The summed cosine potential has amplitude E_J=EΣ√D. A static phase translation removes its phase shift. Neglecting loop inductance, parasitic modes and time-dependent flux drives is appropriate for this ideal static calculation. The spectrum calculation does not require large E_J/E_C. The approximation does. [Koch et al., arXiv:cond-mat/0703002v2, Sec. II, Eqs. 2.1–2.2, 2.11, 2.15–2.18 and Appendix B](https://arxiv.org/pdf/cond-mat/0703002v2)

H=4E_C(n̂−n_g)²−E_J cos φ̂ gives H_nn/h=4(E_C/h)(n−n_g)² and H_(n,n+1)/h=−E_J/(2h). Diagonalize the real symmetric tridiagonal matrix including both off-diagonals. E₀,E₁,E₂ are its three lowest energies. f₀₁=(E₁−E₀)/h, f₁₂=(E₂−E₁)/h and α=f₁₂−f₀₁. With g=E_J/h the slope is df₀₁/du=−g′(⟨cos φ⟩₁−⟨cos φ⟩₀). Physical df/dI is this slope times M_q/Φ₀. A perfectly symmetric junction pair at exactly half flux has a cusp in the positive-amplitude parametrization. The implementation leaves its derivative undefined there. No reported tuning trajectory reaches that point. The quartic estimate is f₀₁≈√(8E_J E_C)/h−E_C/h. [Implementation](../models/transmon.py)

Both devices see the same I in A. Φ_j=M_j I+Φ_j0 in Wb, where j=q,f and signed mutual inductance M_j is in H. Eliminating I yields u_f=r u_q+b, r=M_f/M_q and b=(Φ_f0−rΦ_q0)/Φ₀. Only r,b describe which frequencies pair. Set Φ_q0=0 for plots so x=M_q I/Φ₀=u_q. Without an absolute mutual inductance the ampere scale is undetermined. Geometry sets r approximately. Junction dimensions and capacitors set d, f_peak and the bandwidth. A nonzero b requires a stable differential static bias, which might require a separate trim source or trapped flux and calibration. Changing the one common current origin cannot create that differential offset. F adjusts the filter flux independently at each target. [Actuator](../shared_control/actuator.py)

For the stable small-signal filter, L_J=Φ₀/[2π IΣ√D_f], IΣ=I₁+I₂ in A, and f_n=f_peak D_f(u_f)^(1/4)=1/(2π√(L_J C)). C is the physical branch capacitor. The existing symmetric notch is extended to negative flux by evenness on |u_f|≤0.45. The transmon uses a single descending branch. For f in Hz, X=2πfL_J−1/(2πfC) in Ω, S₂₁=2iX/(Z₀+2iX), Z₀=50 Ω, T=|S₂₁|² and A=−10log₁₀T in dB. Worst rejection is the minimum A. For readout above the center, T increases with probe frequency, making 6.9 GHz the exact worst probe here. At fixed C and center, T also increases away from the center on either side, so the worst uncertain probe is an interval endpoint. [Port implementation](../shared_control/performance.py) · [Circuit derivation](notch_design_analysis.md)

## Numerical transmon

The oscillator expansion and Hamiltonian come from Koch. The 250 MHz charging energy, n_g=0, junction ratios, current map and 5.5 GHz peak are exploratory design inputs. The symmetric and asymmetric cases have the same zero-flux EJ sum. A numerical root for f₀₁(0)=5.5 GHz gives EΣ/h=16.602180882 GHz. Inverting the quartic expression gives 16.531250000 GHz, whose numerical f₀₁ is only 5.487647181 GHz. Conversely the quartic spectrum evaluated on the numerical calibration peaks at 5.512322602 GHz.

| Symmetric transmon | High end | Low end |
|---|---:|---:|
| u_q | 0 | 0.260279693 |
| E₀/h, E₁/h, E₂/h (GHz, common Hamiltonian zero) | −13.784973, −8.284973, −3.065795 | −9.035942, −4.535942, −0.325957 |
| f₀₁, f₁₂ (GHz) | 5.500000, 5.219179 | 4.500000, 4.209985 |
| α (MHz) | −280.821 | −290.015 |
| E_J/E_C | 66.409 | 45.417 |
| df₀₁/du_q (GHz per flux quantum) | 0 | −8.015452 |
| quartic minus numerical (MHz) | +12.323 | +15.362 |

The quartic error increases as the flux tunes down through the candidate band. It exceeds the proposed 10 MHz tracking budget everywhere in that band. At u_q=0.499, well outside the study's operating interval, E_J/E_C=0.2086. The approximate f₀₁ falls to 0.07298 GHz while the Hamiltonian gives 1.00113 GHz. In this limit individual charge parabolas and n_g matter strongly. Over 101 candidate biases, increasing the charge cutoff N from 4 to 6, 8, 10, 16 gives maximum f₀₁ differences versus N=32 of 39.27 MHz, 63.20 kHz, 12.16 Hz, 0.00053 Hz and 0.00012 Hz respectively. At production N=16 all three absolute energies and α converge within 0.001 Hz. [Spectra and convergence](../results/shared_control/transmon)

## All trial configurations

Every row has a continuously accessible **qubit** interval of 4.50000–5.50000 GHz. The interval in the table is the range of **notch centers reached at those same currents**. Peak is the physical zero-flux setting and may lie outside the paired branch. Δ=f_n−f₀₁, reversing the sign used in the earlier illustrative planning calculation. The three rejection columns give the minimum over current at (1) the calculated qubit, (2) a separate probe displaced ±10 MHz about f_n, and (3) an additional ±10 MHz around the calculated qubit. Only (3) combines deterministic and hypothetical error. P is the minimum readout power as a percent of incident power over every current and the entire readout band. The three flags are tracking, readout, and both. The tests require full qubit reach, max |Δ|≤10 MHz and/or P≥90% as appropriate.

| Case | C (fF) | Peak (GHz) | r | b | Paired center (GHz) | Max / RMS (MHz) | Actual / imposed / additional (dB) | P (%) | T/R/both |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| A-original | 1000 | 5.000000 | 1 | 0 | 4.13493–5.00000 | 500.000 / 434.380 | 11.96 / 42.55 / 11.75 | 41.05 | N/N/N |
| B-equal | 1000 | 5.500000 | 1 | 0 | 4.54842–5.50000 | 48.425 / 27.865 | 30.47 / 44.21 / 28.83 | 21.90 | N/N/N |
| C-r0.98 | 1000 | 5.500000 | 0.98 | 0 | 4.58763–5.50000 | 87.625 / 50.236 | 25.44 / 44.36 / 24.50 | 21.90 | N/N/N |
| C-r1.015 | 1000 | 5.500000 | 1.015 | 0 | 4.51840–5.50000 | 18.399 / 10.750 | 38.79 / 44.09 / 35.01 | 21.90 | N/N/N |
| C-r1.02 | 1000 | 5.500000 | 1.02 | 0 | 4.50827–5.50000 | 8.270 / 4.982 | 45.70 / 44.05 / 38.81 | 21.90 | Y/N/N |
| C-r1.025 | 1000 | 5.500000 | 1.025 | 0 | 4.49808–5.50000 | 1.920 / 0.846 | 58.36 / 44.01 / 42.51 | 21.90 | Y/N/N |
| C-r1.04 | 1000 | 5.500000 | 1.04 | 0 | 4.46715–5.50000 | 32.855 / 18.429 | 33.60 / 43.89 / 31.31 | 21.90 | N/N/N |
| C-anchor5 | 1000 | 5.473667 | 1 | 0 | 4.52665–5.47367 | 26.647 / 15.291 | 35.60 / 44.12 / 32.82 | 22.80 | N/N/N |
| C-local5 | 1000 | 5.499635 | 1.024179 | 0 | 4.49946–5.49964 | 0.541 / 0.204 | 69.37 / 44.02 / 43.58 | 21.91 | Y/N/N |
| D-b-0.004 | 1000 | 5.500000 | 1 | -0.004 | 4.57863–5.50000 | 78.631 / 48.509 | 26.35 / 44.32 / 25.31 | 21.90 | N/N/N |
| D-b0.002 | 1000 | 5.500000 | 1 | 0.002 | 4.53311–5.49995 | 33.111 / 17.570 | 33.73 / 44.15 / 31.43 | 21.90 | N/N/N |
| D-b0.004 | 1000 | 5.500000 | 1 | 0.004 | 4.51765–5.49978 | 17.655 / 8.040 | 39.14 / 44.09 / 35.24 | 21.90 | N/N/N |
| D-b0.0055 | 1000 | 5.500000 | 1 | 0.0055 | 4.50597–5.49959 | 8.710 / 5.741 | 48.08 / 44.04 / 39.97 | 21.91 | Y/N/N |
| D-b0.008 | 1000 | 5.500000 | 1 | 0.008 | 4.48632–5.49913 | 18.815 / 16.677 | 40.33 / 43.97 / 36.39 | 21.93 | N/N/N |
| E-equal | 150 | 5.500000 | 1 | 0 | 4.54842–5.50000 | 48.425 / 27.865 | 14.16 / 27.74 / 12.60 | 92.57 | N/Y/N |
| E-r1.02 | 150 | 5.500000 | 1.02 | 0 | 4.50827–5.50000 | 8.270 / 4.982 | 29.23 / 27.58 / 22.36 | 92.57 | Y/Y/Y |
| E-r1.025 | 150 | 5.500000 | 1.025 | 0 | 4.49808–5.50000 | 1.920 / 0.846 | 41.88 / 27.54 / 26.04 | 92.57 | Y/Y/Y |
| E-offset | 150 | 5.500000 | 1 | 0.0055 | 4.50597–5.49959 | 8.710 / 5.741 | 31.60 / 27.57 / 23.51 | 92.58 | Y/Y/Y |
| E-local5 | 150 | 5.499635 | 1.024179 | 0 | 4.49946–5.49964 | 0.541 / 0.204 | 52.89 / 27.55 / 27.11 | 92.58 | Y/Y/Y |
| E-qAsym | 150 | 5.500000 | 1.02 | 0 | 4.47684–5.50000 | 23.162 / 11.717 | 20.23 / 27.46 / 17.17 | 92.57 | N/Y/N |
| E-bothAsym | 150 | 5.500000 | 1.02 | 0 | 4.50868–5.50000 | 8.681 / 5.136 | 28.81 / 27.58 / 22.17 | 92.57 | Y/Y/Y |
| F-retuned | 150 | 5.500000 | — | — | 4.50000–5.50000 | 0.000 / 0.000 | ∞ / 27.55 / 27.55 | 92.57 | Y/Y/Y |

**A and B.** A cannot put a zero above 5 GHz at any bias. Even its independently accessible 4.5–5 GHz portion loses alignment on the shared trajectory. Its signed errors are −500 MHz at the top and −365.07 MHz at the bottom. B matches the 5.5 GHz peak with equal flux, yet at the low end the notch slope is −7.622 versus the qubit's −8.015 GHz per unit u_q. At the same numerical biases the quartic estimate gives Δ=−12.323 and +33.063 MHz at the top and bottom, versus approximately 0 and +48.425 MHz from diagonalization. If the approximate peak is calibrated separately to 5.5 GHz, the two ideal curves become f_n=5.5s and f_q≈5.75s−0.25 in GHz with s=√cos(πu); their difference at an approximate 4.5 GHz qubit is +43.48 MHz. Distinguish changing the spectrum from changing the calibration.

**C and D.** Altering r changes the slope with respect to the common current. A frequency-only match at a 5 GHz qubit (u_q=0.185804384) leaves 26.65 MHz of error. Matching value and logarithmic slope at that same bias gives r=1.024178613, f_peak=5.499635013 GHz, and both slopes −5.477589 GHz per unit u_q. The local constraints leave curvature differences, producing a finite 0.541 MHz maximum. The center falls 0.365 MHz short of exactly 5.5 GHz. With r=1.025 and f_peak=5.5 GHz both exact endpoint frequencies lie in the center range. A plausible fixed offset b=0.0055 also meets tracking with r=1, but needs static differential calibration. Its largest error is inside the interval at 5.321166 GHz. The −0.004 and +0.008 cases show that either sign or excessive magnitude can spoil the result.

**E and F.** Reducing C at the same center requires increasing L. The exact half-power width W=Z₀/(4πL)=πZ₀Cf_n² therefore shrinks. This passes more readout power and reduces rejection at a given error. Changing only C and L along the same center trajectory (C-local5 to E-local5) raises P from 21.91% to 92.58% but reduces the deterministic floor by 16.48 dB. In E-local5, f_n=4.499459437 GHz at f₀₁=4.5 GHz; actual rejection there is 52.89 dB. The additional-error floor is 27.11 dB at this bias. At the opposite end, f_n=5.499635013 GHz, the minimum readout is 92.5757% at 6.9 GHz and 7 GHz power is 93.3919%. All E rows pass readout. Unequal shapes matter: d_q=0.15, d_f=0 misses tracking; adding d_f=0.15 recovers the screen. These two cases reach 4.5 GHz at u_q=0.264191209. Other rows use zero imbalance. F is an independent reference with the ideal aligned transmission zero. Its finite-error floor establishes the intrinsic limit for the chosen 150 fF device.

The 5.5 GHz, 150 fF symmetric design requires L₀=5.58243 nH and IΣ=58.954 nA (29.477 nA per junction). At an exact 4.5 GHz center L=8.33919 nH; W spans 477.129–712.749 MHz. E-local5 needs a slightly different zero-flux L because of its slightly different peak. For its static circuit the junction sum fixes L₀, so these cannot be selected independently. A fresh wired-network check with 41 center settings, both finite-error endpoints and 51 readout probes reproduced F's 27.550097 dB and 0.925707408 minimum power. For exact centers from 4.5 to 5.5 GHz, the continuous 90% screen implies C≤176.4957 fF. The best uniform two-sided ±10 MHz guarantee for this direct-shunt family is 28.961 dB. This bound concerns imposed frequency displacement. Deterministic tracking errors much smaller than 10 MHz can give substantially stronger rejection. [Design window and bounds](notch_design_analysis.md)

## Interval weighting and numerical reliability

For the reachable qubit interval [a,b′], RMS²=∫Δ² df_q/(b′−a). Coverage is the summed qubit-frequency length satisfying |Δ|≤budget divided by the **entire required 1 GHz**. Integrating in frequency avoids over-weighting the flat sweet spot. Extrema searches bracket local extrema on two meshes and refine them between points, include both endpoints, and add signed-derivative roots before solving each threshold crossing. Comparison of 257 and 1,025 u_q points changes peak error by ≤0.000017 Hz, RMS by ≤462 Hz, coverage at 10 MHz by <1.4×10⁻¹² absolute fraction, and rejection floors by <1.3×10⁻¹¹ dB. This is numerical evidence on the tested smooth branches. The slope ratio is undefined where the qubit slope vanishes. Convergence does not establish the accuracy of the device assumptions. [Sampling and search](../shared_control/tracking.py) · [Numerical differences](../results/shared_control/tracking/refinement.csv)

| Case | ±1 MHz (%) | ±5 MHz (%) | ±10 MHz (%) | ±20 MHz (%) | ±50 MHz (%) |
|---|---:|---:|---:|---:|---:|
| A-original | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| B-equal | 2.09 | 10.44 | 20.85 | 41.61 | 100.00 |
| C-r0.98 | 1.17 | 5.84 | 11.66 | 23.27 | 57.74 |
| C-r1.015 | 5.25 | 26.38 | 53.20 | 100.00 | 100.00 |
| C-r1.02 | 10.74 | 56.31 | 100.00 | 100.00 | 100.00 |
| C-r1.025 | 73.30 | 100.00 | 100.00 | 100.00 | 100.00 |
| C-r1.04 | 3.34 | 16.56 | 32.71 | 63.56 | 100.00 |
| C-anchor5 | 3.78 | 18.89 | 37.77 | 75.52 | 100.00 |
| C-local5 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| D-b-0.004 | 0.16 | 2.13 | 6.27 | 17.15 | 57.64 |
| D-b0.002 | 9.92 | 26.01 | 40.30 | 66.89 | 100.00 |
| D-b0.004 | 8.62 | 57.57 | 75.00 | 100.00 | 100.00 |
| D-b0.0055 | 8.96 | 47.60 | 100.00 | 100.00 | 100.00 |
| D-b0.008 | 0.00 | 0.59 | 3.52 | 100.00 | 100.00 |
| E-equal | 2.09 | 10.44 | 20.85 | 41.61 | 100.00 |
| E-r1.02 | 10.74 | 56.31 | 100.00 | 100.00 | 100.00 |
| E-r1.025 | 73.30 | 100.00 | 100.00 | 100.00 | 100.00 |
| E-offset | 8.96 | 47.60 | 100.00 | 100.00 | 100.00 |
| E-local5 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| E-qAsym | 7.19 | 31.65 | 55.62 | 91.03 | 100.00 |
| E-bothAsym | 10.71 | 55.20 | 100.00 | 100.00 | 100.00 |
| F-retuned | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

## Comparison and physical interpretation

The existing Yan four-stage design adapted to a 7 GHz center and 600 MHz width gives 55.912 dB minimum attenuation and 99.9853% minimum readout in coupled modes; its lossless distributed representation gives 62.509 dB and 99.9139%. Both use the same target and readout intervals, without dynamic filter control. The benchmarks are ideal bare-port calculations. Xiao's damped readout pole yields a linewidth, which cannot be converted to this transmission percentage without a port model. For example, with a 6.45 GHz readout and 7 GHz filter, S10 gives 0.194726 MHz; on resonance, S10 and the full pole give 10.6667 and 11.5571 MHz. The previous audit's undefined relative linewidth at zero coupling and loose GHz-scale test tolerances concern only Xiao. [Yan et al., arXiv:2306.06258v3, Table I, Figs. 1, 4, Eqs. 1–5 and 7–10](https://arxiv.org/pdf/2306.06258v3) · [Xiao et al., arXiv:2507.06988v2, supplement I–III, Tables S1–S2, Eqs. S6, S8–S10](https://arxiv.org/pdf/2507.06988v2)

Tracking one narrow zero with the existing qubit line is a theoretical capability. The sampled designs establish no advantage over Yan for these two metrics. A possible advantage would need an actual system constraint, e.g. a measured need to transmit at neighboring frequencies within the passive stopband, or quantified footprint/loading differences. The decisive open question is what rejection the device needs at a realistic total relative frequency error. Smaller junction currents, loss, parasitic capacitance, loop screening, junction plasma frequencies, power handling, control bandwidth, flux noise and correlated fabrication errors could change the conclusion. The engineering screens do not define an attenuation target, readout fidelity or Purcell lifetime. My next decision would be to establish the rejection requirement and available mutual/offset and component tolerances with the advisor, then decide whether 4D is worthwhile. Measuring or simulating the connected qubit environment is a separate future study.

## Reproduce and inspect

Run from the repository root with the existing Windows environment:

~~~powershell
.\.venv\Scripts\python.exe -m shared_control.simulate
.\.venv\Scripts\python.exe -m shared_control.simulate --out "$env:TEMP\phys559-independent-run"
.\.venv\Scripts\python.exe -m pytest -q
~~~

Baseline 143 passed, 0 failed, 0 skipped. Final 165 passed, 0 failed, 0 skipped. The 22 added tests cover the charge and phase representations (Mathieu characteristic values), capacitance-dominated limit, independent finite-difference slopes, symmetries, invalid inputs, bias mapping, inverted frequency-grid integration, incomplete branches, peak refinement, physically wired RF responses and archived result hashes. The two independent output runs produced identical bytes for all 7 CSVs and 5 PNGs. All five figures were visually inspected. Each of 68 pre-existing outputs retained its SHA-256 hash. The baseline manifest covers 113 original files. The prior content of the three appended documents is preserved.

New source files: `models/{__init__,transmon}.py`, `shared_control/{__init__,actuator,performance,tracking,simulate,plotting}.py`. New tests: `tests/{test_transmon,test_shared_tracking}.py`. New documents: `docs/{milestone_4abc_baseline.json,milestone_4_tracking_results.md,CHATGPT_HANDOFF_MILESTONE_4ABC.md}`. Appended: `README.md`, `PROJECT_STATUS.md`, `RESEARCH_SUMMARY.md`. Braces list individual files. All changes are local on `filter-development`, with an empty index and pre-existing working-tree changes retained.

| New directory under results/shared_control | Figures | CSV source data |
|---|---|---|
| transmon/ | spectrum.png, six panels of energies, transition, errors, α and E_J/E_C | spectrum.csv for plotted points; calibration.csv and convergence.csv for checks |
| tracking/ | tracking.png, paired frequencies and signed/absolute errors; sensitivities.png, r, b, imbalance sweeps | paired_points.csv for every curve and slope; cases.csv for all interval summaries; refinement.csv for numerical stability |
| performance/ | response.png, actual and displaced probes plus Yan; tradeoff.png, all designs under additional uncertainty | tracking/paired_points.csv for individual operating points; tracking/cases.csv for tradeoff; performance/yan.csv for both passive predictions |

The complete first-person research summary is appended to [RESEARCH_SUMMARY.md](../RESEARCH_SUMMARY.md). The [review prompt](CHATGPT_HANDOFF_MILESTONE_4ABC.md) includes the attachment list and the questions to resolve before selecting a next milestone.
