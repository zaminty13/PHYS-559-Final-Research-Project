I’m investigating whether one flux-control line can keep a transmon and a protective notch aligned across 4.5–5.5 GHz while transmitting at least 90% of incident readout power throughout 6.9–7.1 GHz. Please independently review Codex’s completed Milestones 4A–4C. I want to understand what the results establish and decide whether to authorize 4D. Challenge my hypothesis wherever the evidence warrants it.

### Research history and success criteria

My earlier milestones implemented five comparisons. A fixed 5 GHz shunt LC notch passes only 41.05% at the worst readout frequency. A 7 GHz through-path series-LC bandpass passes 99.996% but gives only 0.053 dB worst qubit-band rejection. An independently tunable symmetric SQUID notch with 1 pF reaches 1.978–5 GHz on its selected branch. Yan’s passive four-stage broadband filter is the strongest equivalent two-port benchmark. Xiao’s tunable midpoint-SQUID filter changes effective readout linewidth. At a 6.45 GHz readout and 7 GHz filter, Xiao’s weak-coupling equation gives 0.194726 MHz. The isolated-line calculation gives 6.182–7.123 GHz versus the reported 6.02–7.06 GHz. A calibrated port model would be needed to infer transmission from its susceptibility.

4A computes the transmon spectrum, 4B defines the shared actuator, and 4C pairs the two frequencies at each current. I assumed a ±10 MHz tracking allowance and tested ±1, 5, 20 and 50 MHz as well. A pass requires a continuous qubit tuning branch spanning the entire 1 GHz and compliance at every setting. The readout criterion is incident power. I have no experimentally established minimum rejection, uncertainty distribution, fidelity or lifetime requirement.

### Model and inputs

Energy divided by Planck’s constant h is in ordinary Hz. Φ₀=h/(2e) is the flux quantum in Wb, e is elementary charge, u=Φ/Φ₀, n is integer Cooper-pair number, n_g is offset charge in pairs, and φ is phase in radians. E_C=e²/(2CΣ), with CΣ the island capacitance. For two sinusoidal junctions with negligible loop screening, d=(I₁−I₂)/(I₁+I₂), D_d(u)=cos²(πu)+d²sin²(πu), EΣ=Φ₀(I₁+I₂)/(2π), and E_J=EΣ√D. The static phase shift can be absorbed into φ. H=4E_C(n̂−n_g)²−E_J cos φ̂. Its charge matrix in Hz has diagonal 4(E_C/h)(n−n_g)² and neighboring entries −E_J/(2h). Diagonalize the lowest three levels, take f₀₁=(E₁−E₀)/h, f₁₂=(E₂−E₁)/h and α=f₁₂−f₀₁. The eigenvector derivative is df₀₁/du=−(E_J/h)′(⟨cos φ⟩₁−⟨cos φ⟩₀). The large-E_J/E_C approximation is f₀₁≈√(8E_J E_C)/h−E_C/h. The implementation is in `models/transmon.py`. [Koch et al., cond-mat/0703002v2, Sec. II, Eqs. 2.1–2.2, 2.11, 2.15–2.18 and Appendix B](https://arxiv.org/pdf/cond-mat/0703002v2)

I adopted exploratory E_C/h=250 MHz and n_g=0. Solving the numerical zero-flux gap for 5.5 GHz gives EΣ/h=16.602180882 GHz. Inverting the approximation gives 16.531250 GHz and a numerical peak of 5.487647 GHz. At the numerical calibration, the approximate peak is 5.512323 GHz.

| Symmetric transmon | High endpoint | Low endpoint |
|---|---:|---:|
| u_q | 0 | 0.260279693 |
| (E₀,E₁,E₂)/h, GHz | (−13.784973, −8.284973, −3.065795) | (−9.035942, −4.535942, −0.325957) |
| f₀₁ / f₁₂, GHz | 5.500000 / 5.219179 | 4.500000 / 4.209985 |
| α, MHz | −280.821 | −290.015 |
| E_J/E_C | 66.409 | 45.417 |
| df₀₁/du_q, GHz | 0 | −8.015452 |
| Approximation minus numerical, MHz | +12.323 | +15.362 |

The absolute approximation error exceeds the tracking budget throughout the candidate interval. At u_q=0.499, E_J/E_C=0.209, the Hamiltonian gives 1.00113 GHz and the expansion gives 0.07298 GHz.

One current I in A gives Φ_j=M_j I+Φ_j0 in Wb for the qubit and filter; M_j is signed mutual inductance in H. Eliminating I gives u_f=r u_q+b with r=M_f/M_q and b=(Φ_f0−rΦ_q0)/Φ₀. I used Φ_q0=0 for the current coordinate. The unknown absolute mutual inductances preclude an ampere scale. Layout sets r, junction sums/imbalances and capacitor geometry determine the device curves, and a nonzero b requires a stable differential offset or calibrated trim. Only I varies during shared tracking. The ideal reference F adjusts filter flux separately. See `shared_control/actuator.py`.

The filter is a lossless series LC branch to ground on a matched 50 Ω through line. L=Φ₀/[2π(I₁+I₂)√D_f] in H, C in F, and f_n=1/(2π√LC)=f_peak D_f(u_f)^(1/4). The adopted filter branch is |u_f|≤0.45. For probe frequency f in Hz, X=2πfL−1/(2πfC) in Ω, S₂₁=2iX/(50 Ω+2iX), power T=|S₂₁|², and rejection A=−10log₁₀T. The half-power width W=50 Ω/(4πL)=π(50 Ω)Cf_n². Lowering C and raising L at fixed center narrows the notch, preserving more readout power and reducing rejection at finite error. These equations map to `shared_control/performance.py` and the existing notch models.

### What happened on the shared-current sweep

Δ=f_n−f₀₁. RMS is weighted uniformly in accessible qubit frequency. Coverage is the qubit-frequency length satisfying the budget divided by the required 1 GHz. All 22 trials reach every **qubit** setting. A–D use 1 pF, E/F use 150 fF. Peaks are 5.5 GHz except A (5), C-anchor5 (5.473666808) and both local5 cases (5.499635013). Default r=1, b=0, d_q=d_f=0. C-r and E-r specify r. D specifies b. E-offset uses b=0.0055. Both asymmetry trials use r=1.02 and d_q=0.15; d_f is zero for qAsym and 0.15 for bothAsym. F is outside the shared architecture. The table gives worst actual rejection at the numerically calculated qubit and minimum readout power over both bias and probe frequency.

| Trial | Max / RMS error (MHz) | Actual (dB) | Readout (%) |
|---|---:|---:|---:|
| A-original | 500.00 / 434.38 | 11.96 | 41.05 |
| B-equal | 48.42 / 27.86 | 30.47 | 21.90 |
| C-r0.98 | 87.63 / 50.24 | 25.44 | 21.90 |
| C-r1.015 | 18.40 / 10.75 | 38.79 | 21.90 |
| C-r1.02 | 8.27 / 4.98 | 45.70 | 21.90 |
| C-r1.025 | 1.92 / 0.85 | 58.36 | 21.90 |
| C-r1.04 | 32.85 / 18.43 | 33.60 | 21.90 |
| C-anchor5 | 26.65 / 15.29 | 35.60 | 22.80 |
| C-local5 | 0.541 / 0.204 | 69.37 | 21.91 |
| D, −0.004 | 78.63 / 48.51 | 26.35 | 21.90 |
| D, +0.002 | 33.11 / 17.57 | 33.73 | 21.90 |
| D, +0.004 | 17.65 / 8.04 | 39.14 | 21.90 |
| D, +0.0055 | 8.71 / 5.74 | 48.08 | 21.91 |
| D, +0.008 | 18.81 / 16.68 | 40.33 | 21.93 |
| E-equal | 48.42 / 27.86 | 14.16 | 92.57 |
| E-r1.02 | 8.27 / 4.98 | 29.23 | 92.57 |
| E-r1.025 | 1.92 / 0.85 | 41.88 | 92.57 |
| E-offset | 8.71 / 5.74 | 31.60 | 92.58 |
| E-local5 | 0.541 / 0.204 | 52.89 | 92.58 |
| E-qAsym | 23.16 / 11.72 | 20.23 | 92.57 |
| E-bothAsym | 8.68 / 5.14 | 28.81 | 92.57 |
| F-retuned | 0 / 0 | ideal null | 92.57 |

A’s paired center spans 4.13493–5.00000 GHz. The entire interval above 5 through 5.5 GHz is unreachable by that notch. B spans 4.54842–5.50000 GHz. Matching the sweet spot fixes its value where both slopes vanish. At the low end its notch/qubit slope ratio is 0.95087. The separately peak-calibrated quartic model predicts +43.48 MHz mismatch at its 4.5 GHz endpoint, versus +48.42 MHz numerically. B covers 2.09%, 10.44%, 20.85%, 41.61%, 100% for the five ascending budgets. E-r1.025 covers 73.30% at 1 MHz and all the band at 5 MHz.

At f₀₁=5 GHz and u_q=0.185804384, matching both value and derivative (−5.477589 GHz per unit u_q) gives r=1.024178613 and b=0. Remaining curvature leaves 0.541 MHz maximum error. E-local5’s paired center spans 4.499459–5.499635 GHz, so it qualifies within tolerance while missing exact 5.5 GHz by 0.365 MHz. E-r1.025 spans 4.498080–5.500000 GHz and reaches both exact center endpoints. The offset-only trial’s largest error is interior at 5.321166 GHz. Asymmetry in the qubit alone spoils the r=1.02 trial. Matching the assumed imbalances recovers both screens. The five shared passes are E-r1.02, E-r1.025, E-offset, E-local5 and E-bothAsym. All A–D fail readout. These are controlled trials without a global optimum claim.

### Rejection under error and the passive benchmark

Distinguish an exactly aligned lossless zero, the actual pair, an imposed ±10 MHz around the **notch** alone, and an additional ±10 MHz around the **calculated qubit** with bias held fixed. The last two use the worse endpoint. For the five shared passes above, the respective imposed/additional floors in dB are 27.58/22.36, 27.54/26.04, 27.57/23.51, 27.55/27.11 and 27.58/22.17. F gives 27.5501 dB for both finite-error tests. E-local5’s 52.89 dB actual floor and 27.11 dB additional-error floor occur at the 4.5 GHz qubit. Its minimum readout occurs at the high qubit endpoint and 6.9 GHz probe, with 92.576% transmitted; the 7 GHz probe gives 93.392% there.

For the symmetric 150 fF, 5.5 GHz design, L₀=5.58243 nH and total critical current is 58.954 nA (29.477 per junction). At an exact 4.5 GHz center L=8.33919 nH. Width spans 477.13–712.75 MHz. A wired-network calculation at 41 centers verified the earlier 92.5707% and 27.5501 dB independent-reference predictions. Requiring exact centers across 4.5–5.5 GHz and 90% readout limits C to 176.496 fF, giving at most 28.961 dB uniform rejection under an imposed two-sided 10 MHz error for this topology.

For equivalent two-port metrics, the adapted 7 GHz, 600 MHz, four-stage Yan model gives 55.912 dB worst rejection and 99.9853% minimum readout in coupled modes, or 62.509 dB and 99.9139% using ideal lines. These are project simulations of an adapted design. The passive filter requires zero dynamic filter lines. Shared tracking could be relevant if selective rejection, footprint or system loading has independent value. I have no evidence of such an advantage yet. Loss, SQUID screening, junction capacitance, parasitic resonances, microwave current limits, actual mutuals, differential flux drift and fabrication spread remain unmeasured. A connected qubit–readout–filter environment is needed for lifetime. [Yan et al., 2306.06258v3, Table I, Figs. 1 and 4, Eqs. 1–5 and 7–10](https://arxiv.org/pdf/2306.06258v3) · [Xiao et al., 2507.06988v2, supplement I–III, Tables S1–S2 and Eqs. S6, S8–S10](https://arxiv.org/pdf/2507.06988v2)

### Verification, files and attachments

Codex reports 143 baseline and 165 final tests passed, with zero failed or skipped in either run. Phase-basis Mathieu eigenvalues check the charge spectrum at four biases. Finite differences check flux slopes. For 101 candidate biases, N=4, 6, 8, 10 and 16 charge cutoffs differ from N=32 in f₀₁ by at most 39.27 MHz, 63.20 kHz, 12.16 Hz, 0.00053 Hz and 0.00012 Hz respectively. Frequency inversion checks coverage independently. Grid searches include endpoints, refine interior extrema and solve tolerance crossings. Refining 257 to 1,025 flux points changes maximum error by <0.000017 Hz and RMS by <462 Hz. Wired circuits check actual and displaced probe powers. All 12 new outputs reproduced byte-for-byte, all five figures were inspected, and all 68 earlier output hashes matched. These checks establish implementation consistency and numerical precision. Prior audit caveats include an undefined zero-coupling relative linewidth and loose GHz test tolerances in Xiao; its publisher-supplement equivalence was unverified.

The files below are local. Ask for missing evidence and identify which checks you can reproduce from the prompt alone. In this list, `R/` means `results/shared_control/`, and braces list individual filenames within one directory.

- **Essential.** `docs/milestone_4_tracking_results.md` contains the derivation, complete table and tolerance coverage. `R/tracking/cases.csv` contains the exact trial rows, `peak_hz`, paired center limits, `max_abs_error_hz`, `rms_error_hz`, five coverage fractions, `actual_db`, `imposed_db`, `additional_db` and `readout_min`. `R/performance/{response.png,tradeoff.png,yan.csv}` show the frequency dependence, all-trial tradeoff and the two passive curves (`model,fq_hz,actual_db,readout_min`).
- **Deeper verification.** `R/transmon/{spectrum.csv,calibration.csv,convergence.csv,spectrum.png}` contain eigenenergies, slopes, the two peak calibrations, cutoff residuals and the six-panel overview. `R/tracking/{paired_points.csv,refinement.csv,tracking.png,sensitivities.png}` give each paired flux, signed error, slope, `readout7_power` and finite-error powers, plus grid differences and plots. New source is `models/{__init__,transmon}.py` and `shared_control/{__init__,actuator,tracking,performance,simulate,plotting}.py`. The initializer files mark packages. The other modules supply the spectrum, map, trial definitions/search, two-port response, export and plots. `tests/{test_transmon,test_shared_tracking}.py` contain independent checks. Reused physics is in `filters/tunable_notch/squid.py`, `filters/fixed_notch/model.py` and `filters/broadband_bandpass/{coupled_mode,transmission_line}.py`.
- **Optional context.** `docs/{scientific_review,shared_control_theory,notch_design_analysis,milestone_4_plan,xiao_model_audit}.md` give the audit, control derivation, rejection bound, original plan and Xiao source limitations. The new `docs/milestone_4abc_baseline.json` records earlier file sizes and hashes. This prompt is `docs/CHATGPT_HANDOFF_MILESTONE_4ABC.md`. The appended `README.md`, `RESEARCH_SUMMARY.md` and `PROJECT_STATUS.md` give reproduction instructions, my first-person summary and project status. All work is local on `filter-development` with an empty staging area.

### What I need from your review

1. Independently check the physics and mathematics, including the equal-flux discrepancy, the two-sided finite-error limit and at least one candidate’s reported performance. Show your arithmetic where feasible.
2. Summarize the findings in clear, technically accurate language.
3. Explain the physical meaning of the most consequential numbers.
4. Identify unsupported conclusions and assumptions that could reverse the result.
5. Assess whether the shared-control hypothesis remains theoretically promising.
6. Evaluate what meaningful advantage over passive Yan, if any, has evidence.
7. Identify the most important remaining scientific uncertainty.
8. Judge whether 4A–4C are sufficiently complete and identify any material missing checks.
9. Recommend proceeding to 4D or revisiting a specific modeling assumption first.
10. Rank the next tasks by scientific value, computational effort and relevance to my question.
11. Identify the additional documents, data or code you need for a reliable conclusion.
12. Give me a concise first-person explanation I can present to Professor Levenson-Falk.
13. Recommend the scope of my next Codex task. Generate a detailed implementation prompt only if I request one.

Throughout, distinguish established principles, published measurements, Codex-reported results, calculations you independently verify, ideal predictions, exploratory parameters, proposed hardware and open questions. Passing software tests cannot establish fabrication feasibility. Leave the next implementation decision to me.
