# Milestone 3B — Xiao model audit
Created November 11, 2026, before implementation code.

## Repository checkpoint

Repository: C:\Users\zamyi\PHYS-559 Final Research Project. Branch: filter-development. Staging is empty; README.md is modified relative to Git and the existing source/results are untracked. The verified baseline is 107 passed, 0 failed, 0 skipped. A baseline manifest records all 80 pre-existing files, including 50 result files. Earlier files and results will not be regenerated or changed; only README.md and RESEARCH_SUMMARY.md receive appended findings.

## Sources and version verification

1. Yong-Xi Xiao et al., *Flexible Readout and Unconditional Reset for Superconducting Multi-Qubit Processors with Tunable Purcell Filters*, [arXiv:2507.06988v2](https://arxiv.org/abs/2507.06988v2), July 17, 2025. [Full 27-page PDF including 19-page supplement](https://arxiv.org/pdf/2507.06988v2). References below marked S refer specifically to this accessible supplement.
2. Yong-Xi Xiao et al., *Flexible Readout and Unconditional Reset for Superconducting Multiqubit Processors with Tunable Purcell Filters*, **Physical Review Letters 136, 070601 (2026)**, published February 17, 2026, [DOI 10.1103/vwrv-x1kr](https://doi.org/10.1103/vwrv-x1kr). [Full published eight-page article hosted by the authors' institute](https://www.iop.cas.cn/xwzx/kydt/202603/P020260325313122680063.pdf), linked by the [institute announcement](https://www.iop.cas.cn/xwzx/kydt/202603/t20260325_8171748.html).

The full main paper was reviewed in both versions. The arXiv supplement supplies the necessary static equations; sections I–III were checked in detail, including visual inspection of Fig. S1, Eqs. S6/S8–S13, and Table S2. Sections IV–VI document controls, noise and readout assumptions; reset sections VII–VIII delimit the excluded nonlinear dynamics.

The final APS supplement is subscription-gated and was not retrieved. Its equivalence to the arXiv supplement is **unverified**. This does not remove access to the necessary primary-source supplement, which is included in arXiv v2. Implementation will cite that precise version rather than claim final-supplement verification.

Observed main-text differences:
- Published Fig. 1(c) labels normalized external flux; arXiv Fig. 1(c) labels Z amplitude.
- The published abstract explicitly qualifies 99.3% fidelity as combined with a multilevel readout protocol.
- ArXiv main p.4 states a 1 microsecond repeated-preparation interval; published p.070601-5 states 1 millisecond. This discrepancy is outside the static calculation and will not be resolved by invented reset parameters.
- The reported 6.02–7.06 GHz tuning span, 4.47 MHz filter anharmonicity, 150 MHz filter linewidth, and reset filter/readout frequencies agree in the main texts. The 1.4 MHz dispersive shift appears in both conclusions.
- Published data availability says the measurement data are available from the authors on reasonable request; numerical traces were not publicly supplied here. No figure digitization is planned.

## Verified topology

The filter is an open-ended half-wave coplanar-waveguide resonator interrupted **in series at its midpoint by an asymmetric two-junction SQUID**. Its two ends connect capacitively to the input/output transmission line. The SQUID contains two junctions in parallel within its loop; the effective SQUID element lies in the resonator's series current path. It is not a shunt series-LC notch.

Textual circuit description:

    input line -- Cin -- half resonator -- midpoint SQUID -- half resonator -- Cout -- output line
                                              |
                                  dedicated filter-flux Z control (magnetic)

    filter -- capacitive coupling -- readout resonator -- dispersive coupling -- qubit
    filter -- capacitive coupling -- tunable coupler -- coupled qubit(s)

The vertical control is magnetic coupling, not a galvanic shunt connection. Three readout resonators share a filter in the device (main Fig. 1 and Fig. 2(a)); nearby couplers provide a separate reset path. Junctions and qubits/couplers are on one flip-chip die, and filter bodies/readout wiring on the other. Dedicated qubit, coupler, and filter controls appear in supplement Fig. S3. Independent tunability is not evidence of one-line qubit/notch tracking.

## Source-verification table

| Quantity or feature | Published source | Value/equation | Units | Confidence | Implementation implications |
|---|---|---|---|---|---|
| Resonator and midpoint series SQUID | Main Fig. 1(a,b); S Fig. S1 | Open half-wave resonator interrupted at midpoint | topology | High | Use distributed boundary condition, not old notch law |
| Flux control | Main Fig. 1(c), S Eq. S9 | u = Phi/Phi0; Phi0=h/(2e) | dimensionless; Wb | High | Sweep normalized flux; no voltage calibration assumed |
| Bare line frequency | S section I, Table S2 | omega0=pi/(l sqrt(Lu Cu)); f0=9.3 GHz | rad/s; Hz | High | Derive total line inductance and length |
| Line constants | S Table S2 | Lu=464 nH and Cu=203 pF, called per-unit-length | table omits /length | Medium for physical length | Interpret as nH/m and pF/m; document this. Same length-unit choice cancels from Z0 and Lu*l |
| Line impedance | S section I | Zline=sqrt(Lu/Cu) | ohm | High, derived | Approximately 47.809 ohm, not silently reset to 50 |
| Midpoint impedance | S Eqs. S4–S5 | Zs=i omega Ls | ohm | High within linearization | Positive inductance at zero transport-current equilibrium |
| Exact isolated-mode boundary | S Eq. S6 | cot(pi r/2)=(pi/2)(Ls/(Lu*l))r; r=omega/omega0 | dimensionless | High | Solve fundamental root 0<r<=1 |
| Near-bare-frequency approximation | S Eqs. S7–S8 | f=f0/(1+Ls/(Lu*l)); requires (f0-f)/f0 much less than 1 | Hz | High formula; limited approximation | Export separately from S6; do not force agreement |
| Asymmetric SQUID inductance | S Eq. S9 | Ls=Phi0/[2pi sqrt((Ic1-Ic2)^2+4Ic1 Ic2 cos^2(pi u))] | H | High | Retain asymmetry; finite inductance at half flux |
| Junction critical currents | S Table S2 | Ic1=0.085 microA; Ic2=0.315 microA; sum=0.4 microA | A | High | Explicit SI constants; no fitted currents |
| End coupling capacitances | S Table S2 | Cin=15.7 fF; Cout=106.5 fF | F | High | Record architecture; not enough alone to assert calibrated two-port S |
| Measured filter span | Main Fig. 1(c); S Table S2 | 6.02–7.06 GHz | Hz | High reported endpoints | Reference bounds, not synthetic measured curve |
| Filter anharmonicity magnitude | Main Fig. 1(d); S Table S2 | alpha_f/(2pi)=4.47 MHz | Hz | High reported magnitude | Motivates low-drive boundary; no Kerr/reset simulation |
| Filter energy decay rate | Main reset discussion; S Table S2 | kappa_f/(2pi)=150 MHz | rad/s internally | High nominal | Fixed nominal rate; S section III says actual high-frequency rate can be smaller |
| Q6 readout frequency | S Table S1 | fr=6.45 GHz | Hz | High rounded | Paper-nominal single-readout case |
| Q6 dispersive splitting | S Table S1; main conclusion | 2chi/(2pi)=1.4 MHz | rad/s internally | High rounded | Mark linewidth target only; no qubit Hamiltonian |
| Readout/filter coupling | S section III, p.6 | g_rf/(2pi) approximately 20 MHz | rad/s internally | Medium, approximate | Hold nominally constant; sweep sensitivity |
| Effective linewidth | S Eq. S10 | kappa_eff=g^2 kappa_f/[Delta_fr^2+(kappa_f/2)^2] | rad/s | High within weak-coupling approximation | Compare with independently derived damped two-mode poles |
| Coupling from capacitances | S Eq. S11 | g=(Crf/2)sqrt(omega_r omega_f/(Cr Cf)) | rad/s | High formula; inputs missing | Generic helper only if all capacitances supplied; do not invent default Crf,Cr,Cf |
| Output linewidth design | S Eq. S12 | kappa_f=omega_f/Qf; Qf=Cf_out/(omega_f Z0 Cout^2) | rad/s | High formula; Cf_out missing | Record missing local equivalent capacitance; use reported kappa |
| Local equivalent capacitance | S Eq. S13 | Y11=i 2 C(omega-omega0) near resonance | S | High within modal expansion | Requires mode/coupling-point characterization absent here |
| Reported effective-linewidth span | S section III, p.6 | approximately 0.2–11.5 MHz (kappa_eff/2pi interpretation) | Hz | High reported, approximate | Compare endpoints/features, not point-by-point data |
| Idle/reset filter setting | Main reset discussion; S section V | ff approximately 7.0 GHz; readouts 6.4–6.6 GHz | Hz | High | Static idle-environment probe only |
| Readout operating criterion | Main Fig. 2(b); S section II | kappa_eff=2chi | rad/s | High | Solve two detuning branches when reachable |
| Coupler/filter link | Main Fig. 1; S section III | mutual capacitance 0.64–2.4 fF; gcf/(2pi) about 4–20 MHz | F; Hz | High reported range | Context only; coupler excluded from model |
| Experimental readout fidelity | Main Fig. 2(f); S Tables S3–S4 | 99.3% with 1077 ns multilevel readout | fraction; s | High reported | Not a static-model validation target |
| Experimental reset | Main Fig. 4 | 200 ns for states 1/2; 75 ns for state 1; <=1% inferred error | s; fraction | High reported | Not implemented or reproduced |

## Selected model and assumptions

Priority A only: static, small-signal response.

1. Implement S9, exact S6 fundamental root, and published S8 approximation. Treat the SQUID as a point inductance around a stable zero-transport-current equilibrium, negligible loop screening and junction capacitance. The asymmetric SQUID's equilibrium phase may be nonzero; the effective positive curvature is already represented by S9. No nonlinear drive, hysteresis, heating, or flux-noise dynamics.
2. Isolated-frequency equations neglect external capacitive loading, readout loading, and flip-chip discontinuities. Those omissions and approximate table values can prevent endpoint agreement; no refitting is authorized or needed.
3. Use S10 with reported g and kappa for a single Q6-like readout. Hold g and kappa constant explicitly as a local nominal approximation. Missing capacitance/mode data prevent deriving their complete flux dependence.
4. Add a clearly labeled **derived linear two-mode diagnostic**, not a claimed exact Hamiltonian transcription from Xiao: H/hbar=[[omega_r,g],[g,omega_f]] and K=diag(kappa_r,kappa_f), with kappa_r=0 as an explicit idealization. Open poles are eigenvalues of H/hbar-iK/2. The amplitude susceptibility is [K/2-i(omega I-H/hbar)]^-1. Pole energy linewidth is -2 Im(pole), distinct from S10's eliminated-environment rate.
5. A readout-like pole is identified by its readout participation. Near equal mixing no unique readout-like label should be asserted; retain both normal modes. Nominal g=20 MHz is below kappa_f/4=37.5 MHz, so the resonant nominal case has a distinct slow readout pole.
6. Susceptibility has units of seconds; squared magnitude has units s^2. It is not S21 or a transmitted-power fraction. No arbitrary port split, feedthrough, port phase, or calibrated scattering normalization will be invented.
7. Dynamic readout (B) and unconditional reset (C) remain out of scope. Static comparisons cannot reproduce fidelity, reset time, photon-noise dephasing, or T1.

## Verified versus assumed parameters

Verified nominal parameters: f0=9.3 GHz, Ic1/Ic2=0.085/0.315 microA, Cin/Cout=15.7/106.5 fF, reported range6.02–7.06 GHz, alpha_f/(2pi)=4.47 MHz, kappa_f/(2pi)=150 MHz, Q6 fr=6.45 GHz, splitting1.4 MHz, approximate g/(2pi)=20 MHz.

Interpretation/assumptions: Lu=464 nH/m and Cu=203 pF/m (missing denominator in table); no internal readout loss in the diagnostic; constant g and filter kappa; isolate one of three readouts; low-drive equilibrium; no loaded-device fit. The inferred physical length depends on the per-length convention, whereas Zline=sqrt(Lu/Cu) and Lline=Zline/(2 f0) do not depend on a shared choice of length unit.

Case B exploratory adaptation: change only the modeled readout frequency from6.45 to7.0 GHz, keeping the filter hardware and its reported tuning span. Keep g=20 MHz and kappa_f=150 MHz as explicitly assumed effective parameters that a redesigned readout coupling would need to realize. This is a static frequency-placement scenario, not a fabricated new device. The old90% two-port screen is not applicable to a linewidth or susceptibility; entries must be blank/inapplicable, never pass/fail based on kappa.

## Missing information

- Final published supplement could not be checked against arXiv.
- Raw measured frequency/linewidth/S21 data and calibration uncertainties.
- A voltage/current-to-flux calibration, line cross-couplings, and shared-control map.
- Full filter geometry, loading/parasitics, junction capacitances, loop inductance, loss, dispersion, and the mode-dependent equivalent capacitances at all coupling sites.
- Crf, Cr, Cf, Cf_out and calibrated g(Φ), kappa_f(Φ).
- Full parameters of all three simultaneous readout resonators.
- Intrinsic readout loss, bath occupation, drive calibration and nonlinear response required for readout dynamics.
- Connected multilevel qubit/coupler Hamiltonian and complete calibrated controls required for reset; deliberately not substituted with a static response.

## Reproducible observables and limits

Supported: conditional S6/S8 tuning curves; periodicity and flux sensitivity; S10 linewidth versus direct frequency detuning and derived flux; static two-mode frequencies, participation and decay rates; complex susceptibility; sensitivity to g and detuning; qualitative architecture/control comparison.

Not supported as reproductions: exact measured flux/S21 traces, calibrated forward power, readout fidelity, noise-induced dephasing data, connected-qubit T1, nonlinear bistability, time-dependent readout, unconditional reset, or common-control tracking.

Preliminary arithmetic exposes discrepancies to preserve: S6 with the table interpretation predicts about6.18245–7.12347 GHz, while S8 predicts5.97423–7.04495 GHz, versus reported6.02–7.06 GHz. The shift from bare9.3 GHz is25–35%, so S8's small-shift premise is not quantitatively strong; S6/S8 differ about1.1–3.5%, not25–35%. S10 predicts10.6667 MHz on resonance, while the derived two-mode slow pole predicts11.5571 MHz; the reported11.5 MHz is not an independent validation of that extension given rounded/approximate parameters. These will be checked by code and independent tests, not hidden by tolerance changes.

## Implementation checkpoint

The primary main paper and necessary arXiv supplement are accessible and verified sufficiently for the bounded static implementation above. This audit is created before any new physics implementation. Proceed with that scope, preserve prior outputs, and document final numerical results separately.

