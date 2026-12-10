# Milestone 4 implementation plan

This November 2026 plan predates implementation. Sections 4A–4C are complete. The later waveguide study addresses linear inductance and deterministic junction-energy offsets. [Implemented tracking results](milestone_4_tracking_results.md) · [Waveguide study](squid_terminated_cpw.md) · [Current research decision](../PROJECT_STATUS.md)

**Deliverable.** Determine which single-current designs can cover the entire qubit interval, pass the readout band and tolerate finite tracking error under specified imperfections. A useful outcome may be an infeasible region or a simpler conventional reference that performs better. All module names and outputs below are proposals.

**Inputs to keep explicit.** The fixed project requirements are qubit coverage 4.5–5.5 GHz and at least 0.90 incident power over 6.9–7.1 GHz for every included operating point. The nominal readout is 7 GHz. The existing ±10 MHz probe is a comparison stress test. Required qubit-side attenuation, acceptable current range, process tolerances and uncertainty distributions need design or experimental justification. Until supplied, publish performance curves and conditional bounds. The 20/30/40 dB examples represent transmitted fractions 0.01/0.001/0.0001. [Theory](shared_control_theory.md) · [Analytical design window](notch_design_analysis.md)

**Numerical acceptance.** Carry SI quantities internally and expose units in field names. Report convergence error on the *decision variable* (frequency error in Hz, power fraction or attenuation in dB). Refine until two independently obtained bounds or estimates agree well inside the smaller of the input precision, stated reporting precision and remaining margin to the decision boundary. Use an analytical bound when available. Otherwise label empirical refinement as such. A design whose uncertainty interval crosses a threshold remains unresolved. Floating-point residuals at ideal zeros carry no physical depth specification.

### 4A · Validate the tunable transmon

**Objective and inputs.** Predict $f_{01}, f_{12}$ and anharmonicity across a branch from total capacitance, junction energies or currents, asymmetry, offset charge and flux. Record measured, inferred and exploratory parameters separately. Proposed modules are `transmon/parameters.py` and `transmon/spectrum.py`.

**Method and independent tests.** Form the tridiagonal charge Hamiltonian derived in the theory document, diagonalize its three lowest levels and increase the charge cutoff. Independently solve the compact-phase equation with the offset-charge boundary twist. Test Hermiticity, the exactly diagonal $E_J=0$ spectrum including degeneracies, qubit level spacings under energy-unit rescaling, charge periodicity, integer-flux periodicity, evenness and the large-ratio expansion. Include asymmetric and near-half-flux cases and two offset charges. Refine the second discretization independently; a second diagonalizer on the same matrix only checks linear algebra.

**Output and acceptance.** Export levels, ratios $E_{\rm eff}/E_C$, $f_{01}$, anharmonicity, cutoff and phase-mesh discrepancies, with frequency/flux and approximation-error plots. Accept the numerical reference when the discrepancies are small enough to resolve the narrowest mismatch budget being assessed. Identify exactly where the large-ratio approximation exceeds that budget. Charge dispersion and screening can limit a real device even for a converged solver.

### 4B · Establish the single-current flux map

**Objective and inputs.** Proposed module `shared_control/flux_map.py`. Introduce one swept array of currents, two signed mutual inductances in H, two fixed offsets in Wb, and physical bounds on current. Assign uncertainties and provenance. Recover $u_j=(M_j I+\Phi_{j0})/\Phi_0$ and the resulting line $u_n=r_M u_q+c$.

**Method and independent tests.** With calibration data, infer the current period of each loop and jointly fit offsets on a chosen branch. A period alone gives only the magnitude of a mutual. Resolve orientation/branch degeneracies with calibration or publish the equivalent solutions. Test synthetic known periods, zero mutual, opposite orientation, translations of the current origin, unit conversion and invariance of the physical flux trajectory. Compare predicted paired fluxes against independent held-out sweep points if measured data exist.

**Output and acceptance.** Export current, both unwrapped fluxes, branch labels, operating limits and provenance. Plot both fluxes versus current and the trajectory in the two-flux plane. Accept the mapping module when one command determines both values at every point and the independent known-map cases close within numerical uncertainty. Label designs lacking calibration as hypothetical. Flux trapping or hysteresis would invalidate a single affine fit over affected sweeps.

### 4C · Resolve tracking and finite detuning

**Objective and inputs.** Proposed module `shared_control/tracking.py`. Combine 4A–B with a filter curve for fixed $I_{\Sigma,n},d_n,C_n$. Evaluate signed $\epsilon(I)=f_{01}(I)-f_n(I)$, slopes, curvature, attainable target frequencies and all connected current intervals that cover the candidate band.

**Method and independent tests.** Detect turning points before inverting a branch. Include interval endpoints, extrema where $\epsilon'=0$, and unreachable targets. Refine candidate extrema by bracketing and compare against an independently denser sweep. Test the harmonic same-shape identity, the quartic residual $b(G-1)$ after peak matching, the amplitude-only minimax result, and charge-eigenvalue slopes against finite differences. Include a case with matched frequency and slope but unequal curvature. Evaluate finite-mismatch power at the actual qubit frequency using the same bias that set the notch.

**Output and acceptance.** Export both frequencies, signed and absolute mismatch, derivative, current, readout minimum and finite-detuning attenuation. Plot overlaid curves and a signed residual with local allowed-error bands. Accept a tracking claim only for a connected usable branch with full qubit coverage, a resolved worst error and a declared attenuation or error budget. A best-fit RMS error can hide a failing endpoint. If allowable attenuation is unspecified, report the achievable envelope.

### 4D · Optimize realizable filter parameters

**Objective and inputs.** Proposed module `shared_control/notch_design.py`. Vary independent variables such as $C_n,I_{\Sigma,n},d_n,r_M,c$ within specified bounds. Use fixed qubit parameters from 4A for one design or explicitly compare different qubit designs. Start with the analytical capacitor window and the direct-shunt topology. Fit topology changes as separately labeled alternatives.

**Method and independent tests.** Optimize the worst finite-error attenuation subject to coverage, single-current tracking and minimum readout power. Use analytical readout endpoints and mismatch bounds to prune impossible cases, then a coarse parameter grid with bounded refinement around multiple candidates. Re-evaluate all finalists on independent frequency/current meshes and an independently wired LC network. Test the fixed-$LC$ bandwidth scaling, $C_{\max}=176.495696$ fF at a 5.5 GHz highest center, the 150 fF example, unreachable designs and any additional external-coupling model at its direct-connection limit.

**Output and acceptance.** Export Pareto curves and candidate tables containing independent parameters, derived $L_0$ and per-junction currents, coverage, maximum mismatch, worst rejection, minimum readout and the biases where these occur. Accept only candidates meeting the actual band-wide screen with verified extrema. Record near-boundary cases separately. The analytical optimum has zero readout margin. Fabrication range and critical current under readout excitation may exclude it.

### 4E · Quantify robustness and tolerances

**Objective and inputs.** Proposed module `shared_control/tolerances.py`. Perturb junction sums and differences, capacitances, losses, both mutuals and fixed offsets, current noise/drift, and any supported parasitics. Supply calibration or process intervals, correlations and whether a single static recalibration is allowed. Junction-area changes can affect both $I_c$ and $C_J$.

**Method and independent tests.** Use derivatives for small perturbations, exact reevaluation at documented corners, bounded worst-case search and sampling only under a justified distribution. Preserve the correlation from a shared current perturbation. Report sensitivity curves when bounds are unknown. Test the zero-perturbation limit, common-mode cancellation in an exactly matched harmonic case, differential offsets, sweet-spot second-order sensitivity, and series loss against the analytical center-depth floor. Compare sampled extrema with deterministic ones in low dimensions. Seed and record any sampling runs.

**Output and acceptance.** Export nominal and perturbed margins, worst cases, uncertainty definitions and, only when justified, yield estimates with sampling uncertainty. Plot failure regions versus mismatch, loss and component errors. Accept a robust pass only over the stated tolerance set, with numerical uncertainty smaller than the margin and a documented worst-case method. A sampled yield and a guaranteed worst-case pass are different claims. Real noise spectra and drive-dependent nonlinearities may require later characterization.

### 4F · Compare feasibility on common conditions

**Objective and inputs.** Proposed module `comparisons/shared_control_feasibility.py`. Compare fixed notch, basic bandpass, original independently tunable notch, redesigned independently tunable notch, redesigned one-current notch, and Yan's two representations. Include Xiao's linewidth results as a separate readout-environment reference. Use identical frequency bands, matched ports, allowed controls and declared tolerance cases for each comparable metric.

**Method and independent tests.** Hold each control fixed while sweeping its probe frequencies. Distinguish an independently retuned ideal upper bound from a one-current prediction. Check that added constraints cannot improve the best feasible objective over an otherwise identical freely retuned family. Reproduce the old baselines and analytical infeasible cases, audit missing metrics, and verify that reported worst operating points can be regenerated from exported physical inputs.

**Output and acceptance.** Publish a comparison table, worst-point spectra and a plot of rejection versus readout margin labeled by actuator count, coverage and tolerance assumptions. Report the conditional designs that pass, failure mechanisms, and what advantage, if any, survives against a passive broadband benchmark. If ambiguity in the engineering target or hardware calibration controls the ranking, state that dependency. Export a self-contained parameter manifest and exact reproduction commands with the results.

## Boundary with Milestone 5

Milestone 4 estimates tracking, bare-port attenuation and readout-band throughput. A lifetime prediction requires the qubit coupling, readout frequency and attachment point, mode and port losses, and the frequency-dependent environment seen at the qubit. Milestone 5 should compare that connected environment at equivalent readout conditions and separate intrinsic relaxation from Purcell loss. The present study ends at the plan.
