"""Reproduce published ideal designs and save the separate 7 GHz adaptation.

Run with ``python -m filters.broadband_bandpass.simulate``. These results are
simulations based on Yan et al., arXiv:2306.06258v3, never measured device data.
"""

import json
import numpy as np
from scipy.optimize import brentq

from filters.reporting import RESULTS, magnitude_db, write_csv
from .coupled_mode import FilterDesign, paper_fourth_order, paper_sixth_order, adapted_design
from .plotting import plt, save_figure, plot_response, export_traces, network_rows


PAPER = RESULTS / "broadband_bandpass" / "paper_reproduction"
ADAPTED = RESULTS / "broadband_bandpass" / "adapted_design"


def metadata(design, scope="paper nominal coupled-mode"):
    """Attach the parameters needed to identify a curve without its filename."""
    return dict(scope=scope, order=design.order, center_hz=design.center_hz,
                nominal_bandwidth_hz=design.bandwidth_hz,
                nominal_insertion_loss_db=design.insertion_loss_db,
                z0_ohm=design.z0)


def design_metrics(design, label):
    """Measure the printed-coefficient response, including its small rounding ripple."""
    frequencies = np.linspace(design.center_hz - design.bandwidth_hz,
                              design.center_hz + design.bandwidth_hz, 20001)
    s = design.scattering(frequencies)
    power = abs(s[:, 1, 0]) ** 2
    peak_index = int(np.argmax(power))
    low, high = design.half_power_edges()
    center = design.scattering([design.center_hz])[0]
    unitary = np.swapaxes(s.conj(), 1, 2) @ s - np.eye(2)
    return dict(design=label, **metadata(design), center_s21_db=float(magnitude_db(center[1, 0])),
                center_transmitted_power=abs(center[1, 0]) ** 2,
                center_reflected_power=abs(center[0, 0]) ** 2,
                sampled_peak_hz=frequencies[peak_index], sampled_peak_power=power[peak_index],
                peak_relative_half_power_low_hz=low, peak_relative_half_power_high_hz=high,
                measured_bandwidth_hz=high-low,
                absolute_half_power_exists=bool(power[peak_index] >= 0.5),
                kappa_input_rad_s=design.kappa_input_rad_s,
                kappa_output_rad_s=design.kappa_output_rad_s,
                max_unitarity_residual=float(np.max(abs(unitary))))


def reproduce_sixth_and_orders():
    """Recreate Fig. 1(e) and the controlled order study in supplemental Fig. S1."""
    freq = np.linspace(4e9, 8e9, 1601)
    traces = []
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for loss in (0, 20):
        design = paper_sixth_order(loss)
        label = f"N=6, {'symmetric' if loss == 0 else 'asymmetric'}, {loss} dB design"
        s = design.scattering(freq)
        traces.append((label, s, metadata(design)))
        plot_response(ax, freq, s, label)
    ax.set(ylim=(-105, 3)); ax.legend(fontsize=9)
    save_figure(fig, PAPER / "sixth_order_reproduction.png",
                "Paper reproduction: Fig. 1(e) parameters\nf0 = 6 GHz; nominal BW = 600 MHz; 50 ohm ports")
    export_traces(PAPER / "sixth_order_reproduction.csv", freq, traces)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    traces, metrics = [], []
    for ax, loss in zip(axes, (0, 20)):
        for order in (2, 4, 6):
            design = FilterDesign(order, 6e9, 600e6, loss)
            label = f"N={order}, {loss} dB design"
            s = design.scattering(freq)
            traces.append((label, s, metadata(design)))
            plot_response(ax, freq, s, label)
            metrics.append(design_metrics(design, label))
        ax.set(title="Symmetric ports" if loss == 0 else "Weak input / strong output",
               ylim=(-110, 3)); ax.legend()
    save_figure(fig, PAPER / "filter_order.png",
                "Paper-based order study: supplemental Fig. S1 parameters\nf0 = 6 GHz; nominal BW = 600 MHz; 50 ohm ports")
    export_traces(PAPER / "filter_order.csv", freq, traces)
    write_csv(PAPER / "design_metrics.csv", metrics + [design_metrics(paper_fourth_order(), "Nominal fourth order")])
    coefficients = []
    selected_designs = [FilterDesign(order, 6e9, 600e6, loss)
                        for loss in (0, 20) for order in (2, 4, 6)] + [paper_fourth_order()]
    for design in selected_designs:
        rates = np.r_[design.kappa_input_rad_s, design.couplings_rad_s, design.kappa_output_rad_s]
        for pair, (product, rate) in enumerate(zip(design.products, rates)):
            coefficients.append(dict(**metadata(design), pair_index=pair,
                                     g_j_times_g_jplus1=product,
                                     rate_kind="external kappa" if pair in (0, design.order) else "interstage c",
                                     rate_rad_s=rate, rate_divided_by_2pi_hz=rate/(2*np.pi)))
    write_csv(PAPER / "design_coefficients.csv", coefficients)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    traces = []
    for loss in (0, 20):
        design = FilterDesign(4, 6e9, 600e6, loss)
        label = f"{'Symmetric' if loss == 0 else 'Asymmetric'} ({loss} dB design)"
        s = design.scattering(freq)
        traces.append((label, s, metadata(design)))
        for ax, reflection in zip(axes, (False, True)):
            plot_response(ax, freq, s, label, reflection=reflection)
            ax.set(ylim=(-85, 3)); ax.legend(fontsize=8)
    save_figure(fig, PAPER / "coupling_symmetry.png",
                "Paper-based coupling study: Table I and Eqs. (1)-(3)\nN = 4; f0 = 6 GHz; nominal BW = 600 MHz; no intrinsic loss")
    export_traces(PAPER / "coupling_symmetry.csv", freq, traces)


def reproduce_fourth():
    """Compare the nominal Fig. 4 coupled-mode design with its ideal line circuit."""
    from .transmission_line import build_network
    freq = np.linspace(4e9, 7.5e9, 1401)
    design = paper_fourth_order()
    cm, tl = design.scattering(freq), build_network(freq).s
    traces = [("Coupled-mode (nominal Fig. 4b dashed theory)", cm, metadata(design)),
              ("Ideal transmission lines (Fig. 4a; no readout resonators)", tl,
               metadata(design, "ideal transmission-line simulation"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for label, s, _ in traces:
        for ax, reflection in zip(axes, (False, True)):
            plot_response(ax, freq, s, label.split(" (")[0], reflection=reflection)
            ax.set(ylim=(-80, 3)); ax.legend(fontsize=8)
    save_figure(fig, PAPER / "fourth_order_nominal.png",
                "Paper nominal fourth-order design: simulations only\nN = 4; f0 = 5.7 GHz; design BW = 500 MHz; symmetric 50 ohm ports")
    export_traces(PAPER / "fourth_order_nominal.csv", freq, traces)
    # The line response is slightly skewed. Bracket each crossing separately.
    def residual(f):
        """Find the absolute half-power points of the ideal line circuit."""
        return abs(build_network([f]).s[0, 1, 0]) ** 2 - 0.5
    low = brentq(residual, 5e9, 5.7e9, xtol=0.01)
    high = brentq(residual, 5.7e9, 6.5e9, xtol=0.01)
    write_csv(PAPER / "transmission_line_metrics.csv", [dict(
        center_hz=5.7e9, nominal_bandwidth_hz=500e6,
        center_s21_db=float(magnitude_db(build_network([5.7e9]).s[0, 1, 0])),
        absolute_half_power_low_hz=low, absolute_half_power_high_hz=high,
        measured_bandwidth_hz=high-low,
        max_unitarity_residual=float(np.max(abs(np.swapaxes(tl.conj(), 1, 2) @ tl-np.eye(2)))) )])


def stage_response():
    """Show bare-filter LDOS at every stage without adding a qubit or readout mode."""
    freq = np.linspace(4e9, 8e9, 1601)
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True, sharey=True)
    rows = []
    for loss in (0, 20):
        design = paper_sixth_order(loss)
        rho = design.ldos(freq)
        for stage, ax in enumerate(axes.flat):
            ax.semilogy(freq / 1e9, rho[:, stage] * (2*np.pi*design.bandwidth_hz),
                        label=f"{loss} dB design")
            ax.set(title=f"Stage {stage + 1}", xlabel="Frequency (GHz)",
                   ylabel="LDOS × angular bandwidth", ylim=(1e-6, 10))
            ax.legend(fontsize=8)
            for f, value in zip(freq, rho[:, stage]):
                rows.append(dict(nominal_insertion_loss_db=loss, stage=stage+1, frequency_hz=f,
                                 ldos_per_rad_s=value, ldos_per_hz=2*np.pi*value,
                                 ldos_times_angular_bandwidth=value*2*np.pi*design.bandwidth_hz))
    save_figure(fig, PAPER / "stage_ldos.png",
                "Bare-filter stage response: Eq. (5), Fig. 2 parameters\nN = 6; f0 = 6 GHz; BW = 600 MHz; explicit dimensionless normalization")
    write_csv(PAPER / "stage_ldos.csv", rows)


def simulate_adapted():
    """Save the distinct 7 GHz design used as the conventional-filter reference."""
    design = adapted_design()
    freq = np.linspace(3e9, 9e9, 3001)
    s = design.scattering(freq)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, reflection in zip(axes, (False, True)):
        plot_response(ax, freq, s, "Adapted N=4 symmetric", reflection=reflection)
        ax.axvspan(4.5, 5.5, alpha=0.10, color="tab:red", label="Candidate interval")
        ax.axvspan(6.9, 7.1, alpha=0.18, color="tab:green", label="Readout requirement band")
        ax.set(ylim=(-100, 3)); ax.legend(fontsize=8)
    save_figure(fig, ADAPTED / "transmission_reflection.png",
                "Adapted simulation: 7 GHz center, 600 MHz nominal BW\nN = 4; symmetric 0 dB design; 50 ohm ports")
    export_traces(ADAPTED / "response.csv", freq,
                  [("Adapted N4", s, metadata(design, "adapted coupled-mode simulation"))])
    row = design_metrics(design, "Adapted N4 symmetric")
    row["scope"] = "adapted coupled-mode simulation"
    write_csv(ADAPTED / "design_metrics.csv", [row])
    probes = np.array([4.5e9, 4.75e9, 5e9, 5.25e9, 5.5e9, 6.9e9, 7e9, 7.1e9])
    write_csv(ADAPTED / "operating_points.csv", network_rows(
        probes, design.scattering(probes), "Adapted N4", **metadata(design, "adapted simulation")))
    return row


def distributed_model_checks():
    """Expose line harmonics and quantify the limits of the coupled-mode adaptation."""
    from .transmission_line import build_network, electrical_lengths
    from filters.benchmarks import evaluate_requirement
    from functools import partial

    frequency = np.linspace(.2e9, 20e9, 3961)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    traces, lengths = [], []
    for loss, ax in zip((0, 20), axes):
        design = paper_sixth_order(loss)
        tl = build_network(frequency, center_hz=6e9, bandwidth_hz=600e6,
                           order=6, insertion_loss_db=loss).s
        for label, s, scope in [("Coupled-mode", design.scattering(frequency), "paper nominal coupled-mode"),
                                ("Ideal transmission lines", tl, "ideal distributed simulation")]:
            plot_response(ax, frequency, s, label)
            traces.append((f"N6 {loss} dB {label}", s, metadata(design, scope)))
        ax.set(title=f"{loss} dB design: {'symmetric' if loss == 0 else 'weak input / strong output'}",
               ylim=(-100, 3), xlim=(0, 20)); ax.legend(fontsize=9)
    save_figure(fig, PAPER / "transmission_line_harmonics.png",
                "Paper-based distributed check: supplemental Fig. S5 parameters\n"
                "N = 6; f0 = 6 GHz; BW = 600 MHz; 50 ohm lossless lines")
    export_traces(PAPER / "transmission_line_harmonics.csv", frequency, traces)

    for design in [paper_fourth_order(), paper_sixth_order(), paper_sixth_order(20), adapted_design()]:
        phi, theta = electrical_lengths(design.center_hz, design.bandwidth_hz,
                                        design.order, design.insertion_loss_db)
        for kind, angles in [("shorted shunt stub phi", phi), ("through resonator theta", theta)]:
            for index, angle in enumerate(angles, 1):
                lengths.append(dict(**metadata(design, "ideal line design"), section_kind=kind,
                                    section_index=index, electrical_length_rad_at_f0=angle,
                                    electrical_length_degrees_at_f0=np.degrees(angle)))
    write_csv(PAPER / "transmission_line_lengths.csv", lengths)

    frequency = np.linspace(3e9, 9e9, 3001)
    design = adapted_design()
    evaluate = partial(build_network, center_hz=7e9, bandwidth_hz=600e6)
    traces = [("Adapted coupled-mode", design.scattering(frequency), metadata(design, "adapted coupled-mode")),
              ("Adapted ideal lines", evaluate(frequency).s, metadata(design, "adapted ideal transmission lines"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for label, s, _ in traces:
        for ax, reflection in zip(axes, (False, True)):
            plot_response(ax, frequency, s, label, reflection=reflection)
            ax.set(ylim=(-100, 3)); ax.legend(fontsize=8)
    save_figure(fig, ADAPTED / "model_comparison.png",
                "Adapted simulation: coupled-mode versus distributed circuit\n"
                "N = 4; f0 = 7 GHz; BW = 600 MHz; symmetric 50 ohm ports")
    export_traces(ADAPTED / "model_comparison.csv", frequency, traces)
    write_csv(ADAPTED / "transmission_line_metrics.csv", [evaluate_requirement(evaluate)])
    probes = np.array([4.5e9, 5e9, 5.5e9, 6.9e9, 7e9, 7.1e9])
    write_csv(ADAPTED / "transmission_line_operating_points.csv",
              network_rows(probes, evaluate(probes).s, "Adapted ideal lines", **metadata(design, "adapted ideal lines")))

    rows = []
    for bandwidth in (500e6, 50e6, 5e6, .5e6):
        frequency = 5.7e9 + np.linspace(-1, 1, 401)*bandwidth
        cm = FilterDesign(4, 5.7e9, bandwidth).scattering(frequency)
        tl = build_network(frequency, bandwidth_hz=bandwidth).s
        alpha = np.arctan(np.sqrt(np.pi*bandwidth/(2*5.7e9*.765)))
        phases = np.diag([1j*np.exp(-1j*alpha), -1j*np.exp(-1j*alpha)])
        rows.append(dict(bandwidth_hz=bandwidth, fractional_bandwidth=bandwidth/5.7e9,
                         max_aligned_complex_s_error=float(np.max(abs(tl-phases@cm.conj()@phases))),
                         max_transmission_power_error=float(np.max(abs(abs(tl[:,1,0])**2-abs(cm[:,1,0])**2)))))
    write_csv(PAPER / "narrowband_convergence.csv", rows)


def main():
    """Generate only the new broadband outputs, preserving the previous milestones."""
    reproduce_sixth_and_orders()
    reproduce_fourth()
    stage_response()
    metrics = simulate_adapted()
    distributed_model_checks()
    print(json.dumps(metrics, indent=2))
    print(f"Wrote paper simulations to {PAPER} and the adaptation to {ADAPTED}")


if __name__ == "__main__":
    main()
