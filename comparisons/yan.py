"""Yan et al. (arXiv:2306.06258v3), then a 7 GHz comparison with the LC filters.

The 90% two-port power screen alone can't predict readout fidelity or T1.
"""
from functools import partial

import matplotlib
import numpy as np
from scipy.optimize import brentq

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from filters.common import (
    CANDIDATE_BAND_HZ, MIN_READOUT_POWER, MISMATCH_HZ, READOUT_BAND_HZ, READOUT_HZ,
    evaluate_requirement,
)
from filters.lc import (
    flux_for_target, notch_frequency, series_edges, series_network,
    shunt_edges, shunt_network, squid_inductance, tunable_network,
)
from filters.reporting import magnitude_db, save_figure, write_csv
from filters.yan import (
    FilterDesign, adapted_design, build_network, electrical_lengths,
    paper_fourth_order, paper_sixth_order,
)
from .lc import target_sweep


HELD_FLUX = flux_for_target(4.75e9)
PROBES = np.array([4.5e9, 4.75e9, 5e9, 5.25e9, 5.5e9, 6.9e9, 7e9, 7.1e9])


def network_rows(freq_hz, scattering, label, **metadata):
    """Save complex coefficients as well as power."""
    freq_hz = np.asarray(freq_hz, dtype=float)
    scattering = np.asarray(scattering)
    if freq_hz.ndim != 1 or scattering.shape != (freq_hz.size, 2, 2):
        raise ValueError("Each exported frequency needs one complete 2-by-2 scattering matrix.")
    decibels = magnitude_db(scattering)
    rows = []
    for frequency, s, db in zip(freq_hz, scattering, decibels, strict=True):
        row = {"design": label, **metadata, "frequency_hz": frequency}
        for output in range(2):
            for input_ in range(2):
                name = f"s{output + 1}{input_ + 1}"
                value = s[output, input_]
                row.update({f"{name}_real": value.real, f"{name}_imag": value.imag,
                            f"{name}_db": float(db[output, input_])})
        transmitted = abs(s[1, 0]) ** 2
        reflected = abs(s[0, 0]) ** 2
        row.update(transmitted_power=transmitted, reflected_power=reflected,
                   power_balance_residual=transmitted + reflected - 1)
        rows.append(row)
    return rows


def plot_response(ax, freq_hz, scattering, label, reflection=False):
    coefficient = scattering[:, 0 if reflection else 1, 0]
    ax.plot(np.asarray(freq_hz) / 1e9, magnitude_db(coefficient), label=label)
    ax.set(xlabel="Frequency (GHz)", ylabel="Reflection |S11| (dB)" if reflection
           else "Transmission |S21| (dB)")


def plot_pair(axes, freq, scattering, label, floor):
    for ax, reflection in zip(axes, (False, True), strict=True):
        plot_response(ax, freq, scattering, label, reflection=reflection)
        ax.set(ylim=(floor, 3))
        ax.legend(fontsize=8)


def export_traces(path, freq_hz, traces):
    rows = (row for label, scattering, metadata in traces
            for row in network_rows(freq_hz, scattering, label, **metadata))
    write_csv(path, rows)


def metadata(design, scope="paper nominal coupled-mode"):
    return dict(scope=scope, order=design.order, center_hz=design.center_hz,
                nominal_bandwidth_hz=design.bandwidth_hz,
                nominal_insertion_loss_db=design.insertion_loss_db,
                z0_ohm=design.z0)


def design_metrics(design, label):
    """Measure the ripple from the rounded Table I coefficients."""
    frequencies = np.linspace(design.center_hz - design.bandwidth_hz,
                              design.center_hz + design.bandwidth_hz, 20001)
    s = design.scattering(frequencies)
    power = abs(s[:, 1, 0]) ** 2
    peak_index = int(np.argmax(power))
    low, high = design.half_power_edges()
    center = s[len(frequencies) // 2]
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


def reproduce_sixth_and_orders(paper):
    """Fig. 1(e) and the order sweep in Fig. S1."""
    freq = np.linspace(4e9, 8e9, 1601)
    spectra = {}
    for loss in (0, 20):
        for design in (FilterDesign(2, 6e9, 600e6, loss), FilterDesign(4, 6e9, 600e6, loss),
                       paper_sixth_order(loss)):
            spectra[design.order, loss] = design, design.scattering(freq)
    traces = []
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for loss in (0, 20):
        design, s = spectra[6, loss]
        label = f"N=6, {'symmetric' if loss == 0 else 'asymmetric'}, {loss} dB design"
        traces.append((label, s, metadata(design)))
        plot_response(ax, freq, s, label)
    ax.set(ylim=(-105, 3))
    ax.legend(fontsize=9)
    save_figure(fig, paper / "sixth_order_reproduction.png",
                "Paper reproduction: Fig. 1(e) parameters\nf0 = 6 GHz; nominal BW = 600 MHz; 50 ohm ports")
    export_traces(paper / "sixth_order_reproduction.csv", freq, traces)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    traces, metrics = [], []
    for ax, loss in zip(axes, (0, 20)):
        for order in (2, 4, 6):
            design, s = spectra[order, loss]
            label = f"N={order}, {loss} dB design"
            traces.append((label, s, metadata(design)))
            plot_response(ax, freq, s, label)
            metrics.append(design_metrics(design, label))
        ax.set(title="Symmetric ports" if loss == 0 else "Weak input / strong output",
               ylim=(-110, 3))
        ax.legend()
    save_figure(fig, paper / "filter_order.png",
                "Paper-based order study: supplemental Fig. S1 parameters\n"
                "f0 = 6 GHz; nominal BW = 600 MHz; 50 ohm ports")
    export_traces(paper / "filter_order.csv", freq, traces)
    write_csv(paper / "design_metrics.csv", metrics + [design_metrics(paper_fourth_order(), "Nominal fourth order")])
    coefficients = []
    selected_designs = [design for design, _ in spectra.values()] + [paper_fourth_order()]
    for design in selected_designs:
        rates = np.r_[design.kappa_input_rad_s, design.couplings_rad_s, design.kappa_output_rad_s]
        for pair, (product, rate) in enumerate(zip(design.products, rates)):
            coefficients.append(dict(**metadata(design), pair_index=pair,
                                     g_j_times_g_jplus1=product,
                                     rate_kind="external kappa" if pair in (0, design.order) else "interstage c",
                                     rate_rad_s=rate, rate_divided_by_2pi_hz=rate/(2*np.pi)))
    write_csv(paper / "design_coefficients.csv", coefficients)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    traces = []
    for loss in (0, 20):
        design, s = spectra[4, loss]
        label = f"{'Symmetric' if loss == 0 else 'Asymmetric'} ({loss} dB design)"
        traces.append((label, s, metadata(design)))
        plot_pair(axes, freq, s, label, -85)
    save_figure(fig, paper / "coupling_symmetry.png",
                "Paper-based coupling study: Table I and Eqs. (1)-(3)\n"
                "N = 4; f0 = 6 GHz; nominal BW = 600 MHz; no intrinsic loss")
    export_traces(paper / "coupling_symmetry.csv", freq, traces)


def reproduce_fourth(paper):
    """Compare modes and lines for the nominal Fig. 4 filter."""
    freq = np.linspace(4e9, 7.5e9, 1401)
    design = paper_fourth_order()
    cm, tl = design.scattering(freq), build_network(freq).s
    traces = [("Coupled-mode (nominal Fig. 4b dashed theory)", cm, metadata(design)),
              ("Ideal transmission lines (Fig. 4a; no readout resonators)", tl,
               metadata(design, "ideal transmission-line simulation"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for label, s, _ in traces:
        plot_pair(axes, freq, s, label.split(" (")[0], -80)
    save_figure(fig, paper / "fourth_order_nominal.png",
                "Paper nominal fourth-order design: simulations only\n"
                "N = 4; f0 = 5.7 GHz; design BW = 500 MHz; symmetric 50 ohm ports")
    export_traces(paper / "fourth_order_nominal.csv", freq, traces)

    # The line response is skewed. Bracket each crossing separately.
    def residual(f):
        return abs(build_network([f]).s[0, 1, 0]) ** 2 - 0.5
    low = brentq(residual, 5e9, 5.7e9, xtol=0.01)
    high = brentq(residual, 5.7e9, 6.5e9, xtol=0.01)
    write_csv(paper / "transmission_line_metrics.csv", [dict(
        center_hz=5.7e9, nominal_bandwidth_hz=500e6,
        center_s21_db=float(magnitude_db(build_network([5.7e9]).s[0, 1, 0])),
        absolute_half_power_low_hz=low, absolute_half_power_high_hz=high,
        measured_bandwidth_hz=high-low,
        max_unitarity_residual=float(np.max(abs(np.swapaxes(tl.conj(), 1, 2) @ tl-np.eye(2)))) )])


def stage_response(paper):
    """Bare-filter LDOS at each stage."""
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
    save_figure(fig, paper / "stage_ldos.png",
                "Bare-filter stage response: Eq. (5), Fig. 2 parameters\n"
                "N = 6; f0 = 6 GHz; BW = 600 MHz; explicit dimensionless normalization")
    write_csv(paper / "stage_ldos.csv", rows)


def simulate_adapted(adapted):
    """Use the 7 GHz design for the common readout band."""
    design = adapted_design()
    freq = np.linspace(3e9, 9e9, 3001)
    s = design.scattering(freq)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, reflection in zip(axes, (False, True)):
        plot_response(ax, freq, s, "Adapted N=4 symmetric", reflection=reflection)
        ax.axvspan(4.5, 5.5, alpha=0.10, color="tab:red", label="Candidate interval")
        ax.axvspan(6.9, 7.1, alpha=0.18, color="tab:green", label="Readout requirement band")
        ax.set(ylim=(-100, 3))
        ax.legend(fontsize=8)
    save_figure(fig, adapted / "transmission_reflection.png",
                "Adapted simulation: 7 GHz center, 600 MHz nominal BW\nN = 4; symmetric 0 dB design; 50 ohm ports")
    export_traces(adapted / "response.csv", freq,
                  [("Adapted N4", s, metadata(design, "adapted coupled-mode simulation"))])
    row = design_metrics(design, "Adapted N4 symmetric")
    row["scope"] = "adapted coupled-mode simulation"
    write_csv(adapted / "design_metrics.csv", [row])
    write_csv(adapted / "operating_points.csv", network_rows(
        PROBES, design.scattering(PROBES), "Adapted N4", **metadata(design, "adapted simulation")))
    evaluate = partial(build_network, center_hz=7e9, bandwidth_hz=600e6)
    traces = [("Adapted coupled-mode", s, metadata(design, "adapted coupled-mode")),
              ("Adapted ideal lines", evaluate(freq).s, metadata(design, "adapted ideal transmission lines"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for label, scattering, _ in traces:
        plot_pair(axes, freq, scattering, label, -100)
    save_figure(fig, adapted / "model_comparison.png",
                "Adapted simulation: coupled-mode versus distributed circuit\n"
                "N = 4; f0 = 7 GHz; BW = 600 MHz; symmetric 50 ohm ports")
    export_traces(adapted / "model_comparison.csv", freq, traces)
    write_csv(adapted / "transmission_line_metrics.csv", [evaluate_requirement(evaluate)])
    probes = np.array([4.5e9, 5e9, 5.5e9, 6.9e9, 7e9, 7.1e9])
    write_csv(adapted / "transmission_line_operating_points.csv",
              network_rows(probes, evaluate(probes).s, "Adapted ideal lines", **metadata(design, "adapted ideal lines")))


def distributed_model_checks(paper):
    """Compare harmonics and the narrowband limit."""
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
               ylim=(-100, 3), xlim=(0, 20))
        ax.legend(fontsize=9)
    save_figure(fig, paper / "transmission_line_harmonics.png",
                "Paper-based distributed check: supplemental Fig. S5 parameters\n"
                "N = 6; f0 = 6 GHz; BW = 600 MHz; 50 ohm lossless lines")
    export_traces(paper / "transmission_line_harmonics.csv", frequency, traces)

    for design in [paper_fourth_order(), paper_sixth_order(), paper_sixth_order(20), adapted_design()]:
        phi, theta = electrical_lengths(design.center_hz, design.bandwidth_hz,
                                        design.order, design.insertion_loss_db)
        for kind, angles in [("shorted shunt stub phi", phi), ("through resonator theta", theta)]:
            for index, angle in enumerate(angles, 1):
                lengths.append(dict(**metadata(design, "ideal line design"), section_kind=kind,
                                    section_index=index, electrical_length_rad_at_f0=angle,
                                    electrical_length_degrees_at_f0=np.degrees(angle)))
    write_csv(paper / "transmission_line_lengths.csv", lengths)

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
    write_csv(paper / "narrowband_convergence.csv", rows)


def designs():
    """Keep nominal widths separate from measured half-power widths."""
    items = []
    definitions = [
        ("Broadband N4 symmetric", adapted_design(), 7e9, 600e6, "pass", "symmetric", None),
        ("Simple series-LC bandpass", series_network, 7e9,
         np.diff(series_edges())[0], "pass", "symmetric", None),
        ("Fixed 5 GHz notch", shunt_network, 5e9,
         np.diff(shunt_edges())[0], "stop", "symmetric", None),
        ("SQUID held at zero flux", partial(tunable_network, u=0), 5e9,
         np.diff(shunt_edges())[0], "stop", "symmetric", 0.0),
        ("SQUID held at 4.75 GHz", partial(tunable_network, u=HELD_FLUX), 4.75e9,
         np.diff(shunt_edges(squid_inductance(HELD_FLUX)))[0], "stop", "symmetric", HELD_FLUX),
        ("SQUID held at cutoff u=0.45", partial(tunable_network, u=0.45), notch_frequency(0.45),
         np.diff(shunt_edges(squid_inductance(0.45)))[0], "stop", "symmetric", 0.45),
        ("Broadband N4 asymmetric", FilterDesign(4, 7e9, 600e6, 20),
         7e9, 600e6, "pass", "weak input / strong output", None),
    ]
    for label, model, center, bandwidth, kind, coupling, flux in definitions:
        is_coupled_mode = isinstance(model, FilterDesign)
        if is_coupled_mode:
            evaluate = model.build_network
            measured_width = np.diff(model.half_power_edges())[0]
        else:
            evaluate = model
            measured_width = bandwidth
        items.append((label, evaluate, dict(center_hz=center, bandwidth_hz=bandwidth,
                     bandwidth_kind=f"{kind}band", coupling=coupling, held_flux_phi0=flux,
                     bandwidth_definition=("nominal coupled-mode design bandwidth" if is_coupled_mode
                                           else "measured absolute half-power width"),
                     measured_half_power_bandwidth_hz=measured_width,
                     half_power_reference=("half of actual passband peak power" if is_coupled_mode
                                           else "absolute transmitted power = 0.5"),
                     complex_phase_convention=("paper exp(-i*omega*t), native stage reference planes"
                                               if is_coupled_mode else
                                               "scikit-rf circuit, native port reference planes"),
                     z0_ohm=50.0)))
    return items


def held_comparisons(out):
    """Sweep the probe frequency at fixed bias."""
    freq = np.unique(np.r_[np.linspace(3e9, 9e9, 3001), 4.75e9, 5e9, 7e9])
    items = designs()
    metrics, curves, operating = [], {}, []
    for label, evaluate, params in items:
        curves[label] = evaluate(freq).s
        operating.extend(network_rows(PROBES, evaluate(PROBES).s, label, **params))
        metrics.append(dict(design=label, **params, **evaluate_requirement(evaluate)))
    export_traces(out / "held_responses.csv", freq,
                  ((label, curves[label], params) for label, _, params in items))
    write_csv(out / "operating_points.csv", operating)
    write_csv(out / "readout_rejection_metrics.csv", metrics)

    for other, filename in [("Simple series-LC bandpass", "versus_simple_bandpass.png"),
                            ("Fixed 5 GHz notch", "versus_fixed_notch.png")]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
        for label in ("Broadband N4 symmetric", other):
            for ax, reflection in zip(axes[:2], (False, True)):
                plot_response(ax, freq, curves[label], label, reflection=reflection)
                ax.set(xlim=(3, 9), ylim=(-100, 3))
                ax.legend(fontsize=8)
            axes[2].plot(freq/1e9, abs(curves[label][:, 1, 0])**2, label=label)
        axes[2].axhline(MIN_READOUT_POWER, color="gray", ls="--", label="90% requirement")
        axes[2].axvspan(6.9, 7.1, color="tab:green", alpha=.1)
        axes[2].set(xlim=(6.5, 7.5), ylim=(0, 1.04), xlabel="Frequency (GHz)", ylabel="Transmitted power fraction")
        axes[2].legend(fontsize=8)
        baseline = next(row for row in metrics if row["design"] == other)
        save_figure(fig, out / filename,
                    f"Adapted N4: f0 = 7 GHz, BW = 0.6 GHz, symmetric; {other}\n"
                    f"Baseline f0 = {baseline['center_hz']/1e9:g} GHz, half-power {baseline['bandwidth_kind']} width = "
                    f"{baseline['bandwidth_hz']/1e9:.3f} GHz; ideal 50 ohm two-ports")
    return freq, curves, metrics


def retuned_data(targets):
    """Retune the SQUID at each target. Leave unreachable targets blank."""
    targets = np.atleast_1d(np.asarray(targets, dtype=float))
    rows = target_sweep(targets)
    broadband = adapted_design()
    broad_s = broadband.scattering(targets)
    offsets = np.column_stack((targets - MISMATCH_HZ, targets + MISMATCH_HZ))
    nearby_db = -magnitude_db(broadband.scattering(offsets.ravel())[:, 1, 0]).reshape(-1, 2)
    held_s = tunable_network(targets, HELD_FLUX).s
    retuned_complex = []
    for index, row in enumerate(rows):
        row.update(broadband_attenuation_db=float(-magnitude_db(broad_s[index, 1, 0])),
                   held_4p75ghz_attenuation_db=float(-magnitude_db(held_s[index, 1, 0])),
                   retuned_readout_7ghz_power=None, retuned_min_readout_band_power=None,
                   retuned_meets_readout_requirement=None,
                   broadband_minus_10mhz_attenuation_db=nearby_db[index, 0],
                   broadband_plus_10mhz_attenuation_db=nearby_db[index, 1])
        if row["reachable"]:
            u = row["required_flux_phi0"]
            # Readout power is lowest at the point closest to the notch.
            worst_readout = np.clip(row["retuned_notch_hz"], *READOUT_BAND_HZ)
            probes = np.array([offsets[index, 0], targets[index], offsets[index, 1], READOUT_HZ])
            grid, indices = np.unique(np.r_[probes, worst_readout], return_inverse=True)
            scattering = tunable_network(grid, u).s[indices]
            power = np.abs(scattering[:, 1, 0]) ** 2
            floor = power[-1]
            row["retuned_readout_7ghz_power"] = abs(scattering[3, 1, 0]) ** 2
            row["retuned_min_readout_band_power"] = floor
            row["retuned_meets_readout_requirement"] = bool(floor >= MIN_READOUT_POWER)
            retuned_complex.extend(network_rows(probes, scattering[:-1], "Independently retuned SQUID",
                                                target_hz=row["target_hz"], flux_phi0=u))
    return rows, retuned_complex


def retuned_comparison(out, freq, curves, broad_min):
    targets = np.linspace(*CANDIDATE_BAND_HZ, 101)
    rows, retuned_complex = retuned_data(targets)
    write_csv(out / "retuned_targets.csv", rows)
    write_csv(out / "retuned_complex.csv", retuned_complex)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for label in ("Broadband N4 symmetric", "Fixed 5 GHz notch", "SQUID held at 4.75 GHz"):
        plot_response(axes[0, 0], freq, curves[label], label)
        axes[0, 1].plot(freq/1e9, abs(curves[label][:, 1, 0])**2, label=label)
    axes[0, 0].set(xlim=(4.5, 5.5), ylim=(-100, 3))
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(xlim=(6.9, 7.1), ylim=(0, 1.03), xlabel="Frequency (GHz)", ylabel="Readout power, held bias")
    axes[0, 1].axhline(.9, ls="--", color="gray")
    axes[0, 1].legend(fontsize=8)
    for key, label in [("broadband_attenuation_db", "Broadband, fixed parameters"),
                       ("minus_10mhz_attenuation_db", "Retuned SQUID, target -10 MHz"),
                       ("plus_10mhz_attenuation_db", "Retuned SQUID, target +10 MHz")]:
        axes[1, 0].plot(targets/1e9, [np.nan if row[key] is None else row[key] for row in rows], label=label)
    axes[1, 0].axvspan(5, 5.5, alpha=.12, color="gray")
    axes[1, 0].text(5.04, 42, "Retuning unavailable\nabove 5 GHz", fontsize=8)
    axes[1, 0].set(xlabel="Candidate target (GHz)", ylabel="Attenuation (dB)", ylim=(35, 80))
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].set_title("Aligned ideal SQUID attenuation = infinity; offsets shown", fontsize=9)
    axes[1, 1].plot(targets/1e9, [row["retuned_min_readout_band_power"] for row in rows],
                    color="tab:green", label="Independently retuned SQUID")
    axes[1, 1].axhline(broad_min, color="tab:blue", label="Held broadband N4")
    axes[1, 1].axhline(MIN_READOUT_POWER, ls="--", color="gray", label="90% requirement")
    axes[1, 1].axvspan(5, 5.5, alpha=.12, color="gray")
    axes[1, 1].text(5.04, .55, "Retuning unavailable\nabove 5 GHz", fontsize=8)
    axes[1, 1].set(xlabel="Candidate target (GHz)", ylabel="Minimum power over 6.9–7.1 GHz",
                   xlim=(4.5, 5.5), ylim=(0, 1.04))
    axes[1, 1].legend(fontsize=8)
    save_figure(fig, out / "versus_squid.png",
                "Adapted simulations: broadband N4 (7 GHz / 600 MHz / symmetric) vs SQUID notch\n"
                "Held SQUID: 4.75 GHz, stop width 3.544 GHz; independent retuning limited to 4.5–5 GHz; 50 ohm")


def tradeoff(out, metrics):
    """Compare bandwidth and flux sweeps on the same readout band."""
    rows = []
    for order in (2, 4, 6):
        for bandwidth in np.linspace(180e6, 1800e6, 55):
            design = adapted_design(order, bandwidth)
            rows.append(dict(family=f"Broadband N{order}", parameter="bandwidth_hz", parameter_value=bandwidth,
                             **evaluate_requirement(design.build_network)))
    for u in np.linspace(0, .45, 91):
        rows.append(dict(family="Held SQUID flux sweep", parameter="flux_phi0", parameter_value=u,
                         **evaluate_requirement(partial(tunable_network, u=u))))
    write_csv(out / "tradeoff.csv", rows)
    fig, ax = plt.subplots(figsize=(12, 6))
    for family in dict.fromkeys(row["family"] for row in rows):
        selected = [row for row in rows if row["family"] == family]
        ax.plot([row["min_readout_band_power"] for row in selected],
                [row["worst_candidate_attenuation_db"] for row in selected], label=family)
    for row, marker in [(metrics[0], "*"), (metrics[1], "s"), (metrics[2], "D")]:
        ax.scatter(row["min_readout_band_power"], row["worst_candidate_attenuation_db"],
                   marker=marker, s=90, zorder=5, label=row["design"])
    ax.axvline(.9, ls="--", color="gray", label="Common 90% readout requirement")
    ax.axvspan(.9, 1.01, color="tab:green", alpha=.07)
    ax.set(xlabel="Minimum transmitted power across 6.9–7.1 GHz",
           ylabel="Worst attenuation across 4.5–5.5 GHz (dB)", xlim=(0, 1.03), ylim=(-3, 155))
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    save_figure(fig, out / "readout_rejection_tradeoff.png",
                "Adapted bare-two-port tradeoff: same readout and candidate intervals\n"
                "Symmetric broadband f0 = 7 GHz, BW = 0.18–1.8 GHz; held SQUID u = 0–0.45; 50 ohm")


def run(out):
    paper = out / "broadband_bandpass" / "paper_reproduction"
    adapted = out / "broadband_bandpass" / "adapted_design"
    comparison = out / "comparisons" / "broadband_vs_notch"
    reproduce_sixth_and_orders(paper)
    reproduce_fourth(paper)
    stage_response(paper)
    simulate_adapted(adapted)
    distributed_model_checks(paper)
    freq, curves, metrics = held_comparisons(comparison)
    broadband = next(row for row in metrics if row["design"] == "Broadband N4 symmetric")
    retuned_comparison(comparison, freq, curves, broadband["min_readout_band_power"])
    tradeoff(comparison, metrics)
