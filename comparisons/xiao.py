"""Xiao et al. (arXiv:2507.06988v2). Keep static linewidth separate from S21."""
from dataclasses import replace

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from filters.common import evaluate_requirement
from filters.lc import notch_frequency
from filters.reporting import column_rows, save_figure, write_csv
from filters.xiao import (
    DISPERSIVE_SPLITTING_RAD_S, REPORTED_FILTER_RANGE_HZ, ReadoutParameters,
    closed_matrix, effective_linewidth, filter_frequency, flux_for_frequency,
    linewidth_from_poles, linewidth_target_frequencies, normal_modes,
    susceptibility, tuning_curve,
)
from .yan import designs


FILTER_GRID_HZ = np.linspace(*REPORTED_FILTER_RANGE_HZ, 1041)


def tuning_rows(flux):
    curve = tuning_curve(flux)
    exact = curve["exact_s6_frequency_hz"]
    curve["induced_linewidth_s10_hz"] = effective_linewidth(exact) / (2 * np.pi)
    return list(column_rows(dict(flux_phi0=flux, **curve)))


def linewidth_rows(frequencies, parameters=ReadoutParameters()):
    """Keep the induced S10 rate and both total pole linewidths."""
    poles, weights = normal_modes(frequencies, parameters)
    closed = np.linalg.eigvalsh(closed_matrix(frequencies, parameters))/(2*np.pi)+parameters.readout_hz
    approximate = effective_linewidth(frequencies, parameters)/(2*np.pi)
    exact = linewidth_from_poles(frequencies, parameters, poles, weights) / (2 * np.pi)
    rows = []
    for index, f in enumerate(frequencies):
        linewidth = exact[index]
        # S10 and the total rate are comparable only at zero intrinsic loss.
        comparable = np.isfinite(linewidth) and linewidth > 0 and parameters.readout_decay_rad_s == 0
        row = dict(filter_hz=f, readout_hz=parameters.readout_hz,
                 detuning_hz=f-parameters.readout_hz, coupling_rad_s=parameters.coupling_rad_s,
                 filter_decay_rad_s=parameters.filter_decay_rad_s,
                 intrinsic_readout_decay_rad_s=parameters.readout_decay_rad_s,
                 s10_induced_linewidth_hz=approximate[index],
                 readout_like_pole_linewidth_hz=linewidth if np.isfinite(linewidth) else None,
                 relative_s10_minus_pole=(approximate[index]-linewidth)/linewidth if comparable else None)
        for mode in range(2):
            row.update({f"mode_{mode}_frequency_hz":poles[index, mode].real/(2*np.pi)+parameters.readout_hz,
                        f"mode_{mode}_linewidth_hz":-2*poles[index, mode].imag/(2*np.pi),
                        f"mode_{mode}_readout_participation":weights[index, mode],
                        f"closed_mode_{mode}_frequency_hz":closed[index, mode]})
        rows.append(row)
    return rows


def make_tuning_figures(paper, sweeps):
    """Show the difference between S6 and the reported tuning range."""
    u = np.linspace(0, 1, 1001)
    rows = tuning_rows(u)
    write_csv(paper / "flux_tuning.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].plot(u, [r["exact_s6_frequency_hz"]/1e9 for r in rows], label="Exact isolated boundary S6")
    axes[0].plot(u, [r["approximate_s8_frequency_hz"]/1e9 for r in rows], ls="--", label="Published approximation S8")
    for index, endpoint in enumerate(REPORTED_FILTER_RANGE_HZ):
        axes[0].axhline(endpoint/1e9, color="gray", ls=":",
                       label="Reported 6.02–7.06 GHz endpoints" if index == 0 else None)
    axes[0].set(xlabel="Normalized filter flux Φ/Φ0", ylabel="Filter frequency (GHz)")
    axes[0].legend(fontsize=8, loc="upper center")
    axes[1].plot(u, [r["squid_inductance_h"]*1e9 for r in rows])
    axes[1].set(xlabel="Normalized filter flux Φ/Φ0", ylabel="Midpoint SQUID inductance (nH)")
    save_figure(fig, paper / "flux_tuning.png",
                "Paper-nominal static calculation: Table S2, S6/S8/S9\n"
                "Asymmetric junctions 0.085 / 0.315 µA; bare line 9.3 GHz; no fit to measured curve", top=.92)
    fig, ax = plt.subplots(figsize=(8, 4.7))
    ax.plot(u, [r["frequency_sensitivity_hz_per_phi0"]/1e9 for r in rows])
    ax.set(xlabel="Normalized filter flux Φ/Φ0", ylabel="df_filter / du (GHz per Φ0)")
    save_figure(fig, sweeps / "flux_sensitivity.png",
                "Static control sensitivity: implicit derivative of S6/S9\n"
                "Table S2 parameters; independent normalized flux; zero-drive approximation", top=.92)


def make_linewidth_figures(paper):
    """Compare S10 with the readout-like pole."""
    frequencies = FILTER_GRID_HZ
    rows = linewidth_rows(frequencies)
    write_csv(paper / "linewidth_frequency.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for key, label in [("s10_induced_linewidth_hz", "S10 eliminated-environment rate"),
                      ("readout_like_pole_linewidth_hz", "Derived two-mode pole linewidth")]:
        axes[0].plot((frequencies-6.45e9)/1e6, [r[key]/1e6 for r in rows], label=label)
    axes[0].axhline(1.4, color="gray", ls="--", label="Q6 splitting = 1.4 MHz")
    axes[0].set(xlabel="Filter − readout detuning (MHz)", ylabel="Energy linewidth / 2π (MHz)")
    axes[0].legend(fontsize=8)
    axes[1].plot((frequencies-6.45e9)/1e6, [100*r["relative_s10_minus_pole"] for r in rows])
    axes[1].set(xlabel="Filter − readout detuning (MHz)", ylabel="(S10 − pole) / pole (%)")
    save_figure(fig, paper / "linewidth_frequency.png",
                "Paper-nominal static response: Q6-like readout 6.45 GHz\n"
                "g / 2π = 20 MHz; κ_filter / 2π = 150 MHz; intrinsic readout loss assumed zero", top=.92)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    # Sorting by real frequency would swap labels. Follow readout weight.
    readout_indices = np.argmax([[row["mode_0_readout_participation"], row["mode_1_readout_participation"]]
                                 for row in rows], axis=1)
    for indices, label in [(readout_indices, "Readout-like pole"), (1-readout_indices, "Filter-like pole")]:
        axes[0].plot(frequencies/1e9, [r[f"mode_{m}_frequency_hz"]/1e9 for r, m in zip(rows, indices)], label=label)
        axes[1].plot(frequencies/1e9, [r[f"mode_{m}_readout_participation"] for r, m in zip(rows, indices)], label=label)
    axes[0].set(xlabel="Filter frequency (GHz)", ylabel="Real pole frequency (GHz)")
    axes[1].set(xlabel="Filter frequency (GHz)", ylabel="Readout participation", ylim=(-.02, 1.02))
    for ax in axes:
        ax.legend(fontsize=8)
    save_figure(fig, paper / "mode_spectrum.png",
                "Derived linear two-mode diagnostic at paper-nominal parameters\n"
                "Readout 6.45 GHz; g / 2π = 20 MHz; κ_filter / 2π = 150 MHz; no qubit", top=.92)
    return rows


def operating_points(paper):
    """These settings are static. No reset pulse is simulated."""
    targets = linewidth_target_frequencies(DISPERSIVE_SPLITTING_RAD_S)
    names = ["Reported lower frequency bound", "Lower S10 readout target", "On resonance",
           "Upper S10 readout target", "Nominal idle/reset filter frequency (static only)", "Reported upper frequency bound"]
    frequencies = np.array([6.02e9, targets[0], 6.45e9, targets[1], 7e9, 7.06e9])
    rows = linewidth_rows(frequencies)
    for name, row in zip(names, rows):
        row["setting"] = name
        row["s6_flux_phi0_on_positive_branch"] = flux_for_frequency(row["filter_hz"])
        row["s6_frequency_reachable"] = row["s6_flux_phi0_on_positive_branch"] is not None
        row["measured_flux_calibration"] = False
    write_csv(paper / "operating_points.csv", rows)


def make_frequency_response(paper):
    """Plot susceptibility in seconds and the normalized line shape."""
    parameters = ReadoutParameters()
    frequency = parameters.readout_hz+np.linspace(-40e6, 40e6, 8001)
    settings = [
        ("Idle-frequency example", 7e9),
        ("Lower S10 target", linewidth_target_frequencies(DISPERSIVE_SPLITTING_RAD_S)[0]),
        ("Filter on resonance", parameters.readout_hz),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    rows = []
    for label, ff in settings:
        chi = susceptibility(frequency, ff)
        power = abs(chi[:, 0, 0])**2
        normalized = power/np.max(power)
        axes[0].plot((frequency-parameters.readout_hz)/1e6, abs(chi[:, 0, 0])*1e9, label=f"{label}: {ff/1e9:.4f} GHz")
        axes[1].plot((frequency-parameters.readout_hz)/1e6, normalized, label=label)
        for index, f in enumerate(frequency):
            row = dict(setting=label, filter_hz=ff, probe_hz=f, readout_hz=parameters.readout_hz,
                     abs_chi_rr_squared_s2=power[index], normalized_abs_chi_rr_squared=normalized[index])
            for a in range(2):
                for b in range(2):
                    row[f"chi_{a}{b}_real_s"] = chi[index, a, b].real
                    row[f"chi_{a}{b}_imag_s"] = chi[index, a, b].imag
            rows.append(row)
    axes[0].set(xlabel="Probe − bare readout frequency (MHz)", ylabel="|χ_rr| (ns)")
    axes[1].set(xlabel="Probe − bare readout frequency (MHz)", ylabel="Normalized |χ_rr|² (each peak = 1)", xlim=(-15, 15))
    axes[0].legend(fontsize=7, loc="upper right")
    axes[1].legend(fontsize=8, loc="upper right")
    save_figure(fig, paper / "frequency_response.png",
                "Static mode susceptibility at paper-nominal settings\n"
                "Response units are seconds; normalized curves are not transmitted-power fractions", top=.92)
    write_csv(paper / "frequency_response.csv", rows)


def coupling_sweep(sweeps):
    """Vary g at three fixed filter detunings."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    rows = []
    for offset in (0, 200e6, 550e6):
        subset = []
        for coupling in np.linspace(5e6, 30e6, 101):
            parameters = replace(ReadoutParameters(), coupling_rad_s=2*np.pi*coupling)
            row = linewidth_rows(np.array([parameters.readout_hz+offset]), parameters)[0]
            row["scope"] = "Exploratory g sweep; 20 MHz is the paper nominal value"
            rows.append(row)
            subset.append(row)
        g = np.array([r["coupling_rad_s"]/(2*np.pi*1e6) for r in subset])
        axes[0].plot(g, [r["s10_induced_linewidth_hz"]/1e6 for r in subset], label=f"Δ / 2π = {offset/1e6:g} MHz")
        axes[1].plot(g, [100*r["relative_s10_minus_pole"] for r in subset], label=f"Δ / 2π = {offset/1e6:g} MHz")
    axes[0].set(xlabel="Coupling g / 2π (MHz)", ylabel="S10 induced linewidth / 2π (MHz)")
    axes[1].set(xlabel="Coupling g / 2π (MHz)", ylabel="(S10 − pole) / pole (%)")
    for ax in axes:
        ax.axvline(20, color="gray", ls="--")
        ax.legend(fontsize=8)
    save_figure(fig, sweeps / "coupling_sensitivity.png",
                "Exploratory static coupling sensitivity; paper nominal g / 2π = 20 MHz\n"
                "fr = 6.45 GHz; κ_filter / 2π = 150 MHz; other parameters held fixed", top=.92)
    write_csv(sweeps / "coupling_sensitivity.csv", rows)


def control_comparison_rows(flux):
    """The loops have independent fluxes here."""
    notch = notch_frequency(flux)
    resonator = filter_frequency(flux)
    notch_zero = float(notch_frequency(0))
    resonator_zero = float(filter_frequency(0))
    return [dict(independent_flux_phi0=u, squid_notch_hz=a, xiao_filter_hz=b,
                 squid_frequency_over_zero_flux=a/notch_zero, xiao_frequency_over_zero_flux=b/resonator_zero,
                 common_control_line_demonstrated=False) for u, a, b in zip(flux, notch, resonator)]


def adapted_case_rows(nominal_rows):
    """Move fr to 7 GHz and hold g and κ fixed."""
    nominal = ReadoutParameters()
    adapted = replace(nominal, readout_hz=7e9)
    adapted_rows = linewidth_rows(FILTER_GRID_HZ, adapted)
    curves, points = [], []
    for label, parameters, rows in [
        ("A: paper-nominal Q6-like readout", nominal, nominal_rows),
        ("B: exploratory 7 GHz readout", adapted, adapted_rows),
    ]:
        curves.extend(dict(row, case=label, assumption="Single readout; constant g and kappa; zero intrinsic readout decay")
                      for row in rows)
        frequencies = linewidth_target_frequencies(DISPERSIVE_SPLITTING_RAD_S, parameters)
        settings = [("S10 splitting target", float(f)) for f in frequencies]
        settings.append(("Original 7 GHz idle frequency", 7e9))
        for kind, frequency in settings:
            row = linewidth_rows(np.array([frequency]), parameters)[0]
            row.update(case=label, setting=kind,
                       within_reported_filter_span=REPORTED_FILTER_RANGE_HZ[0]<=frequency<=REPORTED_FILTER_RANGE_HZ[1],
                       s6_flux_phi0=flux_for_frequency(frequency),
                       two_port_screen_applicable=False, two_port_transmitted_power=None)
            points.append(row)
    return curves, points


def architecture_rows():
    # The CSV describes these standalone models only.
    specifications = [
        ("Fixed shunt-LC notch", "None",
         "Fixed rejection zero", "No flux actuator in model",
         "Bare two-port S parameters",
         "Connect a readout and specify its attachment"),
        ("Simple series-LC bandpass", "None",
         "Fixed transmission maximum", "No flux actuator in model",
         "Bare two-port S parameters",
         "Connect a readout and calculate its loading"),
        ("SQUID shunt-LC notch", "Independent SQUID loop flux",
         "Rejection-zero frequency", "One filter loop actuator; shared qubit line untested",
         "Bare two-port S parameters",
         "Supply qubit/filter flux maps and coupling-point environment"),
        ("Yan N4 broadband bandpass", "None in implemented design",
         "Fixed multistage passband", "Four coupled modes; no tuning actuator in model",
         "Bare two-port S and stage LDOS",
         "Select and load a filter stage with an equivalent readout"),
        ("Xiao tunable resonator filter", "Independent asymmetric-SQUID flux",
         "Filter resonance and induced readout linewidth", "Midpoint SQUID, dedicated Z control; coupler path for reset",
         "Static tuning, linewidth and mode susceptibility",
         "Calibrate mode/port couplings and add a common connected environment"),
    ]
    return [dict(architecture=name, control=control, controlled_quantity=quantity, hardware_context=hardware,
                 implemented_observables=observables, required_for_common_lifetime_comparison=missing,
                 demonstrated_shared_control_tracking=False)
            for name, control, quantity, hardware, observables, missing in specifications]


def existing_context_rows():
    """Only the two-port models get a transmission score."""
    selected = {"Broadband N4 symmetric", "Simple series-LC bandpass", "Fixed 5 GHz notch", "SQUID held at 4.75 GHz"}
    rows = []
    for name, evaluate, _ in designs():
        if name in selected:
            metric = evaluate_requirement(evaluate)
            rows.append(dict(architecture=name, observable="Bare two-port power", screen_applicable=True,
                             min_readout_band_power=metric["min_readout_band_power"],
                             worst_candidate_attenuation_db=metric["worst_candidate_attenuation_db"],
                             passes_90_percent=metric["meets_readout_requirement"]))
    rows.append(dict(architecture="Xiao static linewidth model", observable="Induced linewidth and susceptibility",
                     screen_applicable=False, min_readout_band_power=None,
                     worst_candidate_attenuation_db=None, passes_90_percent=None))
    return rows


def compare(out, nominal_rows):
    flux = np.linspace(0, .45, 451)
    controls = control_comparison_rows(flux)
    write_csv(out / "control_comparison.csv", controls)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for name, key, ratio in [("Existing SQUID notch", "squid_notch_hz", "squid_frequency_over_zero_flux"),
                            ("Xiao midpoint-SQUID resonator", "xiao_filter_hz", "xiao_frequency_over_zero_flux")]:
        axes[0].plot(flux, [r[key]/1e9 for r in controls], label=name)
        axes[1].plot(flux, [r[ratio] for r in controls], label=name)
    axes[0].set(ylabel="Notch / filter frequency (GHz)")
    axes[1].set(ylabel="Frequency divided by its own zero-flux value")
    for ax in axes:
        ax.set(xlabel="Independent normalized loop flux u")
        ax.legend(fontsize=8)
    save_figure(fig, out / "control_comparison.png",
                "Architecture comparison: independent flux coordinates\n"
                "Existing symmetric SQUID shunt notch vs Xiao asymmetric midpoint SQUID; no shared-line mapping", top=.92)
    curves, points = adapted_case_rows(nominal_rows)
    write_csv(out / "adapted_linewidth.csv", curves)
    write_csv(out / "case_operating_points.csv", points)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, label in zip(axes, dict.fromkeys(r["case"] for r in curves)):
        selected = [r for r in curves if r["case"] == label]
        f = np.array([r["filter_hz"] for r in selected])/1e9
        ax.plot(f, [r["s10_induced_linewidth_hz"]/1e6 for r in selected], label="S10 induced linewidth")
        ax.plot(f, [r["readout_like_pole_linewidth_hz"]/1e6 for r in selected], ls="--", label="Two-mode pole diagnostic")
        ax.axhline(1.4, color="gray", ls=":", label="Selected 1.4 MHz target")
        ax.axvspan(7.06, 7.22, color="gray", alpha=.12, label="Outside reported tuning span")
        ax.axvline(7, color="tab:red", ls=":", label="Original 7 GHz idle setting")
        ax.set(title=label, xlabel="Filter frequency (GHz)", ylabel="Linewidth / 2π (MHz)", xlim=(6.02, 7.22))
        ax.legend(fontsize=7, loc="upper right" if label.startswith("A:") else "upper left")
    save_figure(fig, out / "adapted_linewidth.png",
                "Case A versus Case B: static readout-frequency placement\n"
                "Same filter hardware; g / 2π = 20 MHz and κ_filter / 2π = 150 MHz assumed fixed; no S21 screen", top=.92)
    write_csv(out / "architecture_comparison.csv", architecture_rows())
    write_csv(out / "existing_two_port_context.csv", existing_context_rows())


def run(out):
    paper = out / "xiao_tunable" / "paper_reproduction"
    sweeps = out / "xiao_tunable" / "parameter_sweeps"
    make_tuning_figures(paper, sweeps)
    nominal_rows = make_linewidth_figures(paper)
    operating_points(paper)
    make_frequency_response(paper)
    coupling_sweep(sweeps)
    compare(out / "comparisons" / "xiao_vs_existing", nominal_rows)
