"""Compare the adapted broadband filter with the preserved LC and SQUID models.

The common requirement is at least 90% transmitted power throughout 6.9–7.1
GHz. It is a declared engineering screen for these bare two-ports, not a
readout-fidelity target or a test of Purcell-limited lifetime.
"""

from functools import partial
import json
import numpy as np

from comparisons.fixed_vs_tunable import target_sweep
from filters.benchmarks import (
    CANDIDATE_BAND_HZ, MIN_READOUT_POWER, MISMATCH_HZ, READOUT_BAND_HZ, READOUT_HZ,
    evaluate_requirement,
)
from filters.bandpass import model as simple
from filters.fixed_notch import model as fixed
from filters.tunable_notch import model as tunable
from filters.tunable_notch.squid import flux_for_target, squid_inductance, notch_frequency
from filters.broadband_bandpass.coupled_mode import FilterDesign, adapted_design
from filters.broadband_bandpass.plotting import plt, save_figure, plot_response, network_rows, export_traces
from filters.reporting import RESULTS, magnitude_db, write_csv


OUTPUT = RESULTS / "comparisons" / "broadband_vs_notch"
HELD_FLUX = flux_for_target(4.75e9)


def designs():
    """Return evaluators and metadata without changing any earlier filter defaults."""
    broadband = adapted_design()
    items = []
    definitions = [
        ("Broadband N4 symmetric", broadband.build_network, 7e9, 600e6, "pass", "symmetric", None),
        ("Simple series-LC bandpass", simple.build_network, 7e9,
         np.diff(simple.half_power_edges())[0], "pass", "symmetric", None),
        ("Fixed 5 GHz notch", fixed.build_network, 5e9,
         np.diff(fixed.half_power_edges())[0], "stop", "symmetric", None),
        ("SQUID held at zero flux", partial(tunable.build_network, u=0), 5e9,
         np.diff(fixed.half_power_edges())[0], "stop", "symmetric", 0.0),
        ("SQUID held at 4.75 GHz", partial(tunable.build_network, u=HELD_FLUX), 4.75e9,
         np.diff(fixed.half_power_edges(squid_inductance(HELD_FLUX)))[0], "stop", "symmetric", HELD_FLUX),
        ("SQUID held at cutoff u=0.45", partial(tunable.build_network, u=0.45), notch_frequency(0.45),
         np.diff(fixed.half_power_edges(squid_inductance(0.45)))[0], "stop", "symmetric", 0.45),
        ("Broadband N4 asymmetric", FilterDesign(4, 7e9, 600e6, 20).build_network,
         7e9, 600e6, "pass", "weak input / strong output", None),
    ]
    for label, evaluate, center, bandwidth, kind, coupling, flux in definitions:
        coupled_design = getattr(evaluate, "__self__", None)
        is_coupled_mode = isinstance(coupled_design, FilterDesign)
        measured_width = (np.diff(coupled_design.half_power_edges())[0]
                          if is_coupled_mode else bandwidth)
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


def held_comparisons():
    """Save full complex spectra and compare transmission, reflection, and readout."""
    freq = np.unique(np.r_[np.linspace(3e9, 9e9, 3001), 4.75e9, 5e9, 7e9])
    items = designs()
    metrics, curves, operating = [], {}, []
    probes = np.array([4.5e9, 4.75e9, 5e9, 5.25e9, 5.5e9, 6.9e9, 7e9, 7.1e9])
    for label, evaluate, params in items:
        curves[label] = evaluate(freq).s
        operating.extend(network_rows(probes, evaluate(probes).s, label, **params))
        metrics.append(dict(design=label, **params, **evaluate_requirement(evaluate)))
    export_traces(OUTPUT / "held_responses.csv", freq,
                  ((label, curves[label], params) for label, _, params in items))
    write_csv(OUTPUT / "operating_points.csv", operating)
    write_csv(OUTPUT / "readout_rejection_metrics.csv", metrics)

    for other, filename in [("Simple series-LC bandpass", "versus_simple_bandpass.png"),
                            ("Fixed 5 GHz notch", "versus_fixed_notch.png")]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
        for label in ("Broadband N4 symmetric", other):
            for ax, reflection in zip(axes[:2], (False, True)):
                plot_response(ax, freq, curves[label], label, reflection=reflection)
                ax.set(xlim=(3, 9), ylim=(-100, 3)); ax.legend(fontsize=8)
            axes[2].plot(freq/1e9, abs(curves[label][:, 1, 0])**2, label=label)
        axes[2].axhline(MIN_READOUT_POWER, color="gray", ls="--", label="90% requirement")
        axes[2].axvspan(6.9, 7.1, color="tab:green", alpha=.1)
        axes[2].set(xlim=(6.5, 7.5), ylim=(0, 1.04), xlabel="Frequency (GHz)", ylabel="Transmitted power fraction")
        axes[2].legend(fontsize=8)
        baseline = next(row for row in metrics if row["design"] == other)
        save_figure(fig, OUTPUT / filename,
                    f"Adapted N4: f0 = 7 GHz, BW = 0.6 GHz, symmetric; {other}\n"
                    f"Baseline f0 = {baseline['center_hz']/1e9:g} GHz, half-power {baseline['bandwidth_kind']} width = "
                    f"{baseline['bandwidth_hz']/1e9:.3f} GHz; ideal 50 ohm two-ports")
    return freq, curves, metrics


def retuned_data(targets):
    """Evaluate each independently retuned target without writing files or plotting.

    Unreachable targets retain missing retuned values. The held SQUID and
    broadband columns always keep one fixed design across the whole sweep.
    """
    targets = np.atleast_1d(np.asarray(targets, dtype=float))
    rows = target_sweep(targets)
    broadband = adapted_design()
    broad_s = broadband.scattering(targets)
    offsets = np.column_stack((targets - MISMATCH_HZ, targets + MISMATCH_HZ))
    nearby_db = -magnitude_db(broadband.scattering(offsets.ravel())[:, 1, 0]).reshape(-1, 2)
    held_s = tunable.build_network(targets, HELD_FLUX).s
    retuned_complex = []
    for index, row in enumerate(rows):
        row.update(broadband_attenuation_db=float(-magnitude_db(broad_s[index, 1, 0])),
                   held_4p75ghz_attenuation_db=float(-magnitude_db(held_s[index, 1, 0])),
                   retuned_readout_7ghz_power=None, retuned_min_readout_band_power=None,
                   retuned_meets_readout_requirement=None,
                   broadband_minus_10mhz_attenuation_db=None, broadband_plus_10mhz_attenuation_db=None)
        row["broadband_minus_10mhz_attenuation_db"], row["broadband_plus_10mhz_attenuation_db"] = nearby_db[index]
        if row["reachable"]:
            u = row["required_flux_phi0"]
            # |S21|² increases away from a single shunt-LC zero on either side.
            # The point nearest that zero gives the continuous readout-band minimum.
            worst_readout = np.clip(row["retuned_notch_hz"], *READOUT_BAND_HZ)
            probes = np.array([offsets[index, 0], targets[index], offsets[index, 1], READOUT_HZ])
            grid, indices = np.unique(np.r_[probes, worst_readout], return_inverse=True)
            scattering = tunable.build_network(grid, u).s[indices]
            power = np.abs(scattering[:, 1, 0]) ** 2
            floor = power[-1]
            row["retuned_readout_7ghz_power"] = abs(scattering[3, 1, 0]) ** 2
            row["retuned_min_readout_band_power"] = floor
            row["retuned_meets_readout_requirement"] = bool(floor >= MIN_READOUT_POWER)
            retuned_complex.extend(network_rows(probes, scattering[:-1], "Independently retuned SQUID",
                                                target_hz=row["target_hz"], flux_phi0=u))
    return rows, retuned_complex


def retuned_comparison(freq, curves):
    """Separate fixed-bias frequency sweeps from independently retuned target points."""
    targets = np.linspace(*CANDIDATE_BAND_HZ, 101)
    rows, retuned_complex = retuned_data(targets)
    write_csv(OUTPUT / "retuned_targets.csv", rows)
    write_csv(OUTPUT / "retuned_complex.csv", retuned_complex)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for label in ("Broadband N4 symmetric", "Fixed 5 GHz notch", "SQUID held at 4.75 GHz"):
        plot_response(axes[0, 0], freq, curves[label], label)
        axes[0, 1].plot(freq/1e9, abs(curves[label][:, 1, 0])**2, label=label)
    axes[0, 0].set(xlim=(4.5, 5.5), ylim=(-100, 3)); axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(xlim=(6.9, 7.1), ylim=(0, 1.03), xlabel="Frequency (GHz)", ylabel="Readout power, held bias")
    axes[0, 1].axhline(.9, ls="--", color="gray"); axes[0, 1].legend(fontsize=8)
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
    broad_min = evaluate_requirement(adapted_design().build_network)["min_readout_band_power"]
    axes[1, 1].axhline(broad_min, color="tab:blue", label="Held broadband N4")
    axes[1, 1].axhline(.9, ls="--", color="gray", label="90% requirement")
    axes[1, 1].axvspan(5, 5.5, alpha=.12, color="gray")
    axes[1, 1].text(5.04, .55, "Retuning unavailable\nabove 5 GHz", fontsize=8)
    axes[1, 1].set(xlabel="Candidate target (GHz)", ylabel="Minimum power over 6.9–7.1 GHz",
                   xlim=(4.5, 5.5), ylim=(0, 1.04))
    axes[1, 1].legend(fontsize=8)
    save_figure(fig, OUTPUT / "versus_squid.png",
                "Adapted simulations: broadband N4 (7 GHz / 600 MHz / symmetric) vs SQUID notch\n"
                "Held SQUID: 4.75 GHz, stop width 3.544 GHz; independent retuning limited to 4.5–5 GHz; 50 ohm")
    return rows


def tradeoff(metrics):
    """Sweep bandwidth and held flux under one finite-band readout requirement."""
    rows = []
    for order in (2, 4, 6):
        for bandwidth in np.linspace(180e6, 1800e6, 55):
            design = adapted_design(order, bandwidth)
            rows.append(dict(family=f"Broadband N{order}", parameter="bandwidth_hz", parameter_value=bandwidth,
                             **evaluate_requirement(design.build_network)))
    for u in np.linspace(0, .45, 91):
        rows.append(dict(family="Held SQUID flux sweep", parameter="flux_phi0", parameter_value=u,
                         **evaluate_requirement(partial(tunable.build_network, u=u))))
    write_csv(OUTPUT / "tradeoff.csv", rows)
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
    save_figure(fig, OUTPUT / "readout_rejection_tradeoff.png",
                "Adapted bare-two-port tradeoff: same readout and candidate intervals\n"
                "Symmetric broadband f0 = 7 GHz, BW = 0.18–1.8 GHz; held SQUID u = 0–0.45; 50 ohm")
    return rows


def main():
    """Write the new comparison figures and data without regenerating old results."""
    freq, curves, metrics = held_comparisons()
    retuned_comparison(freq, curves)
    tradeoff(metrics)
    print(json.dumps(metrics, indent=2))
    print(f"Wrote four comparison figures and six CSVs to {OUTPUT}")


if __name__ == "__main__":
    main()
