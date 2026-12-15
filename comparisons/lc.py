"""Compare the fixed LC circuits and the independently biased SQUID notch."""
import numpy as np

from filters.common import C, CANDIDATE_BAND_HZ, MISMATCH_HZ, PHI0, READOUT_HZ, Z0
from filters.lc import (
    BANDPASS_HZ, BANDPASS_L, FIXED_L, NOTCH_HZ, NOTCH_TOL_HZ, U_MAX,
    flux_for_target, mismatch_attenuation, network_features, notch_frequency,
    series_analytical, series_edges, series_network, shunt_analytical,
    shunt_edges, shunt_network, squid_inductance,
)
from filters.reporting import magnitude_db, write_csv
from .lc_plots import plot_response, tunable_figures


def fixed_point(kind):
    probes = [NOTCH_HZ, READOUT_HZ]
    if kind == "notch":
        inductance_h, target_hz = FIXED_L, NOTCH_HZ
        network = shunt_network(probes)
        _, ideal_s21 = shunt_analytical(probes)
        low, high = shunt_edges()
        topology = "series LC to ground"
    else:
        inductance_h, target_hz = BANDPASS_L, BANDPASS_HZ
        network = series_network(probes)
        _, ideal_s21 = series_analytical(probes)
        low, high = series_edges()
        topology = "series LC in signal path"
    row = {
        "circuit": kind, "topology": topology, "inductance_h": inductance_h,
        "capacitance_f": C, "z0_ohm": Z0, "resonance_hz": target_hz,
        "half_power_low_hz": low, "half_power_high_hz": high, "bandwidth_hz": high - low,
    }
    for i, probe in enumerate(probes):
        tag = f"{probe / 1e9:g}ghz"
        row[f"ideal_s21_db_{tag}"] = magnitude_db(ideal_s21[i])
        row[f"ideal_transmitted_power_fraction_{tag}"] = abs(ideal_s21[i]) ** 2
        row[f"network_abs_s21_{tag}"] = abs(network.s[i, 1, 0])
        row[f"network_abs_s11_{tag}"] = abs(network.s[i, 0, 0])
    return row


def operating_point(u):
    """Use u=None for the fixed notch."""
    if u is None:
        inductance_h, center_hz = FIXED_L, NOTCH_HZ
    else:
        inductance_h, center_hz = squid_inductance(u), notch_frequency(u)
    measured_hz, low_hz, high_hz = network_features(inductance_h)

    # Check the analytic and measured centers, plus both half-power edges.
    checks = np.linspace(3e9, 9e9, 301)
    probes = [NOTCH_HZ, READOUT_HZ, center_hz, measured_hz, low_hz, high_hz]
    frequencies = np.unique(np.r_[checks, probes])
    s = shunt_network(frequencies, inductance_h).s
    s11, s21 = shunt_analytical(frequencies, inductance_h)
    expected = np.stack([s11, s21, s21, s11], axis=-1).reshape(s.shape)
    max_error = np.max(np.abs(s - expected))
    if not (max_error <= 2e-12 and abs(measured_hz - center_hz) <= NOTCH_TOL_HZ):
        raise ValueError(f"Network disagrees with the analytical prediction at u={u}")

    at_5, at_7, at_center, at_minimum = s[np.searchsorted(frequencies, probes[:4]), 1, 0]
    minus_db, plus_db = mismatch_attenuation(inductance_h, center_hz)
    return {
        "filter_type": "fixed" if u is None else "squid",
        "normalized_flux_phi0": u,
        "applied_flux_wb": None if u is None else u * PHI0,
        "inside_flux_interval": None if u is None else 0 <= u <= U_MAX,
        "distance_to_half_flux_phi0": None if u is None else 0.5 - u,
        "inductance_h": inductance_h,
        "analytical_notch_hz": center_hz, "network_notch_hz": measured_hz,
        "network_half_power_low_hz": low_hz, "network_half_power_high_hz": high_hz,
        "network_bandwidth_hz": high_hz - low_hz,
        "analytical_bandwidth_hz": Z0 / (4 * np.pi * inductance_h),
        "ideal_center_abs_s21": 0.0,  # The resonant shunt is an ideal short.
        "ideal_center_attenuation_db": np.inf,
        "network_abs_s21_at_analytical_center": abs(at_center),
        "network_abs_s21_at_extracted_minimum": abs(at_minimum),
        "network_s21_db_5ghz": magnitude_db(at_5),
        "network_power_fraction_5ghz": abs(at_5) ** 2,
        "network_s21_db_7ghz": magnitude_db(at_7),
        "network_power_fraction_7ghz": abs(at_7) ** 2,
        "minus_10mhz_attenuation_db": minus_db, "plus_10mhz_attenuation_db": plus_db,
        "max_abs_complex_s_error": max_error,
    }


def run_flux_sweep():
    """Include the exact target biases in the uniform sweep."""
    selected = [0.0, flux_for_target(4.75e9), flux_for_target(4.5e9), 0.32, U_MAX]
    biases = np.unique(np.r_[np.linspace(0, U_MAX, 46), selected])
    flux_rows = [operating_point(u) for u in biases]
    by_flux = {row["normalized_flux_phi0"]: row for row in flux_rows}
    representative = [operating_point(None)] + [by_flux[u] for u in selected]
    return flux_rows, representative


def target_sweep(targets):
    """Compare both held circuits with a SQUID retuned for each target."""
    targets = np.atleast_1d(np.asarray(targets, dtype=float))
    if not np.all(np.isfinite(targets) & (targets > 0)):
        raise ValueError("Target sweep frequencies must be finite and positive")
    fixed = shunt_network(targets, FIXED_L)
    zero_flux = shunt_network(targets, squid_inductance(0))
    rows = []
    for i, target in enumerate(targets):
        u = flux_for_target(target)
        row = {
            "target_hz": target, "reachable": u is not None, "required_flux_phi0": u,
            "retuned_notch_hz": None, "target_minus_notch_hz": None,
            "fixed_attenuation_db": -magnitude_db(fixed.s[i, 1, 0]),
            "zero_flux_attenuation_db": -magnitude_db(zero_flux.s[i, 1, 0]),
            "retuned_ideal_attenuation_db": None, "retuned_network_abs_s21": None,
            "minus_10mhz_attenuation_db": None, "plus_10mhz_attenuation_db": None,
        }
        if u is not None:
            inductance_h = squid_inductance(u)
            center_hz = notch_frequency(u)
            probes = [target - MISMATCH_HZ, target, target + MISMATCH_HZ]
            through = shunt_network(probes, inductance_h).s[:, 1, 0]
            minus_db, plus_db = -10 * np.log10(np.abs(through[[0, 2]]) ** 2)
            ideal_attenuation = np.inf
            # An endpoint can be detuned by up to 1 mHz.
            if u in (0, U_MAX) and target != center_hz:
                _, target_s21 = shunt_analytical([target], inductance_h)
                ideal_attenuation = -magnitude_db(target_s21[0])
            row.update(
                retuned_notch_hz=center_hz, target_minus_notch_hz=target - center_hz,
                retuned_ideal_attenuation_db=ideal_attenuation,
                retuned_network_abs_s21=abs(through[1]),
                minus_10mhz_attenuation_db=minus_db, plus_10mhz_attenuation_db=plus_db,
            )
        rows.append(row)
    return rows


def run(out):
    """Write the fixed LC and tunable notch results under out."""
    fixed = out / "comparisons" / "fixed_vs_bandpass"
    fixed.mkdir(parents=True, exist_ok=True)
    probes = np.linspace(3e9, 9e9, 6001)
    notch, bandpass = shunt_network(probes), series_network(probes)
    notch_row = fixed_point("notch")
    bandpass_row = fixed_point("bandpass")
    write_csv(out / "fixed_notch" / "operating_point.csv", [notch_row])
    write_csv(out / "bandpass" / "operating_point.csv", [bandpass_row])
    freq_hz = notch.f
    candidate = (freq_hz >= CANDIDATE_BAND_HZ[0]) & (freq_hz <= CANDIDATE_BAND_HZ[1])
    transmission = {"notch": notch.s[:, 1, 0], "bandpass": bandpass.s[:, 1, 0]}
    reflection = {"notch": notch.s[:, 0, 0], "bandpass": bandpass.s[:, 0, 0]}
    plot_response(fixed / "transmission.png", freq_hz, transmission,
                  "Transmission through the fixed filters", r"$20\,\log_{10}|S_{21}|$ (dB)")
    plot_response(fixed / "reflection.png", freq_hz, reflection,
                  "Reflection from the fixed filters", r"$20\,\log_{10}|S_{11}|$ (dB)")
    plot_response(fixed / "candidate_attenuation.png", freq_hz[candidate],
                  {kind: s21[candidate] for kind, s21 in transmission.items()},
                  "Attenuation across the candidate qubit interval", r"$-20\,\log_{10}|S_{21}|$ (dB)",
                  attenuation=True)
    write_csv(fixed / "comparison.csv", [notch_row, bandpass_row])

    design = out / "tunable_notch"
    comparison = out / "comparisons" / "fixed_vs_tunable"
    flux_rows, representative = run_flux_sweep()
    target_rows = target_sweep(np.linspace(*CANDIDATE_BAND_HZ, 101))
    write_csv(design / "flux_sweep.csv", flux_rows)
    write_csv(comparison / "operating_points.csv", representative)
    write_csv(comparison / "target_sweep.csv", target_rows)
    tunable_figures(design, comparison, flux_rows, target_rows, representative)
