"""Measure the SQUID notch over the selected flux interval."""

import numpy as np

from filters.common import Z0
from filters.fixed_notch.model import NOTCH_HZ, analytical, build_network
from filters.reporting import RESULTS, magnitude_db, write_csv
from filters.tunable_notch.model import NOTCH_TOL_HZ, mismatch_attenuation, network_features
from filters.tunable_notch.plotting import make_design_figures
from filters.tunable_notch.squid import (
    FIXED_L, PHI0, READOUT_HZ, U_MAX, flux_for_target, notch_frequency, squid_inductance,
)


OUTPUT = RESULTS / "tunable_notch"


def operating_point(u):
    """Measure one biased circuit. The fixed reference has no applied flux."""
    if u is None:
        inductance_h, center_hz = FIXED_L, NOTCH_HZ
    else:
        inductance_h, center_hz = squid_inductance(u), notch_frequency(u)
    measured_hz, low_hz, high_hz = network_features(inductance_h)

    # Include both centers and both edges even when they're outside the main figure.
    checks = np.linspace(3e9, 9e9, 301)
    probes = [NOTCH_HZ, READOUT_HZ, center_hz, measured_hz, low_hz, high_hz]
    frequencies = np.unique(np.r_[checks, probes])
    s = build_network(frequencies, inductance_h).s
    s11, s21 = analytical(frequencies, inductance_h)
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
    """Measure the same 48 biases and collect the fixed and selected SQUID rows."""
    # Add the exact operating biases to the equally spaced flux sweep.
    selected = [0.0, flux_for_target(4.75e9), flux_for_target(4.5e9), 0.32, U_MAX]
    biases = np.unique(np.r_[np.linspace(0, U_MAX, 46), selected])
    flux_rows = [operating_point(u) for u in biases]
    by_flux = {row["normalized_flux_phi0"]: row for row in flux_rows}
    representative = [operating_point(None)] + [by_flux[u] for u in selected]
    return flux_rows, representative


def write_results(flux_rows):
    """Save the flux table and the three figures describing the tunable design."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "flux_sweep.csv", flux_rows)
    make_design_figures(OUTPUT, flux_rows)


def main():
    """Regenerate the tunable-notch design results from the reference parameters."""
    flux_rows, _ = run_flux_sweep()
    write_results(flux_rows)
    worst_hz = max(abs(r["network_notch_hz"] - r["analytical_notch_hz"]) for r in flux_rows)
    print(f"Maximum notch-frequency discrepancy over {len(flux_rows)} biases: {worst_hz:.4g} Hz")
    print(f"Wrote three figures and flux_sweep.csv to {OUTPUT}")


if __name__ == "__main__":
    main()
