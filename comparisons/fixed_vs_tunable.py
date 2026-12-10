"""Compare the fixed notch with the independently biased SQUID notch."""

import numpy as np

from filters.fixed_notch.model import analytical, build_network
from filters.benchmarks import MISMATCH_HZ
from filters.reporting import RESULTS, magnitude_db, write_csv
from filters.tunable_notch.plotting import make_comparison_figures
from filters.tunable_notch.simulate import run_flux_sweep, write_results
from filters.tunable_notch.squid import (
    FIXED_L, U_MAX, flux_for_target, notch_frequency, squid_inductance,
)


OUTPUT = RESULTS / "comparisons" / "fixed_vs_tunable"


def target_sweep(targets):
    """Compare two held filters with a SQUID biased separately for each target."""
    targets = np.atleast_1d(np.asarray(targets, dtype=float))
    if not np.all(np.isfinite(targets) & (targets > 0)):
        raise ValueError("Target sweep frequencies must be finite and positive")
    fixed = build_network(targets, FIXED_L)
    zero_flux = build_network(targets, squid_inductance(0))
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
            through = build_network(probes, inductance_h).s[:, 1, 0]
            minus_db, plus_db = -10 * np.log10(np.abs(through[[0, 2]]) ** 2)
            ideal_attenuation = np.inf
            # An endpoint bias can leave a tiny offset admitted by the tolerance.
            if u in (0, U_MAX) and target != center_hz:
                _, target_s21 = analytical([target], inductance_h)
                ideal_attenuation = -magnitude_db(target_s21[0])
            row.update(
                retuned_notch_hz=center_hz, target_minus_notch_hz=target - center_hz,
                retuned_ideal_attenuation_db=ideal_attenuation,
                retuned_network_abs_s21=abs(through[1]),
                minus_10mhz_attenuation_db=minus_db, plus_10mhz_attenuation_db=plus_db,
            )
        rows.append(row)
    return rows


def main():
    """Regenerate the fixed-versus-tunable comparison and its shared flux results."""
    flux_rows, representative = run_flux_sweep()
    write_results(flux_rows)
    target_rows = target_sweep(np.linspace(4.5e9, 5.5e9, 101))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "operating_points.csv", representative)
    write_csv(OUTPUT / "target_sweep.csv", target_rows)
    make_comparison_figures(OUTPUT, flux_rows, target_rows, representative)
    print(f"Wrote three figures and two CSVs to {OUTPUT}")


if __name__ == "__main__":
    main()
