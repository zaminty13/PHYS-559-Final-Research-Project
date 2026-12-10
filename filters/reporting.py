"""Small helpers for saving the results shared by the filter simulations."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"


def magnitude_db(coefficient):
    """Convert a wave amplitude to dB, keeping an exact zero as negative infinity."""
    with np.errstate(divide="ignore"):
        return 20 * np.log10(np.abs(coefficient))


def write_csv(path, rows):
    """Stream full-precision rows and replace an earlier result only after a complete write."""
    path = Path(path)
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        raise ValueError(f"No rows to export to {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, prefix=".phys559-", suffix=".tmp", delete=False,
                                mode="w", newline="", encoding="utf-8")
    pending = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=first.keys())
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def fixed_comparison_row(model, kind, target_hz, inductance_h):
    """Collect the original 5 and 7 GHz checks for one fixed LC design."""
    probes = [5e9, 7e9]
    network = model.build_network(probes, inductance_h)
    _, ideal_s21 = model.analytical(probes, inductance_h)
    low, high = model.half_power_edges(inductance_h)
    topologies = {"notch": "series LC to ground", "bandpass": "series LC in signal path"}
    row = {
        "circuit": kind, "topology": topologies[kind], "inductance_h": inductance_h,
        "capacitance_f": model.C, "z0_ohm": model.Z0, "resonance_hz": target_hz,
        "half_power_low_hz": low, "half_power_high_hz": high, "bandwidth_hz": high - low,
    }
    for i, probe in enumerate(probes):
        tag = f"{probe / 1e9:g}ghz"
        row[f"ideal_s21_db_{tag}"] = magnitude_db(ideal_s21[i])
        row[f"ideal_transmitted_power_fraction_{tag}"] = abs(ideal_s21[i]) ** 2
        row[f"network_abs_s21_{tag}"] = abs(network.s[i, 1, 0])
        row[f"network_abs_s11_{tag}"] = abs(network.s[i, 0, 0])
    return row
