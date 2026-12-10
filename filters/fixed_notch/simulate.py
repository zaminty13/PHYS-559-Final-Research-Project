"""Run the existing fixed-notch sweep and its two reference-frequency checks."""

import numpy as np

from . import model
from filters.reporting import RESULTS, fixed_comparison_row, write_csv


def operating_point():
    """Evaluate the two reference probes for the single-row export."""
    return fixed_comparison_row(model, "notch", model.NOTCH_HZ, model.INDUCTANCE_H)


def simulate():
    """Evaluate the original 3–9 GHz grid and return the network and numerical row."""
    frequency_hz = np.linspace(3e9, 9e9, 6001)
    network = model.build_network(frequency_hz)
    return network, operating_point()


def main():
    """Save the fixed-notch row from the existing comparison as its own table."""
    path = RESULTS / "fixed_notch" / "operating_point.csv"
    write_csv(path, [operating_point()])
    print(f"Wrote the fixed-notch results to {path}")


if __name__ == "__main__":
    main()
