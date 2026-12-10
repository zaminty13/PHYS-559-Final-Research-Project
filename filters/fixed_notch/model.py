"""Ideal lossless shunt LC notch with equal real port impedances."""

from skrf.circuit import Circuit

from filters.common import (
    C, Z0, half_power_frequencies, inductance, lc_elements, positive, series_impedance,
)


NOTCH_HZ = 5e9
INDUCTANCE_H = inductance(NOTCH_HZ)


def build_network(freq_hz, inductance_h=INDUCTANCE_H, capacitance=C, z0=Z0):
    """Build the grounded series LC branch and return its two-port network.

    Inputs use Hz, H, F, and ohms. Each inner list joins terminals at one
    zero-length node. The two external ports appear in measurement order.
    """
    frequency, port1, port2, coil, cap = lc_elements(
        freq_hz, inductance_h, capacitance, z0,
    )
    ground = Circuit.Ground(frequency, "ground", z0=z0)
    nodes = [
        [(port1, 0), (port2, 0), (coil, 0)],
        [(coil, 1), (cap, 0)],
        [(cap, 1), (ground, 0)],
    ]
    return Circuit(nodes, name="notch").network


def analytical(freq_hz, inductance_h=INDUCTANCE_H, capacitance=C, z0=Z0):
    """Calculate complex (S11, S21) independently of the circuit solver.

    Inputs use SI units. Writing the shunt response in terms of impedance
    keeps it finite at resonance, where the branch becomes an ideal short.
    """
    positive(z0, "Reference impedance (ohms)")
    impedance = series_impedance(freq_hz, inductance_h, capacitance)
    denominator = 2 * impedance + z0
    return -z0 / denominator, 2 * impedance / denominator


def half_power_edges(inductance_h=INDUCTANCE_H, capacitance=C, z0=Z0):
    """Return the edges in Hz of the interval with less than half-power transmission."""
    return half_power_frequencies(inductance_h, capacitance, positive(z0, "Reference impedance (ohms)") / 2)
