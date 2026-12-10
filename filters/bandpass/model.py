"""Ideal lossless series LC bandpass with equal real port impedances."""

from skrf.circuit import Circuit

from filters.common import (
    C, Z0, half_power_frequencies, inductance, lc_elements, positive, series_impedance,
)


BANDPASS_HZ = 7e9
INDUCTANCE_H = inductance(BANDPASS_HZ)


def build_network(freq_hz, inductance_h=INDUCTANCE_H, capacitance=C, z0=Z0):
    """Build the series L and C in the signal path using Hz, H, F, and ohms.

    Each inner list joins terminals at one zero-length node. The two
    external ports appear in measurement order.
    """
    _, port1, port2, coil, cap = lc_elements(
        freq_hz, inductance_h, capacitance, z0,
    )
    nodes = [
        [(port1, 0), (coil, 0)],
        [(coil, 1), (cap, 0)],
        [(cap, 1), (port2, 0)],
    ]
    return Circuit(nodes, name="bandpass").network


def analytical(freq_hz, inductance_h=INDUCTANCE_H, capacitance=C, z0=Z0):
    """Calculate complex (S11, S21) from the series impedance using SI inputs."""
    positive(z0, "Reference impedance (ohms)")
    impedance = series_impedance(freq_hz, inductance_h, capacitance)
    denominator = 2 * z0 + impedance
    return impedance / denominator, 2 * z0 / denominator


def half_power_edges(inductance_h=INDUCTANCE_H, capacitance=C, z0=Z0):
    """Return the edges in Hz of the interval with more than half-power transmission."""
    return half_power_frequencies(inductance_h, capacitance, 2 * positive(z0, "Reference impedance (ohms)"))
