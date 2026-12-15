"""Series LC, shunt LC and a symmetric SQUID in place of the shunt coil.

Use Hz, H, F and ohms. The small-signal SQUID has no loop inductance,
stray capacitance, hysteresis or loss. Flux u is in units of Phi0.
"""
import numpy as np
from skrf.circuit import Circuit

from filters.common import (
    C, MISMATCH_HZ, PHI0, READOUT_HZ, Z0, half_power_frequencies, inductance,
    lc_elements, positive, series_impedance,
)


NOTCH_HZ = 5e9
BANDPASS_HZ = READOUT_HZ
BANDPASS_L = inductance(BANDPASS_HZ)
FIXED_L = inductance(NOTCH_HZ)
IC0 = PHI0 / (4 * np.pi * FIXED_L)  # Critical current of each junction, A.
U_MAX = 0.45  # Stay clear of the half-flux singularity.
REACHABILITY_TOL_HZ = 1e-3
NOTCH_TOL_HZ = 1.0


def shunt_network(freq_hz, inductance_h=FIXED_L, capacitance=C, z0=Z0):
    """Ground the series LC at the tee."""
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


def shunt_analytical(freq_hz, inductance_h=FIXED_L, capacitance=C, z0=Z0):
    """Use Z for the shunt so S11 and S21 stay finite at the short."""
    positive(z0, "Reference impedance (ohms)")
    impedance = series_impedance(freq_hz, inductance_h, capacitance)
    denominator = 2 * impedance + z0
    return -z0 / denominator, 2 * impedance / denominator


def shunt_edges(inductance_h=FIXED_L, capacitance=C, z0=Z0):
    """Half-power edges of the notch, in Hz."""
    # Width = Z0/(4*pi*L). For fn=5.5 GHz and 90% power at 6.9 GHz, C <= 176.496 fF.
    return half_power_frequencies(inductance_h, capacitance, positive(z0, "Reference impedance (ohms)") / 2)


def series_network(freq_hz, inductance_h=BANDPASS_L, capacitance=C, z0=Z0):
    """Put the series LC in the signal path."""
    _, port1, port2, coil, cap = lc_elements(
        freq_hz, inductance_h, capacitance, z0,
    )
    nodes = [
        [(port1, 0), (coil, 0)],
        [(coil, 1), (cap, 0)],
        [(cap, 1), (port2, 0)],
    ]
    return Circuit(nodes, name="bandpass").network


def series_analytical(freq_hz, inductance_h=BANDPASS_L, capacitance=C, z0=Z0):
    """Get S11 and S21 from the series impedance."""
    positive(z0, "Reference impedance (ohms)")
    impedance = series_impedance(freq_hz, inductance_h, capacitance)
    denominator = 2 * z0 + impedance
    return impedance / denominator, 2 * z0 / denominator


def series_edges(inductance_h=BANDPASS_L, capacitance=C, z0=Z0):
    """Half-power edges of the passband, in Hz."""
    return half_power_frequencies(inductance_h, capacitance, 2 * positive(z0, "Reference impedance (ohms)"))


def _flux_factor(u):
    u = np.asarray(u, dtype=float)
    if not np.all(np.isfinite(u) & (u >= 0) & (u <= U_MAX)):
        raise ValueError(f"Normalized flux must lie between 0 and {U_MAX}, inclusive")
    return np.abs(np.cos(np.pi * u))


def effective_critical_current(u):
    """Critical current of the junction pair in A."""
    return 2 * IC0 * _flux_factor(u)


def squid_inductance(u):
    """Small-signal inductance at zero transport current."""
    return PHI0 / (2 * np.pi * effective_critical_current(u))


def notch_frequency(u):
    """Predict the notch from the SQUID tuning law."""
    return NOTCH_HZ * np.sqrt(_flux_factor(u))


def flux_for_target(target_hz):
    """Get the bias for a target in Hz, or None outside the tuning range."""
    if not np.isfinite(target_hz):
        raise ValueError("Target frequency must be finite")
    lowest_hz = notch_frequency(U_MAX)
    if target_hz <= 0:
        return None
    if target_hz < lowest_hz - REACHABILITY_TOL_HZ or target_hz > NOTCH_HZ + REACHABILITY_TOL_HZ:
        return None
    if target_hz <= lowest_hz + REACHABILITY_TOL_HZ:
        return U_MAX
    if target_hz >= NOTCH_HZ - REACHABILITY_TOL_HZ:
        return 0.0
    flux = float(np.arccos((target_hz / NOTCH_HZ) ** 2) / np.pi)
    if not 0 <= flux <= U_MAX:
        raise ValueError("The inferred flux lies outside the selected interval")
    return flux


def tunable_network(freq_hz, u):
    return shunt_network(freq_hz, squid_inductance(u))


def _network_power(freq_hz, inductance_h):
    s21 = shunt_network(freq_hz, inductance_h).s[:, 1, 0]
    return np.abs(s21) ** 2


def network_features(inductance_h, points=8193, *, notch_tol_hz=NOTCH_TOL_HZ):
    """Find the notch and half-power crossings (Hz) from the network."""
    # Leave enough floating-point spacing for each 65-point refinement grid.
    minimum_tolerance_hz = 64 * np.spacing(9e9)
    if not np.isfinite(notch_tol_hz) or notch_tol_hz < minimum_tolerance_hz:
        raise ValueError(f"Notch tolerance must be finite and at least {minimum_tolerance_hz:g} Hz")
    # The 1–9 GHz grid brackets both crossings throughout the allowed flux range.
    freq = np.linspace(1e9, 9e9, points)
    power = _network_power(freq, inductance_h)
    below_half = power < 0.5
    left = np.flatnonzero(np.diff(below_half))
    if len(left) != 2:
        raise ValueError("The diagnostic grid must resolve both half-power crossings")
    fraction = (0.5 - power[left]) / (power[left + 1] - power[left])
    low_hz, high_hz = freq[left] + fraction * (freq[left + 1] - freq[left])

    # Zoom around the measured minimum without seeding it with the tuning law.
    index = np.argmin(power)
    while freq[1] - freq[0] > notch_tol_hz:
        freq = np.linspace(freq[index - 1], freq[index + 1], 65)
        index = np.argmin(_network_power(freq, inductance_h))
    return freq[index], low_hz, high_hz


def mismatch_attenuation(inductance_h, center_hz):
    """Hold the bias fixed for both 10 MHz offsets."""
    probes = [center_hz - MISMATCH_HZ, center_hz + MISMATCH_HZ]
    minus_db, plus_db = -10 * np.log10(_network_power(probes, inductance_h))
    return minus_db, plus_db
