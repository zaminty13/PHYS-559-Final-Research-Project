"""Connected SQUID notch and numerical measurements of its frequency response."""

import numpy as np

from filters.fixed_notch.model import build_network as build_lc_network
from filters.tunable_notch.squid import MISMATCH_HZ, squid_inductance


NOTCH_TOL_HZ = 1.0


def build_network(freq_hz, u):
    """Build the notch at dimensionless flux u and evaluation frequencies in Hz."""
    return build_lc_network(freq_hz, squid_inductance(u))


def _network_power(freq_hz, inductance_h):
    """Calculate transmitted power fractions for frequencies in Hz and inductance in H."""
    s21 = build_lc_network(freq_hz, inductance_h).s[:, 1, 0]
    return np.abs(s21) ** 2


def network_features(inductance_h, points=8193, *, notch_tol_hz=NOTCH_TOL_HZ):
    """Measure the notch and half-power crossings in Hz for an inductance in H.

    The diagnostic grid sets the crossing resolution. A separate search
    refines the notch until its frequency spacing reaches notch_tol_hz.
    """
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
    """Measure attenuation in dB at -10 MHz and +10 MHz from a center in Hz."""
    # Hold the same inductance at both frequencies so the bias stays fixed.
    probes = [center_hz - MISMATCH_HZ, center_hz + MISMATCH_HZ]
    minus_db, plus_db = -10 * np.log10(_network_power(probes, inductance_h))
    return minus_db, plus_db
