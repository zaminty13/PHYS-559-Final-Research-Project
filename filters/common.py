"""Shared LC calculations and element setup, with SI units throughout."""

import numpy as np
from scipy.constants import e, h


Z0 = 50.0
C = 1e-12
PHI0 = h / (2 * e)  # Magnetic flux quantum, Wb.


def positive(values, name):
    """Return real positive SI values. These lumped-element routines use positive probe frequencies."""
    values = np.asarray(values)
    if np.iscomplexobj(values) or not values.size or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"{name} must contain finite positive real values")
    return values


def inductance(f0_hz, capacitance=C):
    """Calculate the inductance in H for a resonance in Hz and capacitance in F."""
    f0_hz = positive(f0_hz, "Resonance frequency (Hz)")
    capacitance = positive(capacitance, "Capacitance (F)")
    return 1 / ((2 * np.pi * f0_hz) ** 2 * capacitance)


def series_impedance(freq_hz, inductance_h, capacitance=C):
    """Return the series LC impedance in ohms at positive frequencies in Hz.

    Factoring the reactance around the LC frequency lets us evaluate the
    exact resonance directly, with zero impedance and no numerical floor.
    """
    f = np.atleast_1d(positive(freq_hz, "Probe frequency (Hz)"))
    inductance_h = positive(inductance_h, "Inductance (H)")
    capacitance = positive(capacitance, "Capacitance (F)")
    f0 = 1 / (2 * np.pi * np.sqrt(inductance_h * capacitance))
    return 2j * np.pi * inductance_h * (f - f0) * (f + f0) / f


def half_power_frequencies(inductance_h, capacitance, abs_reactance_ohm):
    """Return the two positive frequencies in Hz for a given reactance magnitude."""
    # Solve omega*L - 1/(omega*C) = +/-abs_reactance_ohm. The difference
    # of the positive roots is abs_reactance_ohm/L and their product is omega0².
    inductance_h = positive(inductance_h, "Inductance (H)")
    capacitance = positive(capacitance, "Capacitance (F)")
    if not np.all(np.isfinite(abs_reactance_ohm)) or np.any(np.asarray(abs_reactance_ohm) < 0):
        raise ValueError("Reactance magnitude must be finite and nonnegative")
    omega0 = 1 / np.sqrt(inductance_h * capacitance)
    half_width = abs_reactance_ohm / (2 * inductance_h)
    omega_high = np.hypot(omega0, half_width) + half_width
    omega_low = omega0**2 / omega_high
    return omega_low / (2 * np.pi), omega_high / (2 * np.pi)


def lc_elements(freq_hz, inductance_h, capacitance=C, z0=Z0):
    """Create two reference ports and ideal L and C elements using SI inputs."""
    import skrf as rf
    from skrf.circuit import Circuit

    frequency = rf.Frequency.from_f(np.atleast_1d(positive(freq_hz, "Probe frequency (Hz)")), unit="Hz")
    positive(inductance_h, "Inductance (H)")
    positive(capacitance, "Capacitance (F)")
    positive(z0, "Reference impedance (ohms)")
    medium = rf.media.DefinedGammaZ0(frequency, z0=z0)
    port1 = Circuit.Port(frequency, "port1", z0=z0)
    port2 = Circuit.Port(frequency, "port2", z0=z0)
    coil = medium.inductor(inductance_h, name="L")
    cap = medium.capacitor(capacitance, name="C")
    return frequency, port1, port2, coil, cap
