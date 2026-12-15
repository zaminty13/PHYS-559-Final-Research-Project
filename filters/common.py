"""SI values and matched two-port checks shared by the filter models."""
import numpy as np
from scipy.constants import e, h

from filters.reporting import magnitude_db


Z0 = 50.0
C = 1e-12
PHI0 = h / (2 * e)  # Magnetic flux quantum, Wb.
CANDIDATE_BAND_HZ = (4.5e9, 5.5e9)
READOUT_BAND_HZ = (6.9e9, 7.1e9)
READOUT_HZ = 7e9
MIN_READOUT_POWER = 0.90
MISMATCH_HZ = 10e6


def positive(values, name):
    values = np.asarray(values)
    if np.iscomplexobj(values) or not values.size or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"{name} must contain finite positive real values")
    return values


def inductance(f0_hz, capacitance=C):
    """Get L in H from a resonance in Hz and a capacitance in F."""
    f0_hz = positive(f0_hz, "Resonance frequency (Hz)")
    capacitance = positive(capacitance, "Capacitance (F)")
    return 1 / ((2 * np.pi * f0_hz) ** 2 * capacitance)


def series_impedance(freq_hz, inductance_h, capacitance=C):
    """Factor the reactance so it vanishes exactly at resonance."""
    f = np.atleast_1d(positive(freq_hz, "Probe frequency (Hz)"))
    inductance_h = positive(inductance_h, "Inductance (H)")
    capacitance = positive(capacitance, "Capacitance (F)")
    f0 = 1 / (2 * np.pi * np.sqrt(inductance_h * capacitance))
    return 2j * np.pi * inductance_h * (f - f0) * (f + f0) / f


def half_power_frequencies(inductance_h, capacitance, abs_reactance_ohm):
    """Solve |X| = abs_reactance_ohm for the two positive frequencies (Hz)."""
    inductance_h = positive(inductance_h, "Inductance (H)")
    capacitance = positive(capacitance, "Capacitance (F)")
    if not np.all(np.isfinite(abs_reactance_ohm)) or np.any(np.asarray(abs_reactance_ohm) < 0):
        raise ValueError("Reactance magnitude must be finite and nonnegative")
    omega0 = 1 / np.sqrt(inductance_h * capacitance)
    half_width = abs_reactance_ohm / (2 * inductance_h)
    omega_high = np.hypot(omega0, half_width) + half_width
    # The roots multiply to omega0**2. Avoid subtracting two close numbers.
    omega_low = omega0**2 / omega_high
    return omega_low / (2 * np.pi), omega_high / (2 * np.pi)


def lc_elements(freq_hz, inductance_h, capacitance=C, z0=Z0):
    """Build the two ports, coil and capacitor for scikit-rf."""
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


def evaluate_requirement(evaluate):
    """Check a held bias on 1 MHz qubit and 0.5 MHz readout grids."""
    candidates = np.linspace(*CANDIDATE_BAND_HZ, 1001)
    guard = np.linspace(*READOUT_BAND_HZ, 401)
    through = evaluate(np.concatenate((candidates, guard))).s[:, 1, 0]
    rejection = -magnitude_db(through[:candidates.size])
    guard_s21 = through[candidates.size:]
    center = guard_s21[np.searchsorted(guard, READOUT_HZ)]
    floor = float(np.min(abs(guard_s21) ** 2))
    worst = int(np.argmin(rejection))
    return dict(
        readout_7ghz_power=abs(center) ** 2, readout_7ghz_db=float(magnitude_db(center)),
        min_readout_band_power=floor, min_readout_band_db=float(10 * np.log10(floor)),
        meets_readout_requirement=floor >= MIN_READOUT_POWER,
        worst_candidate_attenuation_db=float(rejection[worst]),
        worst_candidate_frequency_hz=candidates[worst], readout_requirement_power=MIN_READOUT_POWER,
        readout_band_low_hz=guard[0], readout_band_high_hz=guard[-1],
        candidate_band_low_hz=candidates[0], candidate_band_high_hz=candidates[-1],
    )
