"""Lossless tee shunt: series capacitor, optional coil, CPW, grounded SQUID.

The CPW has one-way delay tau and characteristic impedance Zc. Both external
feedline ports have Z0 = 50 ohms. Currents point from the tee towards ground.
Phasors use exp(+i omega t). See docs/squid_terminated_cpw.md for the boundary.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import e, h
from scipy.optimize import brentq

from filters.common import Z0
from filters.tunable_notch.squid import FIXED_L, PHI0, squid_inductance

PHI_REDUCED = PHI0 / (2 * np.pi)


def _omega(frequency_hz):
    """Accept DC for the AC-blocked through line and use angular units internally."""
    frequency = np.asarray(frequency_hz, dtype=float)
    if not np.all(np.isfinite(frequency) & (frequency >= 0)):
        raise ValueError("Frequency must be finite and nonnegative in Hz")
    return 2 * np.pi * frequency


@dataclass(frozen=True)
class Branch:
    """One physical filter. A zero parallel capacitance omits that RF element."""
    coupling_f: float
    lj0_h: float
    delay_s: float = 0.0
    line_ohm: float = 50.0
    series_h: float = 0.0
    parallel_f: float = 0.0

    def __post_init__(self):
        if not np.isfinite(tuple(vars(self).values())).all():
            raise ValueError("All branch parameters must be finite")
        if min(self.coupling_f, self.lj0_h, self.line_ohm) <= 0:
            raise ValueError("Require positive coupling C, zero-flux LJ and CPW impedance")
        if min(self.delay_s, self.series_h, self.parallel_f) < 0:
            raise ValueError("Delay, series inductance and terminal capacitance must be nonnegative")

    def junction_h(self, flux):
        """Reuse the legacy symmetric SQUID law on either sign of its usable lobe."""
        return self.lj0_h * (squid_inductance(np.abs(flux)) / FIXED_L)

    def _line_angle(self, omega, lj):
        """Continuous angle of the input reactance, including terminal plasma crossing."""
        load_angle = np.arctan2(omega * lj / self.line_ohm, 1 - omega**2 * lj * self.parallel_f)
        return omega * self.delay_s + load_angle

    def _series_angle(self, omega):
        """Input reactance angle needed to cancel the series capacitor and coil."""
        return np.arctan2(1 - omega**2 * self.coupling_f * self.series_h,
                          omega * self.coupling_f * self.line_ohm)

    def _wave_terms(self, frequency_hz, flux):
        """Form the two terms in matched-port KCL per ampere in the Josephson arm."""
        omega = _omega(frequency_hz)
        lj = self.junction_h(flux)
        theta = omega * self.delay_s
        a = omega * lj
        b = 1 - omega**2 * lj * self.parallel_f
        # Input impedance i*N/D from the lossless transfer matrix. Keep the
        # pair undivided, even when the load or transformed branch is open.
        cosine, sine = np.cos(theta), np.sin(theta)
        n = a * cosine + self.line_ohm * b * sine
        d = b * cosine - a * sine / self.line_ohm
        wc = omega * self.coupling_f
        branch_num = wc * n + (omega * wc * self.series_h - 1) * d
        shunt_term = Z0 * wc * d
        through_term = 2j * branch_num
        return shunt_term, through_term, wc

    def scattering(self, frequency_hz, flux):
        """Return complex S11 and S21, including at line and junction impedance poles."""
        shunt_term, through_term, _ = self._wave_terms(frequency_hz, flux)
        denom = shunt_term + through_term
        return -shunt_term / denom, through_term / denom

    def junction_current_per_volt(self, frequency_hz, flux):
        """Total inductive-arm current per incident voltage wave in A/V (one driven port)."""
        shunt, through, wc = self._wave_terms(frequency_hz, flux)
        return 2 * wc / (shunt + through)

    def fundamental_hz(self, flux):
        """Find the first positive transmission zero for one static bias."""
        lj = float(self.junction_h(flux))

        def residual(frequency_hz):
            omega = 2 * np.pi * frequency_hz
            return self._line_angle(omega, lj) - self._series_angle(omega)

        # Positive delay, Ls and Cp each lower the first zero relative to bare LC.
        # The phase difference increases through zero and has no tangent poles.
        bare_hz = 1 / (2 * np.pi * np.sqrt(lj * self.coupling_f))
        return brentq(residual, 0.0, 2 * bare_hz, xtol=1e-5)

    def match_zero_flux(self, frequency_hz):
        """Choose only the junction sum to place the fundamental at the stated peak."""
        omega = float(_omega(frequency_hz))
        if omega == 0:
            raise ValueError("The reference peak must be positive")
        angle = self._series_angle(omega) - omega * self.delay_s
        if angle <= 0:
            raise ValueError("This fundamental is unreachable even with a shorted termination")
        lj = 1 / (omega**2 * self.parallel_f + omega / (self.line_ohm * np.tan(angle)))
        return replace(self, lj0_h=lj)

    def band_power(self, low_hz, high_hz, flux):
        """Exact min and max T in a closed frequency band at each supplied bias.

        Reactance increases between poles. Transmission minima occur at a
        branch short or a band edge, maxima at a branch open or a band edge.
        Monotone unwrapped angles count all interior shorts and opens.
        """
        low, high = _omega(low_hz), _omega(high_hz)
        if np.any(low > high):
            raise ValueError("Band edges must be ordered")
        lj = self.junction_h(flux)
        psi_low, psi_high = self._line_angle(low, lj), self._line_angle(high, lj)
        phase_low = psi_low - self._series_angle(low)
        phase_high = psi_high - self._series_angle(high)
        has_short = np.ceil(phase_low / np.pi) <= np.floor(phase_high / np.pi)
        has_open = np.ceil(psi_low / np.pi - 0.5) <= np.floor(psi_high / np.pi - 0.5)
        left = np.abs(self.scattering(low_hz, flux)[1])**2
        right = np.abs(self.scattering(high_hz, flux)[1])**2
        return (np.where(has_short, 0.0, np.minimum(left, right)),
                np.where(has_open | (low == 0), 1.0, np.maximum(left, right)))


def junction_regime(lj_h, *, probe_hz, charging_f=None, parallel_f=None):
    """One common-phase coordinate at one bias. Unknown capacitances stay unknown.

    charging_f is an effective capacitance obtained after reducing the actual
    circuit. parallel_f is the capacitance directly loading LJ at RF. Different
    data are needed to identify them. The example thresholds below are screens.
    """
    if not np.isfinite(lj_h) or lj_h <= 0 or not np.isfinite(probe_hz) or probe_hz <= 0:
        raise ValueError("Require positive finite LJ in H and probe frequency in Hz")
    for value in (charging_f, parallel_f):
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError("A supplied physical capacitance must be positive and finite")
    omega = 2 * np.pi * probe_hz
    ej = PHI_REDUCED**2 / lj_h
    ec = None if charging_f is None else e**2 / (2 * charging_f)
    unit_ratio_cap = e**2 / (2 * ej)
    return dict(
        effective_critical_current_a=PHI_REDUCED / lj_h, ej_over_h_hz=ej / h,
        charging_f=charging_f, ec_over_h_hz=None if ec is None else ec / h,
        ej_over_ec=None if ec is None else ej / ec,
        ratio_per_ff=1e-15 / unit_ratio_cap,
        min_charging_f_for_ratio_10=10 * unit_ratio_cap,
        min_charging_f_for_ratio_50=50 * unit_ratio_cap,
        parallel_f=parallel_f,
        local_plasma_hz=None if parallel_f is None else 1 / (2 * np.pi * np.sqrt(lj_h * parallel_f)),
        admittance_ratio=None if parallel_f is None else omega**2 * lj_h * parallel_f,
        max_parallel_f_for_10pct_admittance=0.1 / (omega**2 * lj_h),
    )
