"""Shunt branch from the tee to ground: series C, optional L, CPW, SQUID.

Use exp(+iωt), 50 Ω ports and one-way CPW delay. LJ and Cp share a voltage
at the line end (Johansson et al., arXiv:1007.1058, Sec. II).
"""
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from scipy.constants import e, h
from scipy.optimize import brentq

from filters.common import PHI0, READOUT_BAND_HZ, Z0, inductance
from filters.lc import FIXED_L, squid_inductance
from shared_control.tracking import FluxMap, trials

PHI_REDUCED = PHI0 / (2 * np.pi)


def _omega(frequency_hz):
    """The series capacitor blocks the shunt at DC."""
    frequency = np.asarray(frequency_hz, dtype=float)
    if not np.all(np.isfinite(frequency) & (frequency >= 0)):
        raise ValueError("Frequency must be finite and nonnegative in Hz")
    return 2 * np.pi * frequency


@dataclass(frozen=True)
class Branch:
    """Set parallel_f to zero to drop the RF shunt capacitance."""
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
        """Either flux sign gives the same LJ for a symmetric SQUID."""
        return self.lj0_h * (squid_inductance(np.abs(flux)) / FIXED_L)

    def _line_angle(self, omega, lj):
        """Keep the phase continuous through the plasma resonance."""
        load_angle = np.arctan2(omega * lj / self.line_ohm, 1 - omega**2 * lj * self.parallel_f)
        return omega * self.delay_s + load_angle

    def _series_angle(self, omega):
        """Phase needed to cancel the series C and L."""
        return np.arctan2(1 - omega**2 * self.coupling_f * self.series_h,
                          omega * self.coupling_f * self.line_ohm)

    def _wave_terms(self, frequency_hz, flux):
        """Normalize the tee currents to 1 A in the Josephson arm."""
        omega = _omega(frequency_hz)
        lj = self.junction_h(flux)
        theta = omega * self.delay_s
        a = omega * lj
        b = 1 - omega**2 * lj * self.parallel_f
        # Keep i*N/D as a pair so an open circuit stays well behaved.
        cosine, sine = np.cos(theta), np.sin(theta)
        n = a * cosine + self.line_ohm * b * sine
        d = b * cosine - a * sine / self.line_ohm
        wc = omega * self.coupling_f
        branch_num = wc * n + (omega * wc * self.series_h - 1) * d
        shunt_term = Z0 * wc * d
        through_term = 2j * branch_num
        return shunt_term, through_term, wc

    def scattering(self, frequency_hz, flux):
        """Get S11 and S21, including at impedance poles."""
        shunt_term, through_term, _ = self._wave_terms(frequency_hz, flux)
        denom = shunt_term + through_term
        return -shunt_term / denom, through_term / denom

    def junction_current_per_volt(self, frequency_hz, flux):
        """Junction current per incident volt (A/V), other port matched."""
        shunt, through, wc = self._wave_terms(frequency_hz, flux)
        return 2 * wc / (shunt + through)

    def fundamental_hz(self, flux):
        """Find the first transmission zero in Hz."""
        lj = float(self.junction_h(flux))

        def residual(frequency_hz):
            omega = 2 * np.pi * frequency_hz
            return self._line_angle(omega, lj) - self._series_angle(omega)

        # The phase is monotone. Delay, Ls and Cp can only lower the LC zero.
        bare_hz = 1 / (2 * np.pi * np.sqrt(lj * self.coupling_f))
        return brentq(residual, 0.0, 2 * bare_hz, xtol=1e-5)

    def match_zero_flux(self, frequency_hz):
        """Change LJ0 to hit the requested peak frequency."""
        omega = float(_omega(frequency_hz))
        if omega == 0:
            raise ValueError("The reference peak must be positive")
        angle = self._series_angle(omega) - omega * self.delay_s
        if angle <= 0:
            raise ValueError("This fundamental is unreachable even with a shorted termination")
        lj = 1 / (omega**2 * self.parallel_f + omega / (self.line_ohm * np.tan(angle)))
        return replace(self, lj0_h=lj)

    def band_power(self, low_hz, high_hz, flux):
        """Get the through-power range at each bias.

        Between poles the reactance increases. Check both edges and use the
        unwrapped phases to catch any interior short (T=0) or open (T=1).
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
    """Keep the effective charging capacitance separate from the RF shunt Cp.

    Leave unknown capacitances unset. The thresholds are design checks.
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


@cache
def reference_design():
    """Use the 5 GHz LC value-and-slope match."""
    case = next(case for case in trials() if case.label == "E-local5")
    return Branch(case.c, inductance(case.peak, case.c)), FluxMap(case.ratio, case.offset), case.peak


def designs(ideal, peak, end_flux):
    """Compare the coil and CPW with the same low-frequency inductance."""
    line = replace(ideal, delay_s=2e-12)
    matched = line.match_zero_flux(peak)
    regime = junction_regime(matched.junction_h(end_flux), probe_hz=READOUT_BAND_HZ[1])
    return {
        "ideal": ideal,
        "series_coil": replace(ideal, series_h=line.line_ohm * line.delay_s),
        "cpw_fixed": line,
        "cpw_peak_matched": matched,
        "cpw_ej_minus_1pct": replace(matched, lj0_h=matched.lj0_h / 0.99),
        "cpw_ej_plus_1pct": replace(matched, lj0_h=matched.lj0_h / 1.01),
        "cpw_terminal_cap": replace(matched, parallel_f=regime["max_parallel_f_for_10pct_admittance"]),
    }
