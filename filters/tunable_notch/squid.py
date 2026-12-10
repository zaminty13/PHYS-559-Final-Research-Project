"""Small-signal symmetric DC SQUID at zero DC transport current.

The two junctions are identical, the loop inductance is negligible, and the
applied flux changes quasistatically. We linearize about the stable equilibrium
and neglect junction capacitance, stray capacitance, hysteresis, and loss.
"""

import numpy as np
from filters.benchmarks import MISMATCH_HZ, READOUT_HZ
from filters.common import PHI0, inductance
from filters.fixed_notch.model import NOTCH_HZ


FIXED_L = inductance(NOTCH_HZ)
IC0 = PHI0 / (4 * np.pi * FIXED_L)  # Critical current of each junction, A.
U_MAX = 0.45  # Leave 0.05 flux quanta between the last bias and the singularity.
REACHABILITY_TOL_HZ = 1e-3


def _flux_factor(u):
    """Return |cos(pi*u)| for dimensionless flux on the selected positive branch."""
    u = np.asarray(u, dtype=float)
    if not np.all(np.isfinite(u) & (u >= 0) & (u <= U_MAX)):
        raise ValueError(f"Normalized flux must lie between 0 and {U_MAX}, inclusive")
    return np.abs(np.cos(np.pi * u))


def effective_critical_current(u):
    """Calculate the pair's critical current in A at dimensionless flux u."""
    return 2 * IC0 * _flux_factor(u)


def squid_inductance(u):
    """Calculate the small-signal inductance in H at dimensionless flux u."""
    return PHI0 / (2 * np.pi * effective_critical_current(u))


def notch_frequency(u):
    """Predict the notch frequency in Hz from the analytical tuning law."""
    return NOTCH_HZ * np.sqrt(_flux_factor(u))


def flux_for_target(target_hz):
    """Find the dimensionless bias for a target in Hz, or None when unreachable.

    Targets within REACHABILITY_TOL_HZ of an endpoint use that endpoint's
    exact bias. This covers roundoff in the requested frequency and inverse
    cosine while keeping every returned flux inside the selected interval.
    """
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
