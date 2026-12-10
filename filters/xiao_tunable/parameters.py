"""Published nominal values, with assumptions separated from their sources.

See docs/xiao_model_audit.md. S references mean the arXiv v2 supplement;
the final published main article was checked, but its supplement was gated.
"""

from dataclasses import dataclass
import numpy as np
from filters.common import PHI0

REPORTED_FILTER_RANGE_HZ = (6.02e9, 7.06e9)  # Main Fig. 1(c), Table S2.
REPORTED_LINEWIDTH_RANGE_HZ = (.2e6, 11.5e6)  # Supplement III, p.6.
DISPERSIVE_SPLITTING_RAD_S = 2*np.pi*1.4e6  # Q6, Table S1: 2chi.


def positive_scalar(value, name, allow_zero=False):
    """Reject nonfinite or unphysical scalar parameters before a calculation."""
    if not np.isscalar(value) or not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} scalar")


@dataclass(frozen=True)
class FilterParameters:
    """Keep Table S2 values in SI, including the stated per-meter interpretation.

    The table calls Lu and Cu per-unit-length quantities but omits the length
    denominator. This choice sets physical length; Zline and total inductance
    inferred from f0 are independent of a common length-unit convention.
    """

    bare_frequency_hz: float = 9.3e9
    junction_1_current_a: float = .085e-6
    junction_2_current_a: float = .315e-6
    inductance_per_m: float = 464e-9
    capacitance_per_m: float = 203e-12
    input_capacitance_f: float = 15.7e-15
    output_capacitance_f: float = 106.5e-15
    anharmonicity_magnitude_rad_s: float = 2*np.pi*4.47e6

    def __post_init__(self):
        """Make sure all stored circuit quantities are positive and finite."""
        for name, value in vars(self).items():
            positive_scalar(value, name)

    @property
    def line_impedance_ohm(self):
        """Calculate the line impedance from supplement section I."""
        return np.sqrt(self.inductance_per_m / self.capacitance_per_m)

    @property
    def length_m(self):
        """Infer the bare half-wave length from the reported 9.3 GHz frequency."""
        return 1/(2*self.bare_frequency_hz*np.sqrt(self.inductance_per_m*self.capacitance_per_m))

    @property
    def total_line_inductance_h(self):
        """Return Lu times length, the inductance entering Eq. S6."""
        return self.line_impedance_ohm / (2*self.bare_frequency_hz)


@dataclass(frozen=True)
class ReadoutParameters:
    """Describe one Q6-like readout and its nominal linear filter environment.

    fr is from Table S1; g is approximate from supplement III; kappa_f is
    Table S2's nominal value. Holding these rates constant and setting intrinsic
    readout decay to zero are explicit modeling assumptions, not measured laws.
    """

    readout_hz: float = 6.45e9
    coupling_rad_s: float = 2*np.pi*20e6
    filter_decay_rad_s: float = 2*np.pi*150e6
    readout_decay_rad_s: float = 0.0

    def __post_init__(self):
        """Allow uncoupled or lossless limits while keeping the filter bath positive."""
        positive_scalar(self.readout_hz, "readout_hz")
        positive_scalar(self.filter_decay_rad_s, "filter_decay_rad_s")
        positive_scalar(self.coupling_rad_s, "coupling_rad_s", allow_zero=True)
        positive_scalar(self.readout_decay_rad_s, "readout_decay_rad_s", allow_zero=True)
