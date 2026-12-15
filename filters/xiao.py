"""Xiao et al., arXiv:2507.06988v2, Supplement II–III, Tables S1–S2.

Q6-like open half-wave filter with a midpoint SQUID. S6 gives 6.182–7.123 GHz
vs. the reported 6.02–7.06 GHz. Loading and bias-dependent coupling aren't
calibrated. Check S10 against two damped modes. No qubit, Kerr drive or reset."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from filters.common import PHI0


REPORTED_FILTER_RANGE_HZ = (6.02e9, 7.06e9)  # Main Fig. 1(c), Table S2.
REPORTED_LINEWIDTH_RANGE_HZ = (.2e6, 11.5e6)  # Supplement III, p.6.
DISPERSIVE_SPLITTING_RAD_S = 2*np.pi*1.4e6  # Q6, Table S1: 2chi.


def positive_scalar(value, name, allow_zero=False):
    if not np.isscalar(value) or not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} scalar")


@dataclass(frozen=True)
class FilterParameters:
    """Table S2 in SI. Assume Lu and Cu are per meter.

    The omitted length unit affects physical length but cancels out of
    the impedance and total inductance inferred from f0."""

    bare_frequency_hz: float = 9.3e9
    junction_1_current_a: float = .085e-6
    junction_2_current_a: float = .315e-6
    inductance_per_m: float = 464e-9
    capacitance_per_m: float = 203e-12
    input_capacitance_f: float = 15.7e-15
    output_capacitance_f: float = 106.5e-15
    anharmonicity_magnitude_rad_s: float = 2*np.pi*4.47e6

    def __post_init__(self):
        for name, value in vars(self).items():
            positive_scalar(value, name)

    @property
    def line_impedance_ohm(self):
        return np.sqrt(self.inductance_per_m / self.capacitance_per_m)

    @property
    def length_m(self):
        """Bare half-wave length at 9.3 GHz."""
        return 1/(2*self.bare_frequency_hz*np.sqrt(self.inductance_per_m*self.capacitance_per_m))

    @property
    def total_line_inductance_h(self):
        """Lu times length in Eq. S6."""
        return self.line_impedance_ohm / (2*self.bare_frequency_hz)


@dataclass(frozen=True)
class ReadoutParameters:
    """Use fr from Table S1, approximate g from Sec. III and κf from Table S2.

    Assume fixed rates and zero intrinsic readout loss by default."""

    readout_hz: float = 6.45e9
    coupling_rad_s: float = 2*np.pi*20e6
    filter_decay_rad_s: float = 2*np.pi*150e6
    readout_decay_rad_s: float = 0.0

    def __post_init__(self):
        positive_scalar(self.readout_hz, "readout_hz")
        positive_scalar(self.filter_decay_rad_s, "filter_decay_rad_s")
        positive_scalar(self.coupling_rad_s, "coupling_rad_s", allow_zero=True)
        positive_scalar(self.readout_decay_rad_s, "readout_decay_rad_s", allow_zero=True)


def _finite_array(values, name, positive=False):
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)) or (positive and np.any(array <= 0)):
        raise ValueError(f"{name} must contain finite {'positive ' if positive else ''}values")
    return array


def effective_critical_current(flux_phi0, parameters=FilterParameters()):
    """Asymmetric SQUID critical current from S9."""
    flux = _finite_array(flux_phi0, "flux_phi0")
    phase = np.pi*np.remainder(flux, 1.0)
    i1, i2 = parameters.junction_1_current_a, parameters.junction_2_current_a
    return np.sqrt((i1-i2)**2 + 4*i1*i2*np.cos(phase)**2)


def squid_inductance(flux_phi0, parameters=FilterParameters()):
    """Small-signal inductance at zero current, S9."""
    return _inductance_from_current(effective_critical_current(flux_phi0, parameters), parameters)


def _inductance_from_current(current, parameters):
    scale = parameters.junction_1_current_a + parameters.junction_2_current_a
    if np.any(current <= 32*np.finfo(float).eps*scale):
        raise ValueError("The selected SQUID bias has vanishing restoring curvature")
    return PHI0/(2*np.pi*current)


def boundary_ratio(inductance_ratio, xtol=1e-13):
    """Solve S6 on the fundamental branch 0 < r ≤ 1.

    Multiply by sin(πr/2) to cancel the cotangent singularity."""
    values = _finite_array(inductance_ratio, "inductance_ratio")
    if np.any(values < 0):
        raise ValueError("inductance_ratio must be nonnegative")
    positive_scalar(xtol, "xtol")

    def solve(value):
        # r ≈ 1 − value. Below machine precision cos(π/2) can spoil the bracket.
        if 1.0 - value == 1.0:
            return 1.0
        return brentq(lambda r: np.cos(np.pi*r/2)-np.pi*value*r*np.sin(np.pi*r/2)/2,
                      0, 1, xtol=xtol)

    return np.array([solve(v) for v in values.flat]).reshape(values.shape)


def filter_frequency(flux_phi0, parameters=FilterParameters(), approximation=False):
    """Isolated filter frequency in Hz, from S6 or the S8 approximation."""
    ratio = squid_inductance(flux_phi0, parameters)/parameters.total_line_inductance_h
    root = 1/(1+ratio) if approximation else boundary_ratio(ratio)
    return parameters.bare_frequency_hz*root


def tuning_curve(flux_phi0, parameters=FilterParameters()):
    """Evaluate S6, S8 and the implicit flux slope together."""
    flux = np.asarray(flux_phi0, dtype=float)
    current = effective_critical_current(flux, parameters)
    inductance = _inductance_from_current(current, parameters)
    ratio = inductance / parameters.total_line_inductance_h
    root = boundary_ratio(ratio)
    derivative = (PHI0*parameters.junction_1_current_a*parameters.junction_2_current_a
                  *np.sin(2*np.pi*np.remainder(flux, 1.0))/current**3)
    dr_dratio = -root/(1/np.sin(np.pi*root/2)**2 + ratio)
    slope = parameters.bare_frequency_hz * dr_dratio * derivative / parameters.total_line_inductance_h
    exact = parameters.bare_frequency_hz * root
    approximate = parameters.bare_frequency_hz * (1 / (1 + ratio))
    return dict(effective_critical_current_a=current, squid_inductance_h=inductance,
                exact_s6_frequency_hz=exact, approximate_s8_frequency_hz=approximate,
                exact_minus_approximate_hz=exact - approximate,
                frequency_sensitivity_hz_per_phi0=slope)


def flux_sensitivity(flux_phi0, parameters=FilterParameters()):
    """S6 slope in Hz per flux quantum."""
    return tuning_curve(flux_phi0, parameters)["frequency_sensitivity_hz_per_phi0"]


def flux_for_frequency(target_hz, parameters=FilterParameters()):
    """Invert S6/S9 on 0–0.5 Φ₀. Return None if unreachable.

    For equal junctions the half-flux frequency tends to zero. Invert
    analytically to avoid evaluating the singular inductance there."""
    positive_scalar(target_hz, "target_hz")
    high = float(filter_frequency(0, parameters))
    symmetric = parameters.junction_1_current_a == parameters.junction_2_current_a
    low = 0.0 if symmetric else float(filter_frequency(.5, parameters))
    if target_hz < low or target_hz > high:
        return None
    if target_hz == high:
        return 0.0
    if target_hz == low:
        return .5
    ratio = target_hz/parameters.bare_frequency_hz
    inductance = parameters.total_line_inductance_h*2/(np.pi*ratio*np.tan(np.pi*ratio/2))
    current = PHI0/(2*np.pi*inductance)
    i1, i2 = parameters.junction_1_current_a, parameters.junction_2_current_a
    cosine_squared = (current**2-(i1-i2)**2)/(4*i1*i2)
    return float(np.arccos(np.sqrt(np.clip(cosine_squared, 0, 1)))/np.pi)


def effective_linewidth(filter_hz, parameters=ReadoutParameters()):
    """Induced energy linewidth in rad/s, S10."""
    frequency = _finite_array(filter_hz, "filter_hz", positive=True)
    detuning = 2*np.pi*(frequency-parameters.readout_hz)
    kappa = parameters.filter_decay_rad_s
    return parameters.coupling_rad_s**2*kappa/(detuning**2+(kappa/2)**2)


def linewidth_target_frequencies(target_rad_s, parameters=ReadoutParameters()):
    """Positive filter frequencies that give the requested S10 linewidth."""
    positive_scalar(target_rad_s, "target_rad_s")
    maximum = 4*parameters.coupling_rad_s**2/parameters.filter_decay_rad_s
    if target_rad_s > maximum:
        return np.array([])
    offset = parameters.filter_decay_rad_s*np.sqrt(maximum/target_rad_s-1)/(4*np.pi)
    frequencies = np.unique([parameters.readout_hz-offset, parameters.readout_hz+offset])
    return frequencies[frequencies > 0]


def closed_matrix(filter_hz, parameters=ReadoutParameters()):
    """Two linear modes in the readout frame, for an independent check of S10."""
    frequency = _finite_array(filter_hz, "filter_hz", positive=True)
    matrix = np.zeros(frequency.shape+(2,2))
    matrix[...,1,1] = 2*np.pi*(frequency-parameters.readout_hz)
    matrix[...,0,1] = matrix[...,1,0] = parameters.coupling_rad_s
    return matrix


def normal_modes(filter_hz, parameters=ReadoutParameters()):
    """Damped poles relative to 2πfr and their readout weights.

    Energy decay is −2 Im(pole). Keep both poles when they mix."""
    damping = np.diag([parameters.readout_decay_rad_s, parameters.filter_decay_rad_s])
    poles, vectors = np.linalg.eig(closed_matrix(filter_hz, parameters)-.5j*damping)
    order = np.argsort(poles.real, axis=-1)
    poles = np.take_along_axis(poles, order, axis=-1)
    weights = abs(vectors[...,0,:])**2/np.sum(abs(vectors)**2, axis=-2)
    return poles, np.take_along_axis(weights, order, axis=-1)


def linewidth_from_poles(filter_hz, parameters, poles, weights):
    """Return NaN where neither mode is more readout-like."""
    frequency = _finite_array(filter_hz, "filter_hz", positive=True)
    scale = max(parameters.coupling_rad_s, parameters.filter_decay_rad_s,
                parameters.readout_decay_rad_s, 1.0)
    roundoff = 64*np.finfo(float).eps*scale
    resonant = abs(2*np.pi*(frequency-parameters.readout_hz)) <= roundoff
    damping_difference = abs(parameters.filter_decay_rad_s-parameters.readout_decay_rad_s)
    # Catch equal mixing analytically. Eigenvectors lose precision at coalescence.
    mixed = parameters.coupling_rad_s > 0 and 4*parameters.coupling_rad_s >= damping_difference-roundoff
    ambiguous = (mixed & resonant) | (np.max(weights, axis=-1) <= .5 + 1e-10)
    index = np.argmax(weights, axis=-1)[...,None]
    linewidth = -2 * np.take_along_axis(poles, index, axis=-1)[..., 0].imag
    return np.where(ambiguous, np.nan, linewidth)


def readout_pole_linewidth(filter_hz, parameters=ReadoutParameters()):
    """Get the readout linewidth if all mode labels are clear."""
    poles, weights = normal_modes(filter_hz, parameters)
    linewidth = linewidth_from_poles(filter_hz, parameters, poles, weights)
    if np.any(np.isnan(linewidth)):
        raise ValueError("The modes are equally mixed; report both poles instead")
    return linewidth[()]


def susceptibility(probe_hz, filter_hz, parameters=ReadoutParameters()):
    """Readout/filter amplitude susceptibility in seconds, using exp(−iωt).

    Use κ/2 for amplitude decay. No S matrix or regularization of lossless poles."""
    positive_scalar(filter_hz, "filter_hz")
    probe = _finite_array(probe_hz, "probe_hz", positive=True)
    damping = np.diag([parameters.readout_decay_rad_s, parameters.filter_decay_rad_s])
    inverse = damping/2 - 1j*(2*np.pi*(probe-parameters.readout_hz)[...,None,None]*np.eye(2)
                              - closed_matrix(filter_hz, parameters))
    return np.linalg.solve(inverse, np.broadcast_to(np.eye(2), inverse.shape))


def capacitive_coupling(mutual_f, readout_f, filter_f, readout_hz, filter_hz):
    """S11 needs three separately specified equivalent capacitances."""
    for name, value in locals().copy().items():
        positive_scalar(value, name, allow_zero=(name == "mutual_f"))
    return mutual_f/2*np.sqrt((2*np.pi*readout_hz)*(2*np.pi*filter_hz)/(readout_f*filter_f))


def output_decay(output_capacitance_f, equivalent_capacitance_f, filter_hz, z0_ohm):
    """S12 needs an independent modal capacitance."""
    for name, value in locals().copy().items():
        positive_scalar(value, name)
    return (2*np.pi*filter_hz)**2*z0_ohm*output_capacitance_f**2/equivalent_capacitance_f
