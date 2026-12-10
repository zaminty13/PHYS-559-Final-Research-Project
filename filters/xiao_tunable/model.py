"""Static tuning and readout response, bounded by the pre-implementation audit.

The midpoint-SQUID frequency equations are S6/S8/S9, and the eliminated
linewidth is S10. The two-mode matrix is a separately derived diagnostic.
No qubit, coupler, drive-dependent Kerr shift, or reset dynamics are included.
"""

import numpy as np
from scipy.optimize import brentq
from .parameters import FilterParameters, ReadoutParameters, PHI0, positive_scalar


def _finite_array(values, name, positive=False):
    """Accept scalar or array inputs without allowing invalid values into a sweep."""
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)) or (positive and np.any(array <= 0)):
        raise ValueError(f"{name} must contain finite {'positive ' if positive else ''}values")
    return array


def effective_critical_current(flux_phi0, parameters=FilterParameters()):
    """Calculate the asymmetric pair's critical current using the denominator of S9."""
    flux = _finite_array(flux_phi0, "flux_phi0")
    phase = np.pi*np.remainder(flux, 1.0)
    i1, i2 = parameters.junction_1_current_a, parameters.junction_2_current_a
    return np.sqrt((i1-i2)**2 + 4*i1*i2*np.cos(phase)**2)


def squid_inductance(flux_phi0, parameters=FilterParameters()):
    """Linearize the asymmetric SQUID about its stable zero-current equilibrium, Eq. S9."""
    return _inductance_from_current(effective_critical_current(flux_phi0, parameters), parameters)


def _inductance_from_current(current, parameters):
    scale = parameters.junction_1_current_a + parameters.junction_2_current_a
    if np.any(current <= 32*np.finfo(float).eps*scale):
        raise ValueError("The selected SQUID bias has vanishing restoring curvature")
    return PHI0/(2*np.pi*current)


def boundary_ratio(inductance_ratio, xtol=1e-13):
    """Solve the fundamental S6 root with a continuous, dimensionless residual.

    Multiplying S6 by sin(pi*r/2) removes the singular cotangent at r=0.
    The fundamental root is unique in (0,1] for a nonnegative series inductance.
    """
    values = _finite_array(inductance_ratio, "inductance_ratio")
    if np.any(values < 0):
        raise ValueError("inductance_ratio must be nonnegative")
    positive_scalar(xtol, "xtol")

    def solve(value):
        """Bracket one fundamental mode without using the approximate S8 solution."""
        # S6 gives r = 1 - value + O(value²). Below one representable shift,
        # cos(pi/2) roundoff can incorrectly give both bracket ends the same sign.
        if 1.0 - value == 1.0:
            return 1.0
        return brentq(lambda r: np.cos(np.pi*r/2)-np.pi*value*r*np.sin(np.pi*r/2)/2,
                      0, 1, xtol=xtol)

    return np.array([solve(v) for v in values.flat]).reshape(values.shape)


def filter_frequency(flux_phi0, parameters=FilterParameters(), approximation=False):
    """Return the isolated filter frequency in Hz from S6, or explicitly select S8."""
    ratio = squid_inductance(flux_phi0, parameters)/parameters.total_line_inductance_h
    root = 1/(1+ratio) if approximation else boundary_ratio(ratio)
    return parameters.bare_frequency_hz*root


def tuning_curve(flux_phi0, parameters=FilterParameters()):
    """Calculate the static SQUID, S6 root, S8 approximation and implicit slope together."""
    flux = _finite_array(flux_phi0, "flux_phi0")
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
    """Differentiate S6 implicitly to give Hz per unit of normalized flux."""
    return tuning_curve(flux_phi0, parameters)["frequency_sensitivity_hz_per_phi0"]


def flux_for_frequency(target_hz, parameters=FilterParameters()):
    """Invert S6/S9 on the 0–0.5 flux branch, or return None for an unreachable target.

    The symmetric pair's half-flux frequency is a zero-frequency limit, not a
    valid finite-inductance operating point. Algebraic inversion avoids asking
    the forward linearization to evaluate that singular endpoint.
    """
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
    """Evaluate the induced energy linewidth in rad/s from the paper's Eq. S10."""
    frequency = _finite_array(filter_hz, "filter_hz", positive=True)
    detuning = 2*np.pi*(frequency-parameters.readout_hz)
    kappa = parameters.filter_decay_rad_s
    return parameters.coupling_rad_s**2*kappa/(detuning**2+(kappa/2)**2)


def linewidth_target_frequencies(target_rad_s, parameters=ReadoutParameters()):
    """Solve S10 for a requested induced linewidth, retaining only positive frequencies."""
    positive_scalar(target_rad_s, "target_rad_s")
    maximum = 4*parameters.coupling_rad_s**2/parameters.filter_decay_rad_s
    if target_rad_s > maximum:
        return np.array([])
    offset = parameters.filter_decay_rad_s*np.sqrt(maximum/target_rad_s-1)/(4*np.pi)
    frequencies = np.unique([parameters.readout_hz-offset, parameters.readout_hz+offset])
    return frequencies[frequencies > 0]


def closed_matrix(filter_hz, parameters=ReadoutParameters()):
    """Build the Hermitian two-mode frequency matrix in the frame rotating at fr.

    This diagnostic is derived from two linearly coupled harmonic modes. It
    checks the approximation behind S10; it is not the paper's reset Hamiltonian.
    """
    frequency = _finite_array(filter_hz, "filter_hz", positive=True)
    matrix = np.zeros(frequency.shape+(2,2))
    matrix[...,1,1] = 2*np.pi*(frequency-parameters.readout_hz)
    matrix[...,0,1] = matrix[...,1,0] = parameters.coupling_rad_s
    return matrix


def normal_modes(filter_hz, parameters=ReadoutParameters()):
    """Return complex detuning poles and their readout participation for each mode.

    Add 2*pi*fr to each pole's real part for absolute angular frequency.
    Energy decay is -2*Im(pole). Both modes are retained when they mix strongly.
    """
    damping = np.diag([parameters.readout_decay_rad_s, parameters.filter_decay_rad_s])
    poles, vectors = np.linalg.eig(closed_matrix(filter_hz, parameters)-.5j*damping)
    order = np.argsort(poles.real, axis=-1)
    poles = np.take_along_axis(poles, order, axis=-1)
    weights = abs(vectors[...,0,:])**2/np.sum(abs(vectors)**2, axis=-2)
    return poles, np.take_along_axis(weights, order, axis=-1)


def linewidth_from_poles(filter_hz, parameters, poles, weights):
    """Select the readout-like linewidth at each bias. Equal mixing has no unique assignment."""
    frequency = _finite_array(filter_hz, "filter_hz", positive=True)
    scale = max(parameters.coupling_rad_s, parameters.filter_decay_rad_s,
                parameters.readout_decay_rad_s, 1.0)
    roundoff = 64*np.finfo(float).eps*scale
    resonant = abs(2*np.pi*(frequency-parameters.readout_hz)) <= roundoff
    damping_difference = abs(parameters.filter_decay_rad_s-parameters.readout_decay_rad_s)
    # At and above the resonant exceptional point both eigenvectors have equal
    # participation. Detect it analytically because eigensolvers lose precision
    # at the coalescing pole and can otherwise assign a spurious mode identity.
    mixed = parameters.coupling_rad_s > 0 and 4*parameters.coupling_rad_s >= damping_difference-roundoff
    ambiguous = (mixed & resonant) | (np.max(weights, axis=-1) <= .5 + 1e-10)
    index = np.argmax(weights, axis=-1)[...,None]
    linewidth = -2 * np.take_along_axis(poles, index, axis=-1)[..., 0].imag
    return np.where(ambiguous, np.nan, linewidth)


def readout_pole_linewidth(filter_hz, parameters=ReadoutParameters()):
    """Extract a single linewidth only when every requested mode identity is unambiguous."""
    poles, weights = normal_modes(filter_hz, parameters)
    linewidth = linewidth_from_poles(filter_hz, parameters, poles, weights)
    if np.any(np.isnan(linewidth)):
        raise ValueError("The modes are equally mixed; report both poles instead")
    return linewidth[()]  # Preserve the scalar result for a scalar frequency.


def susceptibility(probe_hz, filter_hz, parameters=ReadoutParameters()):
    """Return the complex amplitude susceptibility in seconds, not a two-port S matrix.

    Matrix rows/columns refer to readout and filter modes. The convention is
    exp(-i*omega*t), with energy-decay rates halved in the amplitude equation.
    At an undamped uncoupled pole the inverse is singular; no loss is invented.
    """
    positive_scalar(filter_hz, "filter_hz")
    probe = _finite_array(probe_hz, "probe_hz", positive=True)
    damping = np.diag([parameters.readout_decay_rad_s, parameters.filter_decay_rad_s])
    inverse = damping/2 - 1j*(2*np.pi*(probe-parameters.readout_hz)[...,None,None]*np.eye(2)
                              - closed_matrix(filter_hz, parameters))
    return np.linalg.solve(inverse, np.broadcast_to(np.eye(2), inverse.shape))


def capacitive_coupling(mutual_f, readout_f, filter_f, readout_hz, filter_hz):
    """Evaluate S11 only when all three equivalent capacitances are explicitly supplied."""
    for name, value in locals().copy().items():
        positive_scalar(value, name, allow_zero=(name == "mutual_f"))
    return mutual_f/2*np.sqrt((2*np.pi*readout_hz)*(2*np.pi*filter_hz)/(readout_f*filter_f))


def output_decay(output_capacitance_f, equivalent_capacitance_f, filter_hz, z0_ohm):
    """Evaluate S12's output contribution without guessing its missing modal capacitance."""
    for name, value in locals().copy().items():
        positive_scalar(value, name)
    return (2*np.pi*filter_hz)**2*z0_ohm*output_capacitance_f**2/equivalent_capacitance_f
