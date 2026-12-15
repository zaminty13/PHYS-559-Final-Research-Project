"""Yan et al., arXiv:2306.06258v3. Use Hz for inputs and rad/s for rates.

Eqs. (1)–(3) and (S2)–(S8) give the coupled-mode response. Fig. 4(a)
and Eqs. (7)–(10) give the ideal line circuit with N sections and N+1
shorted stubs. Both models leave out the readout and qubit."""

from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType

import numpy as np
import skrf as rf
from scipy.optimize import brentq, minimize_scalar


# Keep the rounding in Table I, from g0*g1 through gN*g(N+1).
TABLE_I_PRODUCTS = MappingProxyType({
    0: MappingProxyType({
        1: (2.000, 2.000),
        2: (1.414, 2.000, 1.414),
        3: (1.000, 2.000, 2.000, 1.000),
        4: (0.765, 1.414, 3.414, 1.414, 0.765),
        5: (0.618, 1.000, 3.236, 3.236, 1.000, 0.618),
        6: (0.518, 0.732, 2.732, 3.732, 2.732, 0.732, 0.518),
    }),
    20: MappingProxyType({
        1: (399.0, 1.003),
        2: (563.6, 1.003, 0.708),
        3: (597.5, 2.003, 0.668, 0.500),
        4: (607.6, 2.417, 1.709, 0.415, 0.383),
        5: (615.2, 2.621, 2.344, 1.237, 0.277, 0.309),
        6: (618.3, 2.734, 2.734, 1.868, 0.911, 0.196, 0.259),
    }),
})


def _frequency_array(freq_hz):
    frequency = np.atleast_1d(np.asarray(freq_hz, dtype=float))
    if frequency.ndim != 1 or frequency.size == 0:
        raise ValueError("freq_hz must be a nonempty scalar or one-dimensional array.")
    if not np.all(np.isfinite(frequency)) or np.any(frequency < 0):
        raise ValueError("freq_hz must contain finite, nonnegative frequencies in Hz.")
    return frequency


@dataclass(frozen=True)
class FilterDesign:
    """Equal real port impedances. The 20 dB design reflects the missing power."""

    order: int
    center_hz: float
    bandwidth_hz: float
    insertion_loss_db: int = 0
    z0: float = 50.0

    def __post_init__(self):
        if isinstance(self.order, bool) or not isinstance(self.order, Integral):
            raise ValueError("order must be an integer from 1 through 6.")
        if self.order not in range(1, 7):
            raise ValueError("Table I supports orders 1 through 6.")
        if self.insertion_loss_db not in TABLE_I_PRODUCTS:
            raise ValueError("Table I supports insertion_loss_db equal to 0 or 20.")
        for name in ("center_hz", "bandwidth_hz", "z0"):
            value = getattr(self, name)
            if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

    @property
    def products(self):
        """Adjacent g products from Table I."""
        return np.array(TABLE_I_PRODUCTS[self.insertion_loss_db][self.order], dtype=float)

    @property
    def couplings_rad_s(self):
        """Nearest-neighbor coupling, Eq. (1)."""
        return 2 * np.pi * self.bandwidth_hz / (2 * np.sqrt(self.products[1:-1]))

    @property
    def kappa_input_rad_s(self):
        """Input energy decay, Eq. (2)."""
        return 2 * np.pi * self.bandwidth_hz / self.products[0]

    @property
    def kappa_output_rad_s(self):
        """Output energy decay, Eq. (3)."""
        return 2 * np.pi * self.bandwidth_hz / self.products[-1]

    @property
    def port_coupling_rad_sqrt(self):
        """Each port drives an end stage."""
        coupling = np.zeros((self.order, 2))
        coupling[0, 0] = np.sqrt(self.kappa_input_rad_s)
        coupling[-1, 1] = np.sqrt(self.kappa_output_rad_s)
        return coupling

    @property
    def damping_rad_s(self):
        """For N=1 both ports damp the same stage."""
        coupling = self.port_coupling_rad_sqrt
        return np.diag(coupling @ coupling.T).copy()

    @property
    def _coupling_matrix(self):
        upper = np.diag(self.couplings_rad_s, 1)
        return upper + upper.T

    @property
    def hamiltonian_rad_s(self):
        return 2 * np.pi * self.center_hz * np.eye(self.order) + self._coupling_matrix

    def inverse_green(self, freq_hz):
        """Subtract frequencies before scaling by 2π. Amplitude decays at κ/2."""
        frequency = _frequency_array(freq_hz)
        matrix = 2 * np.pi * (frequency - self.center_hz)[:, None, None] * np.eye(self.order)
        return matrix - self._coupling_matrix + 0.5j * np.diag(self.damping_rad_s)

    def retarded_green(self, freq_hz):
        """Retarded response in seconds, Eqs. (4)–(5)."""
        matrix = self.inverse_green(freq_hz)
        identity = np.broadcast_to(np.eye(self.order), matrix.shape)
        return np.linalg.solve(matrix, identity)

    def scattering(self, freq_hz):
        """S = I - i W.T G W, indexed by frequency, outgoing port and incoming port."""
        matrix = self.inverse_green(freq_hz)
        coupling = self.port_coupling_rad_sqrt
        incident = np.broadcast_to(coupling, (matrix.shape[0], self.order, 2))
        response = np.linalg.solve(matrix, incident)
        return np.eye(2) - 1j * (coupling.T @ response)

    def build_network(self, freq_hz):
        frequency = _frequency_array(freq_hz)
        return rf.Network(
            frequency=rf.Frequency.from_f(frequency, unit="hz"),
            s=self.scattering(frequency), z0=self.z0,
            name=f"coupled-mode N={self.order}, {self.insertion_loss_db} dB design",
        )

    def ldos(self, freq_hz, *, per_hz=False):
        """ρ(ω) = −Im G_jj/π. Multiply by 2π for density per Hz."""
        diagonal = np.diagonal(self.retarded_green(freq_hz), axis1=-2, axis2=-1)
        density = -diagonal.imag / np.pi
        return density * (2 * np.pi if per_hz else 1)

    def peak_transmission(self):
        """Resolve rounding ripple on the upper half of the symmetric passband."""
        offsets = np.linspace(0.0, 0.5, 257)
        powers = np.abs(self.scattering(self.center_hz + offsets * self.bandwidth_hz)[:, 1, 0]) ** 2
        candidates = [(0.0, float(powers[0])), (0.5, float(powers[-1]))]

        def negative_power(offset):
            frequency = self.center_hz + offset * self.bandwidth_hz
            return -float(abs(self.scattering(frequency)[0, 1, 0]) ** 2)

        maxima = np.flatnonzero((powers[1:-1] >= powers[:-2]) & (powers[1:-1] >= powers[2:])) + 1
        for index in maxima:
            optimum = minimize_scalar(
                negative_power, bounds=(offsets[index - 1], offsets[index + 1]),
                method="bounded", options={"xatol": 1e-12},
            )
            candidates.append((float(optimum.x), -float(optimum.fun)))
        offset, power = max(candidates, key=lambda item: item[1])
        return self.center_hz + offset * self.bandwidth_hz, power

    def half_power_edges(self):
        """Use half the peak power, since the 20 dB design never reaches 0.5."""
        _, peak_power = self.peak_transmission()

        def residual(offset):
            frequency = self.center_hz + offset * self.bandwidth_hz
            return float(abs(self.scattering(frequency)[0, 1, 0]) ** 2) - peak_power / 2

        outer = 1.0
        while residual(outer) > 0:
            outer *= 2
        offset = brentq(residual, 0.0, outer, xtol=1e-13)
        half_width = offset * self.bandwidth_hz
        if half_width >= self.center_hz:
            raise ValueError("The lower half-power edge is not at a positive frequency.")
        return self.center_hz - half_width, self.center_hz + half_width


def paper_sixth_order(insertion_loss_db=0):
    """Fig. 1(e)."""
    return FilterDesign(6, 6e9, 600e6, insertion_loss_db)


def paper_fourth_order():
    """Fig. 4, nominal design."""
    return FilterDesign(4, 5.7e9, 500e6, 0)


def adapted_design(order=4, bandwidth_hz=600e6):
    """Symmetric design moved to our 7 GHz readout."""
    return FilterDesign(order, 7e9, bandwidth_hz, 0, 50.0)


def electrical_lengths(center_hz=5.7e9, bandwidth_hz=500e6, order=4, insertion_loss_db=0, *, z0=50.0):
    """Stub and line angles in radians at f0, short-stub branch of Eq. (7)."""
    products = FilterDesign(order, center_hz, bandwidth_hz, insertion_loss_db, z0).products
    factor = np.pi * bandwidth_hz / (2 * center_hz)
    normalized_j = factor / np.sqrt(products)
    normalized_j[[0, -1]] = np.sqrt(factor / products[[0, -1]])
    if np.any(normalized_j >= 1):
        raise ValueError("This bandwidth exceeds the implemented short-stub design branch.")
    phi = np.arctan(normalized_j / (1 - normalized_j**2))
    theta = np.pi - np.arctan(normalized_j[:-1]) - np.arctan(normalized_j[1:])
    return phi, theta


def build_network(freq_hz, center_hz=5.7e9, bandwidth_hz=500e6, z0=50.0,
                  order=4, insertion_loss_db=0):
    """Use β(f0) = 1 rad/m so line lengths encode electrical angles."""
    frequency = _frequency_array(freq_hz)
    if np.any(frequency == 0):
        raise ValueError("Use positive frequencies; the shorted-stub DC limit is singular.")
    phi, theta = electrical_lengths(center_hz, bandwidth_hz, order, insertion_loss_db, z0=z0)
    medium = rf.media.DefinedGammaZ0(
        frequency=rf.Frequency.from_f(frequency, unit="hz"), z0=z0,
        gamma=1j * frequency / center_hz,
    )
    network = medium.shunt_delay_short(phi[0], unit="m")
    for index, angle in enumerate(theta):
        network = network ** medium.line(angle, unit="m")
        network = network ** medium.shunt_delay_short(phi[index + 1], unit="m")
    network.name = f"Ideal Fig. 4(a) lines: N={order}, {insertion_loss_db} dB design"
    return network
