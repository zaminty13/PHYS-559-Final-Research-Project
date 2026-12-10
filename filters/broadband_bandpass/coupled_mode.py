"""Lossless coupled-mode filters from Yan et al., arXiv:2306.06258v3.

Table I prints adjacent products ``g_j * g_(j+1)``, not individual ``g_j``.
We retain those published rounded numbers. Rates follow main-text Eqs. (1)–(3),
and the scattering convention follows supplementary Eqs. (S2)–(S8). Every
public frequency is in Hz; matrices and coupling rates use angular frequency.
"""

from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType

import numpy as np
import skrf as rf
from scipy.optimize import brentq, minimize_scalar


# Each tuple runs from g0*g1 through gN*g(N+1), exactly as printed in Table I.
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
    """Turn one frequency or a one-dimensional sweep into a checked Hz array."""
    frequency = np.atleast_1d(np.asarray(freq_hz, dtype=float))
    if frequency.ndim != 1 or frequency.size == 0:
        raise ValueError("freq_hz must be a nonempty scalar or one-dimensional array.")
    if not np.all(np.isfinite(frequency)) or np.any(frequency < 0):
        raise ValueError("freq_hz must contain finite, nonnegative frequencies in Hz.")
    return frequency


@dataclass(frozen=True)
class FilterDesign:
    """Describe a paper-table filter without adding intrinsic resonator loss.

    ``insertion_loss_db`` selects a 0 or 20 dB Table I design. The latter is
    weakly coupled at its input, so its lost transmission is reflected power.
    ``z0`` labels equal real power-wave port impedances; it does not rescale
    the already normalized coupled-mode rates or specify a physical circuit.
    """

    order: int
    center_hz: float
    bandwidth_hz: float
    insertion_loss_db: int = 0
    z0: float = 50.0

    def __post_init__(self):
        """Reject unsupported table choices and quantities with invalid units or signs."""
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
        """Return a fresh array of the adjacent prototype products from Table I."""
        return np.array(TABLE_I_PRODUCTS[self.insertion_loss_db][self.order], dtype=float)

    @property
    def couplings_rad_s(self):
        """Calculate neighboring-stage couplings using Eq. (1), in rad/s."""
        return 2 * np.pi * self.bandwidth_hz / (2 * np.sqrt(self.products[1:-1]))

    @property
    def kappa_input_rad_s(self):
        """Calculate the input-port energy decay rate from Eq. (2), in rad/s."""
        return 2 * np.pi * self.bandwidth_hz / self.products[0]

    @property
    def kappa_output_rad_s(self):
        """Calculate the output-port energy decay rate from Eq. (3), in rad/s."""
        return 2 * np.pi * self.bandwidth_hz / self.products[-1]

    @property
    def port_coupling_rad_sqrt(self):
        """Connect two independent external channels to the first and last stages."""
        coupling = np.zeros((self.order, 2))
        coupling[0, 0] = np.sqrt(self.kappa_input_rad_s)
        coupling[-1, 1] = np.sqrt(self.kappa_output_rad_s)
        return coupling

    @property
    def damping_rad_s(self):
        """Return total external energy decay at each stage, adding both ports for N=1."""
        coupling = self.port_coupling_rad_sqrt
        return np.diag(coupling @ coupling.T).copy()

    @property
    def hamiltonian_rad_s(self):
        """Build the real, nearest-neighbor mode matrix, including the common center."""
        matrix = 2 * np.pi * self.center_hz * np.eye(self.order)
        matrix += np.diag(self.couplings_rad_s, 1) + np.diag(self.couplings_rad_s, -1)
        return matrix

    def inverse_green(self, freq_hz):
        """Build (omega-omega0)I-C+iWW.T/2 for each frequency in the sweep.

        Subtracting the center in Hz first avoids cancellation between two
        large angular-frequency matrix diagonals when detuning is small.
        The factor of one half turns energy decay into amplitude decay.
        """
        frequency = _frequency_array(freq_hz)
        coupling = np.diag(self.couplings_rad_s, 1) + np.diag(self.couplings_rad_s, -1)
        matrix = 2 * np.pi * (frequency - self.center_hz)[:, None, None] * np.eye(self.order)
        return matrix - coupling + 0.5j * np.diag(self.damping_rad_s)

    def retarded_green(self, freq_hz):
        """Calculate the retarded response in seconds using main-text Eqs. (4)–(5)."""
        matrix = self.inverse_green(freq_hz)
        identity = np.broadcast_to(np.eye(self.order), matrix.shape)
        return np.linalg.solve(matrix, identity)

    def scattering(self, freq_hz):
        """Return all four power-wave S parameters with shape (frequency, 2, 2).

        The supplement's input-output equations give S = I - i W.T G W.
        Row indexes are outgoing ports and column indexes are incoming ports.
        This reference-plane convention is reciprocal and unitary for this
        ideal lossless model. It does not include a separate through path.
        """
        matrix = self.inverse_green(freq_hz)
        coupling = self.port_coupling_rad_sqrt
        incident = np.broadcast_to(coupling, (matrix.shape[0], self.order, 2))
        response = np.linalg.solve(matrix, incident)
        return np.eye(2) - 1j * (coupling.T @ response)

    def build_network(self, freq_hz):
        """Wrap the coupled-mode S data as a 50-ohm-by-default scikit-rf Network.

        This wrapper is not an independently synthesized circuit realization.
        """
        frequency = _frequency_array(freq_hz)
        return rf.Network(
            frequency=rf.Frequency.from_f(frequency, unit="hz"),
            s=self.scattering(frequency), z0=self.z0,
            name=f"coupled-mode N={self.order}, {self.insertion_loss_db} dB design",
        )

    def ldos(self, freq_hz, *, per_hz=False):
        """Calculate each stage's LDOS without attaching a readout resonator or qubit.

        By default this returns rho(omega) = -Im G_jj / pi, a density per
        rad/s. Set ``per_hz=True`` to return 2*pi*rho(2*pi*f), a density per
        Hz. Integrating either density against its matching frequency unit
        gives the same spectral weight. These values alone are not a T1.
        """
        diagonal = np.diagonal(self.retarded_green(freq_hz), axis1=-2, axis2=-1)
        density = -diagonal.imag / np.pi
        return density * (2 * np.pi if per_hz else 1)

    def peak_transmission(self):
        """Find the passband's actual peak, including tiny effects of table rounding.

        The real couplings and equal resonant frequencies make transmission
        power even in detuning. A coarse search on the upper half-passband
        brackets every resolved local maximum before scalar refinement.
        """
        offsets = np.linspace(0.0, 0.5, 257)
        powers = np.abs(self.scattering(self.center_hz + offsets * self.bandwidth_hz)[:, 1, 0]) ** 2
        candidates = [(0.0, float(powers[0])), (0.5, float(powers[-1]))]

        def negative_power(offset):
            """Evaluate one normalized detuning for the bounded peak search."""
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
        """Find bandwidth edges at half the actual passband peak power.

        This is a peak-relative 3.0103 dB bandwidth. An asymmetric 20 dB
        design never reaches absolute half power, so the distinction matters.
        The edges come from bracketed roots, rather than plotting resolution.
        """
        _, peak_power = self.peak_transmission()

        def residual(offset):
            """Compare transmitted power with half the peak at a normalized offset."""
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
    """Select the 6 GHz, 600 MHz theoretical example in Fig. 1(e)."""
    return FilterDesign(6, 6e9, 600e6, insertion_loss_db)


def paper_fourth_order():
    """Select the ideal 5.7 GHz, 500 MHz symmetric nominal design in Fig. 4."""
    return FilterDesign(4, 5.7e9, 500e6, 0)


def adapted_design(order=4, bandwidth_hz=600e6):
    """Center a symmetric comparison design at the project's 7 GHz readout."""
    return FilterDesign(order, 7e9, bandwidth_hz, 0, 50.0)
