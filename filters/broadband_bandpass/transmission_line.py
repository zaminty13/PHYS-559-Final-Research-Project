"""Ideal distributed circuit from Yan et al., Fig. 4(a), Eqs. (7)–(10).

The through path has N near-half-wave sections and N+1 shunt shorted stubs,
including one stub at each port. Every section has characteristic impedance
Z0. Electrical lengths scale linearly with frequency: the model is lossless
and nondispersive. It omits the attached readout resonators, qubits, flip-chip
discontinuities, packaging, and measurement chain in the experimental sample.
"""

import numpy as np
import skrf as rf

from .coupled_mode import FilterDesign, _frequency_array


def electrical_lengths(center_hz=5.7e9, bandwidth_hz=500e6, order=4, insertion_loss_db=0):
    """Calculate the shorted-stub phi and through-line theta angles at f0, in radians.

    The returned arrays have N+1 and N entries. They specify beta0*length,
    so no assumed substrate velocity or invented millimeter geometry is needed.
    This implementation uses the positive, short-stub branch of Eq. (7).
    """
    design = FilterDesign(order, center_hz, bandwidth_hz, insertion_loss_db)
    factor = np.pi * bandwidth_hz / (2 * center_hz)
    normalized_j = factor / np.sqrt(design.products)
    normalized_j[[0, -1]] = np.sqrt(factor / design.products[[0, -1]])
    if np.any(normalized_j >= 1):
        raise ValueError("This bandwidth exceeds the implemented short-stub design branch.")
    phi = np.arctan(normalized_j / (1 - normalized_j**2))
    theta = np.pi - np.arctan(normalized_j[:-1]) - np.arctan(normalized_j[1:])
    return phi, theta


def build_network(freq_hz, center_hz=5.7e9, bandwidth_hz=500e6, z0=50.0,
                  order=4, insertion_loss_db=0):
    """Connect the paper's line sections and grounded stubs with scikit-rf.

    A normalized propagation coordinate sets beta(f0)=1. Calling the media's
    length interface in meters is just a numerical coordinate choice here:
    the supplied numbers represent electrical radians at f0, not physical
    device lengths. Only beta*length enters the ideal network response.
    """
    design = FilterDesign(order, center_hz, bandwidth_hz, insertion_loss_db, z0)
    frequency = _frequency_array(freq_hz)
    if np.any(frequency == 0):
        raise ValueError("Use positive frequencies; the shorted-stub DC limit is singular.")
    phi, theta = electrical_lengths(center_hz, bandwidth_hz, order, insertion_loss_db)
    medium = rf.media.DefinedGammaZ0(
        frequency=rf.Frequency.from_f(frequency, unit="hz"), z0=design.z0,
        gamma=1j * frequency / center_hz,
    )
    network = medium.shunt_delay_short(phi[0], unit="m")
    for index, angle in enumerate(theta):
        network = network ** medium.line(angle, unit="m")
        network = network ** medium.shunt_delay_short(phi[index + 1], unit="m")
    network.name = f"Ideal Fig. 4(a) lines: N={order}, {insertion_loss_db} dB design"
    return network
