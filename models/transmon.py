"""Static split transmon from Koch et al., Eqs. 2.1, 2.11 and 2.15–2.18.

All energies are divided by Planck's constant (Hz). No angular rates appear.
The charge basis extends from -cutoff to +cutoff about the nearest offset charge.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq


@dataclass(frozen=True)
class Transmon:
    """Specify charging and summed Josephson energies in Hz and dimensionless biases."""
    ec: float = 250e6
    ej_sum: float = 16.6e9
    d: float = 0.
    ng: float = 0.
    cutoff: int = 16

    def __post_init__(self):
        """Exclude unphysical energies and insufficient charge bases."""
        if not all(np.isfinite(x) for x in (self.ec, self.ej_sum, self.d, self.ng)):
            raise ValueError("Nonfinite device parameter")
        if min(self.ec, self.ej_sum) <= 0 or abs(self.d) > 1:
            raise ValueError("Require positive energies and |d| <= 1")
        if type(self.cutoff) is not int or self.cutoff < 2:
            raise ValueError("cutoff must be an integer >= 2")

    def josephson(self, u):
        """Return the positive phasor magnitude in Hz and its normalized flux derivative."""
        u = np.asarray(u, dtype=float)
        if not np.all(np.isfinite(u)):
            raise ValueError("Flux must be finite")
        reduced = u - np.floor(u + .5)
        phase = np.pi * reduced
        cosine = np.where(abs(reduced) == .5, 0., np.cos(phase))
        sine = np.sin(phase)
        gain = np.hypot(cosine, self.d * sine)
        # The symmetric SQUID magnitude has a cusp at half flux.
        with np.errstate(invalid="ignore"):
            derivative = np.pi * (self.d**2 - 1) * sine * cosine / gain
        return self.ej_sum * gain, self.ej_sum * derivative

    def bands(self, u):
        """Return charge Hamiltonian diagonal and first off-diagonal, both in Hz."""
        return self._charge_bands(self.josephson(u)[0])

    def _charge_bands(self, ej_hz):
        n = np.arange(-self.cutoff, self.cutoff + 1)
        charge = self.ng - round(self.ng)
        return 4 * self.ec * (n - charge)**2, np.full(2 * self.cutoff, -ej_hz / 2)

    @lru_cache(maxsize=65536)
    def spectrum(self, u):
        """Return E0/h, E1/h, E2/h, and Hellmann–Feynman df01/du in Hz."""
        ej, derivative = self.josephson(u)
        diag, off = self._charge_bands(ej)
        levels, vectors = eigh_tridiagonal(diag, off, select='i', select_range=(0, 2))
        cos_phi = np.sum(vectors[:-1] * vectors[1:], axis=0)
        slope = -derivative * (cos_phi[1] - cos_phi[0])
        return *levels, slope

    def frequency(self, u):
        """Calculate the lowest transition without the oscillator approximation."""
        ground, excited, _, _ = self.spectrum(float(u))
        return excited - ground

    def approximate(self, u):
        """Apply the quartic transmon expansion, requiring EJ/EC large for accuracy."""
        return np.sqrt(8 * self.ec * self.josephson(u)[0]) - self.ec

    def inverse(self, hz, limit=.45):
        """Invert f01 on a decreasing positive half-lobe, returning None outside it."""
        if not np.isfinite(hz) or not 0 < limit <= .5 or abs(self.d) == 1:
            raise ValueError("Need a finite target and a monotone flux branch")
        low, high = self.frequency(limit), self.frequency(0.)
        for freq, u in ((low, limit), (high, 0.)):
            if abs(freq - hz) < 1e-3:
                return u
        if not low < hz < high:
            return None
        return brentq(lambda u: self.frequency(u) - hz, 0, limit, xtol=2e-14)


def calibrate(ec=250e6, peak=5.5e9, **settings):
    """Fit summed EJ/h using an actual zero-flux eigenvalue gap, not the quartic estimate."""
    trial = Transmon(ec=ec, **settings)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Positive finite peak frequency required")
    guess = (peak + ec)**2 / (8 * ec)

    def error(ej):
        """Compare the numerical transition with the requested peak."""
        return replace(trial, ej_sum=ej).frequency(0.) - peak

    root = brentq(error, guess * 1e-7, guess * 4, xtol=1e-4)
    return replace(trial, ej_sum=root)
