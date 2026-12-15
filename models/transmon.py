"""Split transmon and readout pulls (Koch et al., cond-mat/0703002, Secs. II–III).

Use H/h and g/(2π) in Hz. The e/g readout frequencies differ by 2χ.
Center the charge basis on the nearest integer to ng.
"""
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq


@dataclass(frozen=True)
class Transmon:
    """ec and ej_sum are in Hz. Flux u is in units of Φ₀."""
    ec: float = 250e6
    ej_sum: float = 16.6e9
    d: float = 0.
    ng: float = 0.
    cutoff: int = 16

    def __post_init__(self):
        if not all(np.isfinite(x) for x in (self.ec, self.ej_sum, self.d, self.ng)):
            raise ValueError("Nonfinite device parameter")
        if min(self.ec, self.ej_sum) <= 0 or abs(self.d) > 1:
            raise ValueError("Require positive energies and |d| <= 1")
        if type(self.cutoff) is not int or self.cutoff < 2:
            raise ValueError("cutoff must be an integer >= 2")

    def josephson(self, u):
        """Get EJ/h and its slope vs. flux."""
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

    def charge_numbers(self):
        return np.arange(-self.cutoff, self.cutoff + 1) - (self.ng - round(self.ng))

    def _charge_bands(self, ej_hz):
        return 4 * self.ec * self.charge_numbers()**2, np.full(2 * self.cutoff, -ej_hz / 2)

    def _eigenpairs(self, ej_hz, levels):
        diag, off = self._charge_bands(ej_hz)
        return eigh_tridiagonal(diag, off, select="i", select_range=(0, levels - 1))

    @lru_cache(maxsize=65536)
    def spectrum(self, u):
        """Return E0/h, E1/h, E2/h, and Hellmann–Feynman df01/du in Hz."""
        ej, derivative = self.josephson(u)
        levels, vectors = self._eigenpairs(ej, 3)
        cos_phi = np.sum(vectors[:-1] * vectors[1:], axis=0)
        slope = -derivative * (cos_phi[1] - cos_phi[0])
        return *levels, slope

    def frequency(self, u):
        ground, excited, _, _ = self.spectrum(float(u))
        return excited - ground

    def approximate(self, u):
        """Quartic estimate for large EJ/EC."""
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
    """Fit EJ/h to the numerical zero-flux gap."""
    trial = Transmon(ec=ec, **settings)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Positive finite peak frequency required")
    guess = (peak + ec)**2 / (8 * ec)

    def error(ej):
        return replace(trial, ej_sum=ej).frequency(0.) - peak

    root = brentq(error, guess * 1e-7, guess * 4, xtol=1e-4)
    return replace(trial, ej_sum=root)


@dataclass(frozen=True)
class State:
    levels_hz: np.ndarray  # Ground-referenced eigenenergies divided by h.
    charge: np.ndarray     # Matrix of excess Cooper-pair number in this basis.

    def __getitem__(self, bias):
        """Select or broadcast bias coordinates while retaining both spectral axes."""
        return State(self.levels_hz[bias], self.charge[bias])

    @property
    def fq_hz(self):
        return self.levels_hz[..., 1]

    @property
    def alpha_hz(self):
        return self.levels_hz[..., 2] - 2 * self.fq_hz

    @property
    def n01(self):
        return abs(self.charge[..., 0, 1])


def state(q, uq, levels=5):
    """Get the levels and charge matrix at each bias."""
    if not isinstance(levels, int) or not 3 <= levels <= 2 * q.cutoff + 1:
        raise ValueError("Retain between 3 levels and the full charge basis")
    flux = np.asarray(uq, dtype=float)
    if not flux.size or not np.isfinite(flux).all():
        raise ValueError("Flux must be finite and nonempty")
    number = q.charge_numbers()
    eigenvalues = np.empty(flux.shape + (levels,))
    charge = np.empty(flux.shape + (levels, levels))
    for index in np.ndindex(flux.shape):
        energies, vectors = q._eigenpairs(q.josephson(flux[index])[0], levels)
        eigenvalues[index] = energies - energies[0]
        charge[index] = vectors.T @ (number[:, None] * vectors)
    return State(eigenvalues, charge)


def chi_hz(fq_hz, alpha_hz, fr_hz, g_hz):
    """Weak dispersive half-splitting for a Duffing transmon, Δ=f01−fr."""
    delta = np.asarray(fq_hz, dtype=float) - np.asarray(fr_hz, dtype=float)
    alpha, g, denom = np.broadcast_arrays(np.asarray(alpha_hz, float), np.asarray(g_hz, float),
                                          delta * (delta + alpha_hz))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(g == 0, 0., np.where(denom != 0, g**2 * alpha / denom, np.nan))


def charge_chi_hz(s, fr_hz, g_hz, *, levels=None, rotating_only=False):
    """Second-order χ in Hz for the uncoupled readout mode.

    The photon-number derivative contains both denominators E_j−E_k ± h f_r.
    Koch Eqs. 3.9–3.11 follow on restricting to adjacent levels and the RWA.
    """
    pulls = []
    fr = np.asarray(fr_hz)[..., None]
    g = np.asarray(g_hz)[..., None]
    energies = s.levels_hz[..., :levels]
    for j in (0, 1):
        delta = energies[..., j, None] - energies
        with np.errstate(divide="ignore", invalid="ignore"):
            amplitude = g * s.charge[..., j, :levels] / s.n01[..., None]
            inverse = (1 / (delta + np.where(np.arange(energies.shape[-1]) > j, fr, -fr))
                       if rotating_only else 1 / (delta - fr) + 1 / (delta + fr))
            shifts = amplitude**2 * inverse
        shifts = np.where(amplitude == 0, 0., np.where(np.isfinite(shifts), shifts, np.nan))
        # A diagonal matrix element displaces the oscillator without altering its spacing.
        shifts[..., j] = 0
        pulls.append(np.sum(shifts, axis=-1))
    return np.where(g[..., 0] == 0, 0., (pulls[1] - pulls[0]) / 2)


def dressed_chi_hz(s, fr_hz, g_hz, photons=4):
    """Half of [(E_e1−E_e0)−(E_g1−E_g0)]/h in a closed multilevel + oscillator model.

    The full charge operator multiplies a+a†, retaining counterrotating terms.
    A row with ambiguous bare-state assignment (overlap probability ≤1/2) gives NaN.
    photons counts retained oscillator Fock states, including the vacuum.
    """
    if not isinstance(photons, int) or photons < 3:
        raise ValueError("At least three photon Fock states required")
    fr, g, n01 = np.broadcast_arrays(fr_hz, g_hz, s.n01)
    if not np.isfinite(fr).all() or np.any(fr <= 0) or not np.isfinite(g).all():
        raise ValueError("Finite coupling and positive frequency required")
    levels = s.levels_hz.shape[-1]
    energies = np.broadcast_to(s.levels_hz, fr.shape + (levels,))
    charge = np.broadcast_to(s.charge, fr.shape + (levels, levels))
    numbers = np.arange(photons)
    ladder = np.diag(np.sqrt(numbers[1:]), 1)
    quadrature = ladder + ladder.T
    labels = [0, 1, photons, photons + 1]
    result = np.full(fr.shape, np.nan)
    for idx in np.ndindex(fr.shape):
        if g[idx] == 0:
            result[idx] = 0.
            continue
        if n01[idx] == 0:
            raise ValueError("Cannot normalize a finite coupling with a vanishing 01 matrix element")
        diagonal = energies[idx][:, None] + fr[idx] * numbers
        H = np.diag(diagonal.ravel()) + (g[idx] / n01[idx]) * np.kron(charge[idx], quadrature)
        values, vectors = np.linalg.eigh(H)
        weights = abs(vectors[labels, :])**2
        assigned = np.argmax(weights, axis=1)
        if np.min(weights[np.arange(4), assigned]) > .5:
            g0, g1, e0, e1 = values[assigned]
            result[idx] = ((e1 - e0) - (g1 - g0)) / 2
    return result[()]
