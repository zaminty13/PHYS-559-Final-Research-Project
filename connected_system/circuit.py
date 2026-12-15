"""Qubit–Cg–readout–Ce–bath. Use Hz, ohms and exp(+iωt).

Cq and Cr are matrix diagonals. The ground caps are Cq−Cg and Cr−Cg−Ce.
Use the bare transmon gap at Cq and approximate its response by the 01 pole.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import e, h, hbar

from filters.common import Z0
from filters.yan import electrical_lengths

TAU = 2 * np.pi


YAN_CENTER_HZ = 7e9
_STUBS, _LINES = electrical_lengths(YAN_CENTER_HZ, 600e6)


def _yan(f):
    """Look back through the four Yan sections from a matched load."""
    scale = f / YAN_CENTER_HZ
    # n/d is Z/Z0. Propagate the pair across opens and shorts without cotangents.
    n = d = 1.
    determinant = 1.
    for index in range(len(_STUBS) - 1, -1, -1):
        angle = _STUBS[index] * scale
        sine, cosine = np.sin(angle), np.cos(angle)
        n, d = sine * n, sine * d - 1j * cosine * n
        determinant = determinant * sine**2
        if index:
            angle = _LINES[index - 1] * scale
            sine, cosine = np.sin(angle), np.cos(angle)
            n, d = cosine * n + 1j * sine * d, cosine * d + 1j * sine * n
    z = Z0 * n / d
    if np.isrealobj(f):
        # Real power conservation avoids subtracting nearly equal waves in deep stopbands.
        return Z0 * determinant / abs(d)**2 + 1j * z.imag
    return z


def _geometry(kind, delay_s, line_ohm, coupling_f, parallel_f, series_h):
    if kind not in ("lc", "cpw"):
        raise ValueError("Select 'lc' or 'cpw' for a shunt notch")
    if (not np.isfinite([delay_s, line_ohm, coupling_f, parallel_f, series_h]).all()
            or min(coupling_f, line_ohm) <= 0 or min(delay_s, parallel_f, series_h) < 0):
        raise ValueError("Require positive coupling capacitance and impedance, nonnegative delay, Cp and Ls")
    return delay_s if kind == "cpw" else 0.


def _inductance(lj_h):
    lj = np.asarray(lj_h, dtype=float)
    if not np.all(np.isfinite(lj) & (lj > 0)):
        raise ValueError("Bias-dependent SQUID inductance must be finite and positive")
    return lj


def branch_terms(f_hz, lj_h, *, delay_s, line_ohm, coupling_f, parallel_f, series_h):
    """Return x,d such that V_tee=i*x*I_J and I_branch=d*I_J, I_J in the inductive arm."""
    w = 2 * np.pi * f_hz
    c, s = np.cos(w * delay_s), np.sin(w * delay_s)
    a, b = w * lj_h, 1 - w**2 * lj_h * parallel_f
    n = a * c + line_ohm * b * s
    d = b * c - a * s / line_ohm
    return n + (w * series_h - 1 / (w * coupling_f)) * d, d


def terminated_bath(kind, lj_h=None, *, delay_s=2e-12, line_ohm=50.,
                    coupling_f=150e-15, parallel_f=0., series_h=0.):
    """Set up the impedance seen through Ce for repeated frequency probes."""
    if kind == "none":
        return lambda f: np.full(np.shape(f), Z0, dtype=complex)
    if kind == "yan":
        return _yan
    delay = _geometry(kind, delay_s, line_ohm, coupling_f, parallel_f, series_h)
    lj = _inductance(lj_h)
    def impedance(f):
        x, d = branch_terms(f, lj, delay_s=delay, line_ohm=line_ohm, coupling_f=coupling_f,
                            parallel_f=parallel_f, series_h=series_h)
        return Z0 * (1j * x) / (Z0 * d + 1j * x)
    return impedance


def bath_impedance(kind, f_hz, lj_h=None, **geometry):
    """Get the bath impedance in ohms."""
    f = np.asarray(f_hz)
    if not np.all(np.isfinite(f) & (np.real(f) > 0)):
        raise ValueError("Require finite frequencies with positive real part in Hz")
    return terminated_bath(kind, lj_h, **geometry)(f)


def inverse_lj(kind, notch_hz, *, delay_s=2e-12, line_ohm=50.,
               coupling_f=150e-15, parallel_f=0., series_h=0.):
    """Find LJ for the requested first notch."""
    delay = _geometry(kind, delay_s, line_ohm, coupling_f, parallel_f, series_h)
    f = np.asarray(notch_hz, dtype=float)
    if not np.all(np.isfinite(f) & (f > 0)):
        raise ValueError("Require positive finite notch frequency")
    w = 2 * np.pi * f
    angle = np.arctan2(1 - w**2 * coupling_f * series_h, w * coupling_f * line_ohm) - w * delay
    if np.any(angle <= 0):
        raise ValueError("Requested fundamental is unreachable with a positive junction inductance")
    return 1 / (w**2 * parallel_f + w / (line_ohm * np.tan(angle)))


def notch_frequency(kind, lj_h, *, delay_s=2e-12, line_ohm=50.,
                    coupling_f=150e-15, parallel_f=0., series_h=0.):
    """Find the first notch from the branch phase."""
    delay = _geometry(kind, delay_s, line_ohm, coupling_f, parallel_f, series_h)
    lj = _inductance(lj_h)
    if delay == 0 and series_h == 0:
        return 1 / (2 * np.pi * np.sqrt(lj * (coupling_f + parallel_f)))
    low, high = np.zeros_like(lj), 1 / np.sqrt(lj * coupling_f)
    for _ in range(53):
        w = (low + high) / 2
        load_phase = np.arctan2(w * lj / line_ohm, 1 - w**2 * lj * parallel_f)
        series_phase = np.arctan2(1 - w**2 * coupling_f * series_h, w * coupling_f * line_ohm)
        below = w * delay + load_phase < series_phase
        low, high = np.where(below, w, low), np.where(below, high, w)
    return (low + high) / (4 * np.pi)


def readout_voltage(read, photons=1.):
    """Use U = Cmode Vrms² at the loaded resonance."""
    return np.sqrt(photons*h*read["fr_hz"]/read["loaded_cmode_f"])


def _load(frequency, ce, bath):
    """Driving-point admittance of the series output capacitor and passive load."""
    iwc = 1j * TAU * frequency * ce
    return iwc / (1 + iwc * bath)


def _probe(frequency):
    f = np.asarray(frequency, dtype=float)
    if not np.all(np.isfinite(f) & (f > 0)):
        raise ValueError("Positive finite probe frequencies in Hz required")
    return f


@dataclass(frozen=True)
class Circuit:
    cq_f: float
    cr_f: float
    cg_f: float
    ce_f: float
    lr_h: float
    gint_s: float = 0.
    dielectric_f: float = 0.

    def __post_init__(self):
        if (not np.all(np.isfinite(tuple(vars(self).values()))) or
                min(self.cg_f, self.ce_f, self.gint_s, self.dielectric_f) < 0 or self.lr_h <= 0 or
                self.cq_f <= self.cg_f or self.cr_f <= self.cg_f + self.ce_f):
            raise ValueError("Require positive physical shunt L,C and nonnegative couplings/loss")

    @classmethod
    def from_targets(cls, n01_ref, *, ec_hz=250e6, fr_hz=7e9, zr_ohm=50.,
                     g_hz=100e6, kappa_ext_hz=5e6, kappa_int_hz=0.):
        """Start with a 50 Ω load and the clamped readout.

        The target g uses the leading capacitive interaction 2e*n01*Cg*Vr_zpf/Cq.
        The output capacitor solves Re[Yout(fr)] = Cr*2pi*kappa_ext_hz.
        Finite loading and polarization shift the actual readout pole slightly.
        """
        if (min(n01_ref, ec_hz, fr_hz, zr_ohm) <= 0 or
                min(g_hz, kappa_ext_hz, kappa_int_hz) < 0):
            raise ValueError("Invalid coupling or calibration scale")
        omega = TAU * fr_hz
        cq = e**2 / (2 * h * ec_hz)
        cr = 1 / (omega * zr_ohm)
        cg = g_hz * h * cq / (2 * e * n01_ref * np.sqrt(hbar * omega / (2 * cr)))
        conductance = TAU * kappa_ext_hz * cr
        if conductance * 50 >= 1:
            raise ValueError("Requested external conductance exceeds the matched bath")
        ce = np.sqrt(conductance / (50 * (1 - 50 * conductance))) / omega
        return cls(cq, cr, cg, ce, zr_ohm / omega, TAU * kappa_int_hz * cr)

    @property
    def fr_hz(self):
        return 1 / (TAU * np.sqrt(self.lr_h * self.cr_f))

    def with_external_cap(self, ce_f):
        """Keep the readout ground cap fixed when changing Ce."""
        return replace(self, ce_f=ce_f, cr_f=self.cr_f + (ce_f - self.ce_f))

    def g_hz(self, n01, fr_hz=None, cmode_f=None):
        """Leading transverse coupling using the charge matrix element and mode voltage."""
        f = self.fr_hz if fr_hz is None else fr_hz
        cap = self.cr_f if cmode_f is None else cmode_f
        return (2 * e * np.asarray(n01) * self.cg_f / (h * self.cq_f)
                * np.sqrt(h * f / (2 * cap)))

    def drive_hz(self, vrms):
        """Local D in Hdrive/h = 2 D n cos(2π fp t)."""
        return np.sqrt(2)*e*vrms*self.cg_f/(h*self.cq_f)

    def internal_conductance(self, f):
        """Readout-node loss in S. dielectric_f = Cparticipating*tan(delta).

        The dielectric term is a local positive-band model with fixed real
        capacitance. Extrapolation over broad bands requires a dispersive model.
        """
        return self.gint_s + TAU*f*self.dielectric_f if self.dielectric_f else self.gint_s

    def _rr(self, f, z):
        # Remove the Ce diagonal once before adding its terminated admittance.
        yout = _load(f, self.ce_f, z)
        resonance = 1j * TAU * self.cr_f * (f - self.fr_hz) * (f + self.fr_hz) / f
        return resonance + self.internal_conductance(f) + (yout - 1j * TAU * f * self.ce_f), yout

    def _oscillator_strength(self, fq, n01):
        # Ratio of actual transition |flux_01|^2 to hbar/(2*Cq*omega_q).
        return 2 * (2 * e * np.asarray(n01))**2 / (h * fq * self.cq_f)

    def decay(self, fq_hz, n01, z_bath_ohm=50.):
        """Weak-loading rates at the bare transition.

        Drive Vq=1. KCL gives Vr=i*omega*Cg/Yrr. The two conductances
        dissipate independently. The reactive self-energy below excludes the
        grounded Cg already counted in Cq. delta_q_hz estimates the Lamb shift.
        """
        fq = _probe(fq_hz)
        if np.any(np.real(z_bath_ohm) < 0):
            raise ValueError("A passive driving-point impedance is required")
        wr_cg = TAU * fq * self.cg_f
        yrr, yout = self._rr(fq, z_bath_ohm)
        transfer2 = np.abs(wr_cg / yrr)**2
        eta = self._oscillator_strength(fq, n01)
        harmonic = transfer2 * yout.real / self.cq_f
        external = harmonic * eta
        internal = transfer2 * self.internal_conductance(fq) * eta / self.cq_f
        lifetime = np.divide(1., external, out=np.full_like(external, np.inf), where=external > 0)
        self_energy = wr_cg**2 / yrr
        coupling = self.g_hz(n01)
        kext = _load(self.fr_hz, self.ce_f, 50.).real / self.cr_f
        with np.errstate(divide="ignore", invalid="ignore"):
            flat = (coupling / (fq - self.fr_hz))**2 * kext
        return dict(gamma_ext_s=external, gamma_int_s=internal, gamma_harmonic_s=harmonic,
                    t1_s=lifetime, g_hz=coupling, gamma_flat_s=flat,
                    y_env_s=1j * wr_cg + self_energy,
                    delta_q_hz=-self_energy.imag * eta / (2 * TAU * self.cq_f))

    def qubit_mode(self, fq_hz, n01, bath=lambda f: 50., *, exact_short=False):
        """Normalize each loss channel by the loaded mode's susceptance slope.

        The 01 susceptibility keeps its bare oscillator strength. Use exact_short
        only for a constructed short at the dressed qubit frequency.
        """
        fq = _probe(fq_hz)
        eta = self._oscillator_strength(fq, n01)
        def susceptance(f):
            yr, _ = self._rr(f, bath(f))
            return (TAU * self.cq_f * (f-fq)*(f+fq)/f
                    + (eta * (TAU*f*self.cg_f)**2 / yr).imag)

        f = fq.copy()
        step = 5e3
        for _ in range(10):
            slope = (susceptance(f+step) - susceptance(f-step))/(2*step)
            correction = susceptance(f)/slope
            f = f - correction
            if np.all(abs(correction) < .01):
                break
        if np.any(abs(correction) > .1) or not np.all(np.isfinite(f)):
            raise ValueError("Qubit-like resonance failed to converge")
        cmode = (susceptance(f+step)-susceptance(f-step))/(4*TAU*step)
        yr, yo = self._rr(f, np.where(exact_short, 0j, bath(f)))
        if np.any(cmode <= 0) or np.any(yo.real < 0):
            raise ValueError("Expected a passive, isolated qubit-like mode")
        transfer2 = eta * abs(TAU*f*self.cg_f/yr)**2
        external = transfer2 * yo.real/cmode
        internal = transfer2 * self.internal_conductance(f)/cmode
        lifetime = np.divide(1., external, out=np.full_like(external, np.inf), where=external>0)
        return dict(fq_loaded_hz=f, gamma_ext_s=external, gamma_int_s=internal, t1_s=lifetime)

    def _resonance(self, fq, bath, polarizability):
        """Find the readout mode and check the fit over one linewidth."""
        def admittance(f):
            yrr, yout = self._rr(f, bath(f))
            if polarizability is not None and self.cg_f:
                yq = 1j * TAU * self.cq_f * (f-fq) * (f+fq) / f
                yrr = yrr + polarizability * (TAU*f*self.cg_f)**2 / yq
            return yrr, yout

        f = np.full(np.shape(fq), self.fr_hz)
        step = self.fr_hz * 1e-6
        for _ in range(12):
            y, _ = admittance(f)
            slope = (admittance(f + step)[0].imag - admittance(f - step)[0].imag) / (2*step)
            with np.errstate(invalid="ignore", divide="ignore"):
                correction = np.clip(y.imag / slope, -.04*self.fr_hz, .04*self.fr_hz)
            f = f - correction
            if np.all(abs(correction) < .02):
                break
        y, yout = admittance(f)
        slope = (admittance(f + step)[0].imag - admittance(f - step)[0].imag) / (2*step)
        cmode = slope / (2*TAU)
        kext = yout.real / (TAU*cmode)
        kint = self.internal_conductance(f) / (TAU*cmode)
        width = kext + kint
        # Inductive energy share of the physical readout in the high-Q mode.
        participation = 1 / ((TAU*f)**2 * self.lr_h * cmode)
        # Across half a linewidth, verify the conductance is flat and B is linear.
        delta = np.maximum(abs(width)/2, step)
        plus, minus = admittance(f+delta)[0], admittance(f-delta)[0]
        scale = np.maximum(abs(slope * delta), 1e-28)
        shape_error = np.maximum(abs(plus - y - 1j*slope*delta),
                                 abs(minus - y + 1j*slope*delta)) / scale
        valid = ((cmode > 0) & (participation > .5) & (abs(y.imag) < abs(slope)*.2)
                 & (shape_error < .1) & (kext >= 0) & (width < .05*f))
        return dict(fr_hz=f, cmode_f=cmode, kappa_ext_hz=kext, kappa_int_hz=kint,
                    kappa_hz=width, participation=participation, valid=valid,
                    shape_error=shape_error)

    def readout(self, fq_hz, bath=lambda f: 50., n01=None):
        """Return the loaded readout and the qubit-clamped embedding mode for χ.

        Frequencies and κ/(2π) are in Hz. At an isolated mode κ = 2G/(dB/dω).
        """
        fq = _probe(fq_hz)
        strength = 1. if n01 is None else self._oscillator_strength(fq, n01)
        uncoupled = self._resonance(fq, bath, None)
        coupled = self._resonance(fq, bath, strength)
        coupled["loaded_cmode_f"] = coupled["cmode_f"]
        coupled["cmode_f"] = uncoupled["cmode_f"]
        coupled["fr_uncoupled_hz"] = uncoupled["fr_hz"]
        coupled["valid"] &= uncoupled["valid"]
        return coupled

    def pole(self, fq_hz, bath=lambda f: 50., *, readout=True, n01=None):
        """Complex Newton cross-check for one linear transition and an analytic complex-f bath.

        Return poles in Hz using exp(-i*omega*t), so -2 Im(f) is linewidth in Hz.
        Internal and external losses both contribute to this pole. Use at isolated modes.
        """
        fq = _probe(fq_hz)
        strength = 1. if n01 is None else self._oscillator_strength(fq, n01)
        def residual(f):
            yr = self._rr(f, bath(f))[0]
            yq = 1j * TAU * self.cq_f * (f-fq)*(f+fq)/f
            mix = strength * (TAU*f*self.cg_f)**2
            return yr + mix/yq if readout else yq + mix/yr

        f = np.asarray(np.full_like(fq, self.fr_hz) if readout else fq, dtype=complex)
        step = self.fr_hz * 1e-6
        for _ in range(18):
            slope = (residual(f+step) - residual(f-step)) / (2*step)
            correction = residual(f) / slope
            f = f - correction
            if np.all(abs(correction) < .00001):
                break
        if not np.all(np.isfinite(f)) or np.any(abs(correction) > .05):
            raise ValueError("Complex pole failed to converge at the chosen mode")
        return np.conj(f)
