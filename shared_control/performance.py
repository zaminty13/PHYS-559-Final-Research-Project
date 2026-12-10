"""Reuse the project shunt-LC response and symmetric SQUID tuning law."""
import numpy as np
from filters.common import inductance
from filters.benchmarks import MISMATCH_HZ, READOUT_BAND_HZ, READOUT_HZ
from filters.fixed_notch.model import analytical
from filters.tunable_notch.squid import notch_frequency, U_MAX

def notch(uf,peak_hz,asymmetry=0.):
    """Scale the original symmetric law or use the asymmetric equilibrium curvature."""
    if peak_hz<=0 or not np.isfinite(peak_hz) or not np.isfinite(asymmetry) or abs(asymmetry)>1:
        raise ValueError("Invalid notch design")
    uf=np.asarray(uf)
    if not np.all(np.isfinite(uf)&(abs(uf)<=U_MAX)):
        raise ValueError("Filter bias outside the adopted |u| <= 0.45 branch")
    if asymmetry==0:
        return peak_hz*(notch_frequency(abs(uf))/notch_frequency(0))
    return peak_hz*np.sqrt(np.hypot(np.cos(np.pi*uf),asymmetry*np.sin(np.pi*uf)))

def power(f,fn,c):
    """Return matched through power using the established ideal shunt topology."""
    p=abs(analytical(f,inductance(np.asarray(fn),c),c)[1])**2
    return np.where(np.asarray(f)==fn,0.,p)

def attenuation(p):
    """Report a genuine ideal zero as infinite positive attenuation."""
    with np.errstate(divide='ignore'):
        return -10*np.log10(p)

def metrics(fq,fn,c):
    """Hold the branch fixed for all probes and distinguish three error experiments."""
    fq, fn = np.broadcast_arrays(np.atleast_1d(fq), np.atleast_1d(fn))
    probes = np.stack((fq, np.full(fn.shape, READOUT_HZ), np.clip(fn, *READOUT_BAND_HZ),
                       fn - MISMATCH_HZ, fn + MISMATCH_HZ, fq - MISMATCH_HZ, fq + MISMATCH_HZ))
    actual, readout, band_min, lower, upper, extra_lower, extra_upper = power(probes, fn, c)
    return dict(actual_power=actual, readout7_power=readout, readout_min_power=band_min,
                imposed_power=np.maximum(lower, upper), additional_power=np.maximum(extra_lower, extra_upper))
