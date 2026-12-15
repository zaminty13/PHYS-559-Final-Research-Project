"""Track the qubit and LC notch on the same current sweep. Fluxes are in units of Φ₀."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from filters.common import (
    CANDIDATE_BAND_HZ, MIN_READOUT_POWER, MISMATCH_HZ, PHI0, READOUT_BAND_HZ, READOUT_HZ, inductance,
)
from filters.lc import NOTCH_HZ, U_MAX, notch_frequency, shunt_analytical
from models.transmon import calibrate

LOW, HIGH = CANDIDATE_BAND_HZ
BUDGETS = (1, 5, 10, 20, 50)  # MHz


@dataclass(frozen=True)
class FluxMap:
    """Filter flux = ratio × qubit flux + offset."""
    ratio: float
    offset: float = 0.

    def __post_init__(self):
        if not np.isfinite([self.ratio, self.offset]).all():
            raise ValueError("Flux map must be finite")

    def filter_flux(self, qubit_flux):
        u = np.asarray(qubit_flux)
        if not np.isfinite(u).all():
            raise ValueError("Nonfinite normalized flux")
        return self.ratio*u + self.offset

    @classmethod
    def from_physical(cls, mq, mf, phi_q0=0., phi_f0=0.):
        """Use mutual inductances in H and offsets in Wb."""
        if not np.isfinite([mq, mf, phi_q0, phi_f0]).all() or mq == 0:
            raise ValueError("Finite parameters and nonzero qubit mutual required")
        r = mf/mq
        return cls(r, (phi_f0-r*phi_q0)/PHI0)


def physical_fluxes(current_a, mq, mf, phi_q0=0., phi_f0=0.):
    """Get both loop fluxes in Wb at the same current."""
    current = np.asarray(current_a)
    if not np.isfinite(current).all() or not np.isfinite([mq, mf, phi_q0, phi_f0]).all():
        raise ValueError("Physical inputs must be finite")
    return mq*current + phi_q0, mf*current + phi_f0


def notch(uf, peak_hz, asymmetry=0.):
    """Get the notch in Hz for symmetric or mismatched junctions."""
    if peak_hz <= 0 or not np.isfinite(peak_hz) or not np.isfinite(asymmetry) or abs(asymmetry) > 1:
        raise ValueError("Invalid notch design")
    uf = np.asarray(uf)
    if not np.all(np.isfinite(uf) & (abs(uf) <= U_MAX)):
        raise ValueError("Filter bias outside the adopted |u| <= 0.45 branch")
    if asymmetry == 0:
        return peak_hz*(notch_frequency(abs(uf))/NOTCH_HZ)
    return peak_hz*np.sqrt(np.hypot(np.cos(np.pi*uf), asymmetry*np.sin(np.pi*uf)))


def power(f, fn, c):
    """An ideal shunt short gives exactly zero through power."""
    p = abs(shunt_analytical(f, inductance(np.asarray(fn), c), c)[1])**2
    return np.where(np.asarray(f) == fn, 0., p)


def attenuation(p):
    """An exact transmission zero gives infinite rejection."""
    with np.errstate(divide='ignore'):
        return -10*np.log10(p)


def metrics(fq, fn, c):
    """Keep the bias fixed. Measure mismatch around both the notch and the qubit."""
    fq, fn = np.broadcast_arrays(np.atleast_1d(fq), np.atleast_1d(fn))
    probes = np.stack((fq, np.full(fn.shape, READOUT_HZ), np.clip(fn, *READOUT_BAND_HZ),
                       fn - MISMATCH_HZ, fn + MISMATCH_HZ, fq - MISMATCH_HZ, fq + MISMATCH_HZ))
    actual, readout, band_min, lower, upper, extra_lower, extra_upper = power(probes, fn, c)
    return dict(actual_power=actual, readout7_power=readout, readout_min_power=band_min,
                imposed_power=np.maximum(lower, upper), additional_power=np.maximum(extra_lower, extra_upper))


def rms_error(fq, delta):
    """Integrate in increasing qubit frequency, even though the flux sweep runs downhill."""
    return np.sqrt(np.trapezoid(delta[::-1]**2, fq[::-1]) / (fq[0]-fq[-1]))


@dataclass(frozen=True)
class Trial:
    """Keep the hardware and calibration fixed for a sweep."""
    label: str
    c: float
    peak: float
    ratio: float = 1.
    offset: float = 0.
    dq: float = 0.
    df: float = 0.
    independent: bool = False

    def __post_init__(self):
        if not np.isfinite([self.c, self.peak, self.ratio, self.offset, self.dq, self.df]).all():
            raise ValueError("Trial parameters must be finite")
        if min(self.c,self.peak)<=0 or abs(self.df)>=1 or abs(self.dq)>=1:
            raise ValueError("Positive tunable design required")


class Study:
    """Restrict the sweep to the overlap of both tuning ranges."""
    def __init__(self, case):
        self.case=case
        self.q=calibrate(d=case.dq)
        self.map=FluxMap(case.ratio,case.offset)
        lo,hi=0.,self.q.inverse(LOW)
        if hi is None:
            hi=U_MAX
        if case.independent:
            # Use only the monotone positive branch.
            fmax=case.peak
            fmin=notch(U_MAX,case.peak,case.df)
            if fmax<self.q.frequency(hi) or fmin>self.q.frequency(lo):
                raise ValueError("No reachable reference frequencies")
            lo=max(lo,self.q.inverse(fmax) or 0.)
            if fmin>self.q.frequency(hi):
                hi=self.q.inverse(fmin)
        elif case.ratio:
            ends=sorted((s-case.offset)/case.ratio for s in (-U_MAX,U_MAX))
            lo,hi=max(lo,ends[0]),min(hi,ends[1])
        elif abs(case.offset)>U_MAX:
            raise ValueError("No reachable filter bias")
        if hi<=lo:
            raise ValueError("No continuous tuning interval")
        self.bounds=lo,hi

    def _frequencies(self, u):
        """Skip RF probes when solving for tracking thresholds."""
        u=np.atleast_1d(u)
        if np.any((u<self.bounds[0])|(u>self.bounds[1])):
            raise ValueError("Outside selected joint branch")
        e0,e1,_,qslope=np.array([self.q.spectrum(float(x)) for x in u]).T
        fq=e1-e0
        c=self.case
        if c.independent:
            fn=fq.copy()
            cos2=np.clip(((fq/c.peak)**4-c.df**2)/(1-c.df**2),0,1)
            uf=np.arccos(np.sqrt(cos2))/np.pi
            fslope=qslope.copy()
        else:
            uf=np.clip(self.map.filter_flux(u),-U_MAX,U_MAX)
            fn=notch(uf,c.peak,c.df)
            fslope=-c.peak*c.ratio*np.pi*(1-c.df**2)*np.sin(2*np.pi*uf)/(4*(fn/c.peak)**3)
        delta=fn-fq
        return dict(uq=u, uf=uf, fq_hz=fq, fn_hz=fn, delta_hz=delta, abs_error_hz=abs(delta),
                    q_slope_hz_per_u=qslope, n_slope_hz_per_u=fslope,
                    slope_difference_hz_per_u=fslope-qslope)

    def points(self, u):
        data = self._frequencies(u)
        qslope, fslope = data["q_slope_hz_per_u"], data["n_slope_hz_per_u"]
        observables = metrics(data["fq_hz"], data["fn_hz"], self.case.c)
        ratios = np.divide(fslope, qslope, out=np.full_like(fslope, np.nan), where=qslope != 0)
        data.update(slope_ratio_n_over_q=ratios,
                    quartic_delta_hz=data["fn_hz"] - self.q.approximate(data["uq"]),
                    actual_attenuation_db=attenuation(observables["actual_power"]), **observables)
        return data

    def scalar(self, u, key):
        if key in ("delta_hz", "abs_error_hz", "fn_hz", "slope_difference_hz_per_u"):
            return float(self._frequencies(u)[key][0])
        return float(self.points(u)[key][0])

    def summarize(self, count=513):
        """Refine extrema and weight coverage by frequency span."""
        if count<9:
            raise ValueError("At least nine points required")
        u=np.linspace(*self.bounds,count)
        data=self.points(u)
        def extremum(key,maximum):
            sign=-1 if maximum else 1
            v=sign*data[key]
            candidates=[(v[i],u[i]) for i in [0,-1]]
            for i in np.flatnonzero((v[1:-1]<=v[:-2])&(v[1:-1]<v[2:]))+1:
                sol=minimize_scalar(lambda x:sign*self.scalar(x,key),bounds=(u[i-1],u[i+1]),
                                    method='bounded',options={'xatol':1e-14})
                candidates.append((sol.fun,sol.x))
            value,where=min(candidates)
            return sign*value,where
        c=self.case
        fq=data['fq_hz']
        top,bottom=fq[0],fq[-1]
        full=bottom<=LOW+.01 and top>=HIGH-.01
        eps,where=extremum('abs_error_hz',True)
        rms = rms_error(fq, data["delta_hz"])
        minfn,_=extremum('fn_hz',False)
        maxfn,_=extremum('fn_hz',True)
        row=dict(case=c.label,cap_f=c.c,peak_hz=c.peak,ratio=None if c.independent else c.ratio,
                 offset=None if c.independent else c.offset,dq=c.dq,df=c.df,
                 accessible_q_low_hz=bottom,accessible_q_high_hz=top,
                 paired_n_low_hz=minfn,paired_n_high_hz=maxfn,
                 max_abs_error_hz=eps,rms_error_hz=rms,u_max_error=where,
                 fq_max_error_hz=self.q.frequency(where),full_qubit_band=full)
        for key,maximum,out in [('actual_power',True,'actual_db'),('imposed_power',True,'imposed_db'),
                               ('additional_power',True,'additional_db'),('readout_min_power',False,'readout_min')]:
            v,loc=extremum(key,maximum)
            row[out]=float(attenuation(v)) if maximum else v
            row['uq_'+out]=loc
        # Include extrema so a narrow threshold crossing isn’t skipped.
        nodes=list(u)
        s=data['slope_difference_hz_per_u']
        for i in np.flatnonzero(s[:-1]*s[1:]<0):
            nodes.append(brentq(lambda x:self.scalar(x,'slope_difference_hz_per_u'),u[i],u[i+1]))
        nodes=np.unique(nodes)
        errors = data['delta_hz'] if len(nodes) == len(u) else self._frequencies(nodes)['delta_hz']
        for budget in BUDGETS:
            tol=budget*1e6
            cuts=[u[0],u[-1]]
            for threshold in (-tol,tol):
                v=errors-threshold
                cuts.extend(nodes[v==0])
                for i in np.flatnonzero(v[:-1]*v[1:]<0):
                    cuts.append(brentq(lambda x:self.scalar(x,'delta_hz')-threshold,nodes[i],nodes[i+1],xtol=1e-14))
            cuts=np.unique(cuts)
            length=sum(self.q.frequency(a)-self.q.frequency(b) for a,b in zip(cuts,cuts[1:])
                       if abs(self.scalar((a+b)/2,'delta_hz'))<=tol)
            row[f'coverage_{budget}mhz']=float(np.clip(length/(HIGH-LOW),0,1))
        row['tracking_pass'] = bool(full and eps <= MISMATCH_HZ)
        row['readout_pass'] = bool(full and row['readout_min'] >= MIN_READOUT_POWER)
        row['both']=row['tracking_pass'] and row['readout_pass']
        return row,data


def trials():
    """Include a 5 GHz match of both the frequency and its flux slope."""
    q=calibrate()
    ref=q.inverse(5e9)
    slope=q.spectrum(ref)[3]
    def logarithmic_slope(r):
        return -np.pi*r*np.tan(np.pi*r*ref)/2-slope/5e9
    local=brentq(logarithmic_slope,.8,1.2)
    peak=5e9/notch(local*ref,1.)
    cases=[Trial('A-original',1e-12,5e9),Trial('B-equal',1e-12,HIGH)]
    cases.extend(Trial(f'C-r{r:g}',1e-12,HIGH,r) for r in (.98,1.015,1.02,1.025,1.04))
    cases.append(Trial('C-anchor5',1e-12,5e9/notch(ref,1.)))
    cases.append(Trial('C-local5',1e-12,peak,local))
    cases.extend(Trial(f'D-b{b:g}',1e-12,HIGH,1.,b) for b in (-.004,.002,.004,.0055,.008))
    cases.extend([Trial('E-equal',150e-15,HIGH),Trial('E-r1.02',150e-15,HIGH,1.02),
                  Trial('E-r1.025',150e-15,HIGH,1.025),Trial('E-offset',150e-15,HIGH,1.,.0055),
                  Trial('E-local5',150e-15,peak,local),
                  Trial('E-qAsym',150e-15,HIGH,1.02,dq=.15),
                  Trial('E-bothAsym',150e-15,HIGH,1.02,dq=.15,df=.15),
                  Trial('F-retuned',150e-15,HIGH,independent=True)])
    return cases
