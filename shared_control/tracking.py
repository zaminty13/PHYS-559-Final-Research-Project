"""Compare physically paired frequencies along one continuous qubit branch."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from models.transmon import calibrate
from .actuator import FluxMap
from .performance import notch,metrics,attenuation
from filters.tunable_notch.squid import U_MAX
from filters.benchmarks import CANDIDATE_BAND_HZ, MIN_READOUT_POWER, MISMATCH_HZ

LOW, HIGH = CANDIDATE_BAND_HZ
BUDGETS=(1,5,10,20,50)

@dataclass(frozen=True)
class Trial:
    """Hold hardware and calibration fixed during one sweep."""
    label: str
    c: float
    peak: float
    ratio: float=1.
    offset: float=0.
    dq: float=0.
    df: float=0.
    independent: bool=False

    def __post_init__(self):
        """Check a proposed design before inversion or reporting."""
        if not np.isfinite([self.c,self.peak,self.ratio,self.offset,self.dq,self.df]).all():
            raise ValueError("Trial parameters must be finite")
        if min(self.c,self.peak)<=0 or abs(self.df)>=1 or abs(self.dq)>=1:
            raise ValueError("Positive tunable design required")


class Study:
    """Intersect the target band and two actuator domains before computing statistics."""
    def __init__(self,case):
        self.case=case
        self.q=calibrate(d=case.dq)
        self.map=FluxMap(case.ratio,case.offset)
        lo,hi=0.,self.q.inverse(LOW)
        if hi is None:
            hi=U_MAX
        if case.independent:
            # Invert the notch at each reachable frequency on its own positive branch.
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

    def points(self,u):
        """Evaluate frequencies, slopes and port responses at the very same bias."""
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
        observables=metrics(fq,fn,c.c)
        ratios=np.divide(fslope,qslope,out=np.full_like(fslope,np.nan),where=qslope!=0)
        return dict(uq=u,uf=uf,fq_hz=fq,fn_hz=fn,delta_hz=delta,abs_error_hz=abs(delta),
                    q_slope_hz_per_u=qslope,n_slope_hz_per_u=fslope,
                    slope_difference_hz_per_u=fslope-qslope,slope_ratio_n_over_q=ratios,
                    quartic_delta_hz=fn-self.q.approximate(u),
                    actual_attenuation_db=attenuation(observables['actual_power']),**observables)

    def scalar(self,u,key):
        """Evaluate one observable for an adaptive scalar search."""
        return float(self.points(u)[key][0])

    def summarize(self,count=513):
        """Refine extrema and threshold crossings, weighting by ordinary qubit frequency."""
        if count<9:
            raise ValueError("At least nine points required")
        u=np.linspace(*self.bounds,count)
        data=self.points(u)
        def extremum(key,maximum):
            """Bracket sampled local extrema, then refine with bounded scalar searches."""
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
        rms=np.sqrt(np.trapezoid(data['delta_hz'][::-1]**2,fq[::-1])/(top-bottom))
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
        # Add signed-error stationary points before solving each threshold crossing.
        nodes=list(u)
        s=data['slope_difference_hz_per_u']
        for i in np.flatnonzero(s[:-1]*s[1:]<0):
            nodes.append(brentq(lambda x:self.scalar(x,'slope_difference_hz_per_u'),u[i],u[i+1]))
        nodes=np.unique(nodes)
        errors = data['delta_hz'] if len(nodes) == len(u) else self.points(nodes)['delta_hz']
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
    """Specify one-factor trials plus a local value-and-slope match at 5 GHz."""
    q=calibrate()
    ref=q.inverse(5e9)
    slope=q.spectrum(ref)[3]
    def logarithmic_slope(r):
        """Vary the constant ratio while matching the 5 GHz anchor by amplitude."""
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
