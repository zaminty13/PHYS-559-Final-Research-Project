"""Compare measurement-induced transitions at matched occupation, field or line power."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.constants import h
from scipy.special import j0

from filters.cpw import reference_design
from filters.reporting import broadcast_rows, write_csv
from models.transmon import calibrate, State, state

from .circuit import readout_voltage, notch_frequency, terminated_bath, Circuit, TAU
from .fabrication import combined_sweep
from .leakage import emission, pulse_escape
from .nonlinear import drive_field
from .plotting import final_figures
from .redesign import Design, candidates, geometry
from .resonances import catalog, conditional_field, crossing
from .study import matched_circuit, settings

# Equivalent occupation refers to a 7 GHz, 50 Ω mode with 5 MHz external linewidth.
F_REF = 7e9
V_REF = np.sqrt(h*F_REF*TAU*F_REF*50)
P_REF = h*F_REF*TAU*5e6/4
N_VALUES = (0., 1., 2., 5., 10., 20.)
CHARGES = (0., .125, .25, .375, .5)


@dataclass(frozen=True)
class Hardware:
    case: str
    circuit: Circuit
    ratio: float
    peak_hz: float
    design: Design | None = None

    def operating_point(self, u, s):
        if self.design is not None:
            d = self.design
            kind, lj, geo = "cpw", d.inductance(u), d.geometry
        else:
            kind, lj, *_ = settings(self.circuit,self.case,s,u,self.ratio,self.peak_hz)
            geo = geometry(150,0,2 if kind=="cpw" else 0,50,0) if lj is not None else {}
        bath = terminated_bath(kind,lj,**geo)
        ro = self.circuit.readout(s.fq_hz,bath,n01=s.n01)
        if not np.all(ro["valid"]):
            raise ValueError(f"Unresolved readout mode for {self.case}")
        return ro,kind,lj,geo

    def field(self, u, s, n, match, *, details=False):
        """Match photons, local voltage or incident power at the 50 Ω port."""
        c = self.circuit
        ro,kind,lj,geo = self.operating_point(u,s)
        fp = ro["fr_hz"]
        v1 = readout_voltage(ro)
        if match == "occupation":
            vr = v1*np.sqrt(n)
        elif match == "local":
            vr,fp = np.full_like(fp,V_REF*np.sqrt(n)),np.full_like(fp,F_REF)
        elif match == "power":
            vr = v1*np.sqrt(n*P_REF*4*ro["kappa_ext_hz"]/(h*fp*TAU*ro["kappa_hz"]**2))
        else:
            raise ValueError("Unknown drive normalization")

        # The local-drive comparison holds both voltage and tone fixed.
        if details or match == "power":
            phase = np.zeros_like(fp)
            if lj is not None:
                cells = self.design.count if self.design else 1
                for _ in range(6):
                    phase,pin = drive_field(c,s,fp,vr,lj,geo,cells)
                    if match != "power" or n==0 or np.allclose(pin,n*P_REF,rtol=1e-9,atol=0):
                        break
                    vr = vr*np.sqrt(n*P_REF/pin)
                else:
                    raise ValueError("Incident-power iteration failed")
            else:
                # A lossless reciprocal network with a single matched line has
                # Norton drive current 2 sqrt(Pin Re Yout). Include qubit polarization.
                y,yo = c._rr(fp,terminated_bath(kind)(fp))
                yq = 1j*TAU*c.cq_f*(fp-s.fq_hz)*(fp+s.fq_hz)/fp
                y += c._oscillator_strength(s.fq_hz,s.n01)*(TAU*fp*c.cg_f)**2/yq
                pin = abs(vr*y)**2/(4*yo.real)
        drive = c.drive_hz(vr)
        if not details:
            return fp,drive
        shift = np.full_like(fp,np.nan)
        probe = None
        if lj is not None:
            probe = lj/j0(phase)
            shift = notch_frequency(kind,probe,**geo)-notch_frequency(kind,lj,**geo)
        return dict(occupation=(vr/v1)**2,vrms_v=vr,incident_w=pin,phase_rad=phase,
                    shift_hz=shift,fr_hz=ro["fr_hz"],width_hz=ro["kappa_hz"],
                    pump_hz=fp,drive_hz=drive), (kind,probe,geo)


def hardware(designs):
    q = calibrate()
    u = q.inverse(5e9)
    s = state(q,u,9)
    base = Circuit.from_targets(s.n01,kappa_int_hz=5000.)
    target = base.readout(s.fq_hz,n01=s.n01)["kappa_ext_hz"]
    _,actuator,peak = reference_design()
    r = actuator.ratio
    cases = {}
    for case in ("none","lc_shared","cpw_shared","cpw_independent","yan"):
        c = matched_circuit(base,case,s,u,r,peak,target)
        cases[case] = Hardware(case,c,r,peak)
    for case,d in designs.items():
        cases[case] = Hardware(case,d.circuit,d.ratio,peak,d)
    return cases


def centers(cases):
    """Use ng=0 for all loads and sweep charge on four of them."""

    q0 = calibrate()
    rows, common = [], {}
    for case,device in cases.items():
        charges = CHARGES if case in ("none","yan","single","single_800") else (0.,)
        for ng in charges:
            q = replace(q0,ng=ng)
            scans = [("occupation",n) for n in N_VALUES]
            if ng==0.:
                scans.extend([("local",10.),("power",10.)])
            for match,n in scans:
                def drive(u,s):
                    return device.field(u,s,n,match)
                # All devices have the same Cg/Cq and see exactly this local tone.
                if match=="local" and n in common:
                    center = common[n]
                else:
                    center = crossing(q,drive)
                    if match=="local":
                        common[n] = center
                if center is None:
                    raise ValueError(f"Cannot bracket the six-level transition for {case}, ng={ng}")
                u = center["uq"]
                point,_ = device.field(u,state(q,u,15),n,match,details=True)
                rows.append(dict(case=case,ng=ng,match=match,reference_n=n,**(center|point)))
    return rows


def radiation(out, cases, rows):
    """Reevaluate the specified drive normalization at each bias, including the flank."""
    q0 = calibrate()
    data = []
    for row in rows:
        case,n,ng = row["case"],row["reference_n"],row["ng"]
        q = replace(q0,ng=ng)
        device = cases[case]
        probes = [row["fq_hz"],row["fq_hz"]+10e6,5e9,5.314141672e9]
        u = np.array([q.inverse(f) for f in probes])
        s = state(q,u,15)
        point,bath_args = device.field(u,s,n,row["match"],details=True)
        y = emission(device.circuit,s,point["pump_hz"],point["drive_hz"],*bath_args)
        resolved = y["overlap"]>.5
        # Rates near κ call the Markov approximation into question.
        width_ratio = y["escape_s"]/(TAU*point["width_hz"])
        fields = dict(probe=["center","center_plus_10MHz","5GHz","common_flank"],
                      fq_hz=s.fq_hz,**point,**y,assigned=resolved,
                      stark_hz=np.where(resolved,y["gap_hz"]-s.fq_hz,np.nan),
                      escape_over_kappa=width_ratio)
        data.extend(broadcast_rows(fields,case=case,ng=ng,match=row["match"],reference_n=n))
    write_csv(out/"emission.csv",data)
    return data


def pulses(out,rows):
    """Bare leakage at plateau end and after ramp-down. Freeze the waveform at +10 MHz."""
    q0 = calibrate()
    trajectories = []
    holds = np.array([0,700,1400,2800,4200,5600])
    for envelope in ("sin2","sin4"):
        selected = [r for r in rows if envelope=="sin2" or
                    (r["ng"]==0 and r["match"]=="occupation" and r["reference_n"] in (1,10))]
        jobs = [(r,df) for r in selected for df in (0.,10e6)]
        # Group identical local-field problems, including the ideal uniform array.
        inputs, unique, inverse = [], {}, []
        for r,df in jobs:
            key = (r["ng"],float(r["fq_hz"]+df),float(r["pump_hz"]),float(r["drive_hz"]))
            if key not in unique:
                unique[key] = len(inputs)
                q = replace(q0,ng=r["ng"])
                inputs.append((state(q,q.inverse(key[1]),15),key[2],key[3]))
            inverse.append(unique[key])
        s = State(np.stack([i[0].levels_hz for i in inputs]),np.stack([i[0].charge for i in inputs]))
        fp = np.array([i[1] for i in inputs])
        drive = np.array([i[2] for i in inputs])
        top,end = pulse_escape(s,fp,drive,holds,ramp=320,steps=128,envelope=envelope,during=True)
        for (r,df),i in zip(jobs,inverse,strict=True):
            trajectories.extend(broadcast_rows(dict(plateau_cycles=holds,plateau_s=holds/fp[i],
                p_during=top[:,i],p_after=end[:,i]),case=r["case"],ng=r["ng"],match=r["match"],
                reference_n=r["reference_n"],fq_hz=r["fq_hz"]+df,offset_hz=df,
                pump_hz=fp[i],drive_hz=drive[i],ramp_s=320/fp[i],envelope=envelope))
    write_csv(out/"pulses.csv",trajectories)
    return trajectories


def feedback(out,cases,rows):
    """Keep the input power from the ground-state calibration."""
    q = calibrate()
    results = []
    for row in rows:
        if row["match"]!="occupation" or row["ng"]!=0 or row["reference_n"]!=10:
            continue
        device = cases[row["case"]]
        for label,fq in (("5GHz",5e9),("center",float(row["fq_hz"])),("flank",row["fq_hz"]+10e6)):
            u = q.inverse(fq)
            s = state(q,u,13)
            point,_ = device.field(u,s,10.,"occupation",details=True)
            g = point["drive_hz"]/np.sqrt(10.)
            response = conditional_field(s,point["pump_hz"],g,point["width_hz"],10.)
            results.append(dict(case=row["case"],probe=label,fq_hz=fq,pump_hz=point["pump_hz"],
                incident_w=point["incident_w"],prescribed_n=10.,**response))
    write_csv(out/"conditional_readout.csv",results)


def refinement(out,cases,rows,trajectories):
    """Independently refine the center and time integration at each sampled charge."""
    selected = [r for r in rows if r["case"] in ("single","single_800")
                and r["match"]=="occupation" and r["reference_n"]==10]
    prior = {(r["case"],r["ng"]):r["p_after"] for r in trajectories if r["plateau_cycles"]==2800
             and r["reference_n"]==10 and r["match"]=="occupation"
             and r["offset_hz"]==0 and r["envelope"]=="sin2"}
    results, specs = [], []
    for row in selected:
        q = replace(calibrate(),ng=row["ng"])
        device = cases[row["case"]]
        fine = crossing(q,lambda u,s: device.field(u,s,10.,"occupation"),levels=17,harmonics=9)
        specs.append(state(q,fine["uq"],17))
        results.append(dict(case=row["case"],ng=q.ng,center_change_hz=fine["fq_hz"]-row["fq_hz"],
            gap_change_hz=fine["gap_hz"]-row["gap_hz"],coarse_after=prior[row["case"],q.ng],
            **fine))
    s = State(np.stack([i.levels_hz for i in specs]),np.stack([i.charge for i in specs]))
    fp = np.array([r["pump_hz"] for r in results])
    drive = np.array([r["drive_hz"] for r in results])
    fine_end = pulse_escape(s,fp,drive,[2800],steps=256)[0]
    for r,end in zip(results,fine_end,strict=True):
        r.update(fine_after=end,change_after=end-r["coarse_after"])
    write_csv(out/"convergence.csv",results)


def run(out):

    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    designs = candidates()
    cases = hardware(designs)
    rows = centers(cases)
    write_csv(out/"resonance_comparison.csv",rows)
    catalog(out)
    rates = radiation(out,cases,rows)
    feedback(out,cases,rows)
    trajectories = pulses(out,rows)
    refinement(out,cases,rows,trajectories)
    combined_sweep(out, designs)
    final_figures(out,cases,rows,trajectories,rates)
