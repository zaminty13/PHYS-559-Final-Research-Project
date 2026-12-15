"""Shared-current redesign. All capacitances are SI and all frequencies ordinary Hz."""
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.constants import e, h
from scipy.optimize import brentq

from filters.common import Z0
from filters.cpw import PHI_REDUCED, reference_design
from filters.reporting import broadcast_rows, write_csv
from models.transmon import calibrate, state

from . import fabrication, leakage, loss, nonlinear
from .circuit import readout_voltage, inverse_lj, notch_frequency, terminated_bath, Circuit, TAU
from .plotting import redesign_figures
from .resonances import line_emission
from .study import CASES, matched_circuit, settings, evaluate, TARGETS_S, intervals, mismatch_windows


@dataclass(frozen=True)
class Design:
    """Effective series termination. Each identical cell has LJ/N and N times Cp."""
    geometry: dict
    lj0: float
    ratio: float
    count: int
    circuit: Circuit
    offset: float = 0.

    def inductance(self, uq):
        uf = self.ratio*np.asarray(uq) + self.offset
        if np.any(abs(uf) > .45):
            raise ValueError("Beyond selected SQUID operating lobe")
        return self.lj0/np.cos(np.pi*uf)


def geometry(cs_ff, cp_ff, delay_ps, z, ls_nh):
    return dict(coupling_f=cs_ff*1e-15, parallel_f=cp_ff*1e-15,
                delay_s=delay_ps*1e-12, line_ohm=z, series_h=ls_nh*1e-9)


def match(base, ref, ur, geo, lj0, ratio):
    """Match Ce at 5 GHz with the same ground caps."""
    target = base.readout(ref.fq_hz, n01=ref.n01)["kappa_ext_hz"]
    bath = terminated_bath("cpw", lj0/np.cos(np.pi*ratio*ur), **geo)
    def error(ff):
        ro = base.with_external_cap(ff*1e-15).readout(ref.fq_hz, bath, n01=ref.n01)
        return float(ro["kappa_ext_hz"] - target) if ro["valid"] else np.nan
    ff = brentq(error, 5., 32., xtol=1e-10)
    if abs(error(ff)) > 1:
        raise ValueError("No continuous linewidth match")
    return base.with_external_cap(ff*1e-15)


def candidates():
    """Use calibrated low-power values and the same flux in every cell."""
    q = calibrate()
    ur = q.inverse(5e9)
    ref = state(q, ur)
    base = Circuit.from_targets(ref.n01, kappa_int_hz=5e3)
    _, actuator, peak = reference_design()
    def design(geo, f0, ratio):
        lj0 = inverse_lj("cpw", f0, **geo)
        return Design(geo, lj0, ratio, 1, match(base, ref, ur, geo, lj0, ratio))

    original = design(geometry(150, 40, 2, 50, 0), peak, actuator.ratio)
    single = design(geometry(600, 100, 10, 35, 0), 5.5e9, 1.145)
    wide = design(geometry(800, 200, 10, 35, 0), 5.5e9, 1.187)
    return {"original_40fF": original, "single": single, "array": replace(single,count=4),
            "single_800": wide}


def local_scales(design, uq):
    """Clamped fundamental. For N identical cells each sees 1/N of the total phase.

    The in-phase quadratic stiffness is EJ,cell/N. Summing the N local
    fourth powers gives Kerr/h = −N (EJ,cell/h) φ_cell,zpf^4 / 2.
    Internal differential modes of the chain are examined separately.
    """
    n, geo = design.count, design.geometry
    lj = design.inductance(uq)
    fn = notch_frequency("cpw", lj, **geo)
    p = nonlinear.branch_participation(fn, lj, geo)
    ej = n*PHI_REDUCED**2/(h*lj)
    variance = p*fn/(2*n*ej)
    cp = n*geo["parallel_f"]
    return dict(notch_hz=fn, participation=p, cell_ej_hz=ej, phase_zpf_rad=np.sqrt(variance),
                cell_ej_ec_local=2*h*ej*cp/e**2, cell_plasma_hz=1/(TAU*np.sqrt(lj*cp/n)),
                kerr_hz=-n*ej*variance**2/2, modal_cell_cap_f=n**2/(lj*p*(TAU*fn)**2))


def higher_zero(lj, geo):
    """Next clamped short. The two atan2 phase branches are continuous above the first."""
    def phase(f):
        w = TAU*f
        theta = np.arctan2(w*lj/geo["line_ohm"], 1-w*w*lj*geo["parallel_f"])
        series = np.arctan2(1-w*w*geo["series_h"]*geo["coupling_f"],
                            w*geo["coupling_f"]*geo["line_ohm"])
        return theta + w*geo["delay_s"] - series - np.pi
    return brentq(phase, 0., 1/geo["delay_s"])


def metrics(d, s, uq):
    geo = d.geometry
    m = local_scales(d, uq)
    lj = d.inductance(uq)
    y = evaluate(d.circuit, "cpw", s, lj, geometry=geo)
    # Illustrative constant process Cbar/Ic = 0.10 fF/nA. Excess C is engineered.
    ic = d.count*PHI_REDUCED/d.lj0
    cp = d.count*geo["parallel_f"]
    return dict(**geo, count=d.count, lj0_h=d.lj0, mutual_ratio=d.ratio,
                cell_ic0_a=ic, cell_barrier_f=ic*1e-7, cell_shunt_f=cp-ic*1e-7,
                ce_f=d.circuit.ce_f, linear_h=geo["series_h"]+geo["line_ohm"]*geo["delay_s"],
                max_flux=max(d.ratio*uq+d.offset),
                available_span_hz=notch_frequency("cpw", d.lj0, **geo)
                - notch_frequency("cpw", d.lj0/np.cos(np.pi*.45), **geo),
                next_short_min_hz=higher_zero(max(lj),geo),
                min_p=min(m["participation"]), max_p=max(m["participation"]),
                max_zpf_rad=max(m["phase_zpf_rad"]), min_ej_ec_local=min(m["cell_ej_ec_local"]),
                min_cell_ej_hz=min(m["cell_ej_hz"]), min_plasma_hz=min(m["cell_plasma_hz"]),
                max_abs_kerr_hz=max(abs(m["kerr_hz"])),
                max_abs_delta_hz=max(abs(m["notch_hz"]-s.fq_hz)),
                max_abs_loaded_delta_hz=max(abs(m["notch_hz"]-y["fq_loaded_hz"])),
                min_t1_s=min(y["t1_s"]), min_two_channel_s=min(y["two_channel_t1_s"]),
                min_ext_hz=min(y["kappa_ext_hz"]), max_ext_hz=max(y["kappa_ext_hz"]),
                readout_pass=bool(all(y["readout_ok"])),
                feasible=bool(all(y["readout_ok"]) and min(y["t1_s"]) >= .01 and cp>=ic*1e-7))


def pareto(rows):
    """Minimize projected Kerr and required flux while maximizing worst protection."""
    costs = np.array([[r["max_abs_kerr_hz"],r["max_flux"],-r["min_t1_s"]] for r in rows])
    ok = np.array([r["feasible"] for r in rows])
    # Keep the original front visible when also rewarding plasma-frequency headroom.
    extended = np.column_stack((costs, [-r["min_plasma_hz"] for r in rows]))
    for key, objectives in (("pareto",costs), ("pareto_with_plasma",extended)):
        for row, point in zip(rows, objectives, strict=True):
            dominates = np.all(objectives <= point, axis=1) & np.any(objectives < point, axis=1)
            row[key] = row["feasible"] and not np.any(ok & dominates)


def explore(out, designs, q):
    """Calibrate a peak and a fixed slope per geometry. Only Ce matches the readout.

    First choose the ratio minimizing the worst external rate on a fixed-Ce,
    65-bias grid. Compare candidates at individually matched Ce over 257 biases.
    """
    uq = np.linspace(0., q.inverse(4.5e9), 257)
    s = state(q, uq)
    ur = q.inverse(5e9)
    ref = state(q, ur)
    base = Circuit.from_targets(ref.n01, kappa_int_hz=5e3)
    rows, rejected = [], []
    for params in product((150,250,400,600,800), (40,100,200), (2,5,10,20),
                          (35,50,75), (0.,.3,.6,1.2)):
        geo = geometry(*params)
        try:
            lj0, low = inverse_lj("cpw", np.array([5.5e9,4.5e9]), **geo)
        except ValueError:
            rejected.append(dict(**geo, reason="positive LJ cannot reach peak"))
            continue
        center = np.arccos(lj0/low)/(np.pi*uq[-1])
        ratios = np.round(center,3) + np.arange(-20,41)*.002
        ratios = ratios[ratios*uq[-1] <= .45]
        if not len(ratios):
            rejected.append(dict(**geo, reason="flux lobe exhausted"))
            continue
        lj = lj0/np.cos(np.pi*ratios[:,None]*uq[::4])
        bath = terminated_bath("cpw", lj, **geo)
        rates = base.qubit_mode(s.fq_hz[::4], s.n01[::4], bath)["gamma_ext_s"]
        ratio = ratios[np.argmin(np.max(rates,axis=1))]
        try:
            circuit = match(base, ref, ur, geo, lj0, ratio)
        except ValueError:
            rejected.append(dict(**geo, reason="no valid 5–32 fF match in bracket"))
            continue
        rows.append(metrics(Design(geo,lj0,ratio,1,circuit),s,uq))
    pareto(rows)
    write_csv(out/"geometry_scan.csv",rows)
    write_csv(out/"excluded_geometries.csv",rejected)
    selected = [dict(design=key, **metrics(d,s,uq)) for key,d in designs.items()]
    write_csv(out/"selected.csv",selected)
    return rows, selected


def chain_load(design, lj, ground_f, spread=0.):
    """Ladder from the grounded end. Each interior island sees a stray capacitor.

    spread is a deterministic end-to-end gradient of applied flux, relative to
    nominal. The recurrence carries numerator and denominator through opens.
    """
    geo, n = design.geometry, design.count
    uf = np.arccos(np.clip(design.lj0/lj,0,1))/np.pi
    cells = [design.lj0/(n*np.cos(np.pi*uf*(1+spread*x))) for x in np.linspace(-1,1,n)]
    def load(f):
        w = TAU*f
        num, den = 0., 1.
        for i, cell in enumerate(cells):
            if i:
                den = den - w*ground_f*num
            b = 1 - w**2*cell*n*geo["parallel_f"]
            num, den = b*num + w*cell*den, b*den
        z = geo["line_ohm"]
        c, t = np.cos(w*geo["delay_s"]), np.sin(w*geo["delay_s"])
        num, den = num*c + z*den*t, den*c - num*t/z
        x = num + (w*geo["series_h"] - 1/(w*geo["coupling_f"]))*den
        return 1j*Z0*x/(Z0*den + 1j*x)
    return load


def internal_mode_hz(n, lj, cp, ground):
    """Lowest differential resonance for identical cells and both end nodes clamped."""
    if n == 1:
        return np.nan
    eigenvalue = 4*np.sin(np.pi/(2*n))**2
    return 1/(TAU*np.sqrt(lj/n*(n*cp + ground/eigenvalue)))


def array_study(out, single, q):
    uq = np.linspace(0., q.inverse(4.5e9), 257)
    s = state(q,uq)
    rows = []
    for n in (1,2,4,8,16):
        d = replace(single,count=n)
        lj = d.inductance(uq)
        m = metrics(d,s,uq)
        cases = [(0.,0.)] if n==1 else [(g,0.) for g in (0.,.1,1.,5.,10.)]+[(1.,.01),(1.,.05)]
        for ground, spread in cases:
            bath = chain_load(d,lj,ground*1e-15,spread)
            mode = d.circuit.qubit_mode(s.fq_hz,s.n01,bath)
            ro = d.circuit.readout(s.fq_hz,bath,n01=s.n01)
            f1 = internal_mode_hz(n,max(lj),d.geometry["parallel_f"],ground*1e-15)
            rows.append(dict(count=n,ground_per_island_ff=ground,flux_half_spread=spread,
                uniform_lowest_clamped_internal_hz=f1,ideal_kerr_hz=m["max_abs_kerr_hz"],
                ideal_cell_zpf_rad=m["max_zpf_rad"],cell_lj0_h=d.lj0/n,
                cell_cp_f=d.geometry["parallel_f"]*n,cell_ic_a=m["cell_ic0_a"],
                min_radiative_s=min(mode["t1_s"]),min_kext_hz=min(ro["kappa_ext_hz"]),
                max_kext_hz=max(ro["kappa_ext_hz"]),isolated_readout=all(ro["valid"])))
    write_csv(out/"array_parasitics.csv",rows)
    return rows


def control_windows(design, s, uq, variable):
    """Vary one static control at a time, including negative offsets near zero bias."""
    grid = (np.linspace(.8, 1.45, 326) if variable == "ratio" else np.linspace(-.05, .05, 401))
    def probe(x):
        x = np.asarray(x)[:, None]
        ratio, offset = (x, design.offset) if variable == "ratio" else (design.ratio, x)
        flux = ratio*uq + offset
        if np.max(abs(flux)) > .45:
            raise ValueError("Control scan exceeds the selected flux lobe")
        lj = design.lj0/np.cos(np.pi*flux)
        y = evaluate(design.circuit, "cpw", s, lj, geometry=design.geometry)
        return np.min(y["t1_s"], axis=1), np.all(y["readout_ok"], axis=1)

    life, read = (np.concatenate(v) for v in zip(*(probe(a) for a in np.array_split(grid,16))))
    rows = []
    for target in TARGETS_S:
        def passes(_, x):
            t, ok = probe(x)
            return (t >= target) & ok
        passed = (life >= target) & read
        bands = intervals(grid, passed[None,:], passes, precision_hz=1e-8)[0]
        for low, high in bands:
            rows.append(dict(variable=variable,target_s=target,low=low,high=high,
                             clipped_low=low==grid[0],clipped_high=high==grid[-1]))
    return rows


def windows(out, designs, q):
    """One analysis per distinct linear circuit. The perfect array has the same bounds."""
    uq = np.linspace(0., q.inverse(4.5e9), 257)
    s = state(q, uq)
    grid = np.linspace(-750e6, 750e6, 601)
    tables = {k: [] for k in ("mismatch_edges","mismatch_summary","refinement","common_intervals")}
    traces, controls, plot = [], [], {}
    for key, d in designs.items():
        m = local_scales(d, uq)
        lj = d.inductance(uq)
        y = evaluate(d.circuit,"cpw",s,lj,geometry=d.geometry)
        traces.extend(broadcast_rows(dict(uq=uq,fq_hz=s.fq_hz,lj_series_h=lj,uf=d.ratio*uq,
            bare_error_hz=m["notch_hz"]-s.fq_hz,loaded_error_hz=m["notch_hz"]-y["fq_loaded_hz"],
            **m),design=key))
        if d.count != 1:
            continue
        for variable in ("ratio", "offset"):
            controls.extend(dict(design=key,**r) for r in control_windows(d,s,uq,variable))
        archive, bounds, rows = mismatch_windows("cpw",d.circuit,q,uq[::2],d.ratio,
                                              m["notch_hz"][0],grid,**d.geometry)
        for dest, extra in zip(tables.values(), rows, strict=True):
            dest.extend(dict(design=key,**r) for r in extra)
        plot[key] = archive, bounds[.01,True], m["notch_hz"][::2]-y["fq_loaded_hz"][::2]
    for name, rows in dict(tables,control_windows=controls,local_scales=traces).items():
        write_csv(out/(name+".csv"), rows)
    return plot


def challenge_front(out, scan, designs, q):
    """Recheck the three-objective front plus selected devices with additional objectives.

    The 10-photon example uses nominal devices. Independent EJ endpoints are a
    separate idle test with 1/.99 transmon headroom and no static calibration.
    """

    uq = np.linspace(0., q.inverse(4.5e9),65)
    s = state(q,uq,9)
    spectrum = fabrication._spectrum(q)
    base = Circuit.from_targets(state(q,q.inverse(5e9)).n01,kappa_int_hz=5e3)
    entrants = {k:d for k,d in designs.items() if d.count == 1}
    for i,r in enumerate(scan):
        if r["pareto"]:
            geo = {k:r[k] for k in designs["single"].geometry}
            if any(d.geometry==geo and d.ratio==r["mutual_ratio"] for d in designs.values()):
                continue
            entrants[f"scan_{i}"] = Design(geo,r["lj0_h"],r["mutual_ratio"],1,
                                            base.with_external_cap(r["ce_f"]))
    corners = np.array(list(product((.99,1.01),repeat=4)))
    rows = []
    for key,d in entrants.items():
        lj = d.inductance(uq)
        bath = terminated_bath("cpw",lj,**d.geometry)
        read = d.circuit.readout(s.fq_hz,bath,n01=s.n01)
        y = nonlinear.driven_rates(d,s,lj,read,10.)
        fixed = fabrication.devices(d,corners,q,spectrum,headroom=True)["fixed"]
        rows.append(dict(design=key, **metrics(d,s,uq),
            endpoint_pass_count=int(sum(fixed["full_pass"])),
            worst_idle_headroom_s=min(fixed["min_radiative_s"]),
            worst_bare_error_headroom_hz=max(fixed["max_mismatch_hz"]),
            peak_phase_10_rad=max(y["phase_peak_rad"]),min_overlap_10=min(y["overlap"]),
            min_down_10_s=1/max(y["down_s"]),min_population_10_s=1/max(y["down_s"]+y["up_s"])))
    write_csv(out/"pareto_checks.csv",rows)


def linear_references(out,q):
    """Set the filter at idle and hold it there during readout."""

    uq = np.linspace(0., q.inverse(4.5e9),65)
    u5 = q.inverse(5e9)
    s, ref = state(q,uq,9), state(q,u5,9)
    base = Circuit.from_targets(ref.n01,kappa_int_hz=5e3)
    target = base.readout(ref.fq_hz,n01=ref.n01)["kappa_ext_hz"]
    _, actuator, peak = reference_design()
    ratio = actuator.ratio
    rows, endpoints = [], []
    corners = np.array(list(product((.99,1.01),repeat=4)))
    spectrum = fabrication._spectrum(q)
    for case in CASES:
        c = matched_circuit(base,case,ref,u5,ratio,peak,target)
        kind,lj,_,_,_ = settings(c,case,s,uq,ratio,peak)
        bath = terminated_bath(kind,lj)
        read = c.readout(s.fq_hz,bath,n01=s.n01)
        for n in (0.,1.,5.,10.,15.,20.,25.,30.):
            v = readout_voltage(read, n)
            y = line_emission(c,s,bath,read["fr_hz"],v)
            # Independently dressed idle settings construct an exact short.
            down = 0. if n==0 and case.endswith("_dressed") else max(y["down_s"])
            rows.append(dict(case=case,readout_photons=n,max_down_s=down,
                min_down_time_s=1/down if down else np.inf,max_up_s=max(y["up_s"]),
                min_overlap=min(y["overlap"])))
        if case.endswith("_shared"):
            d = Design(geometry(150,0,2 if kind=="cpw" else 0,50,0),
                       inverse_lj(kind,peak),ratio,1,c)
            for headroom in (False, True):
                for policy,r in fabrication.devices(d,corners,q,spectrum,headroom=headroom).items():
                    endpoints.append(dict(case=case,headroom=headroom,policy=policy,
                        worst_mismatch_hz=max(r["max_mismatch_hz"]),
                        min_accessible_t1_s=min(r["min_radiative_s"]),
                        cover_16=sum(r["full_band"]),pass_16=sum(r["full_pass"])))
    write_csv(out/"linear_reference_drive.csv",rows)
    write_csv(out/"linear_reference_endpoints.csv", endpoints)


def run(out):
    """Compare the original filter, two single SQUIDs and the array."""

    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    designs, q = candidates(), calibrate()
    scan, selected = explore(out, designs, q)
    arrays = array_study(out, designs["single"], q)
    tracking = windows(out, designs, q)
    redesign_figures(out, scan, selected, arrays, tracking)
    loss.compare(out, designs)
    challenge_front(out, scan, designs, q)
    linear_references(out,q)
    fabrication.junction_sweep(out, designs)
    for key in ("single","single_800"):
        fabrication.driven_corners(out, designs[key],label=key)
    resonances = nonlinear.run_drive(out, designs)
    leakage.run(out, designs)
    leakage.pulse_study(out, designs, resonances)
