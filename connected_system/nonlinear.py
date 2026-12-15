"""SQUID participation, vacuum shifts and local microwave drive.

Use the clamped branch for projected Kerr (Minev et al., 2010.00620).
Include the other modes for the vacuum variance (Nigg et al., 1204.0587).
Apply the leading stiffness correction only to bare parameters
(Léger et al., 1910.08340).
"""
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.constants import e, h, hbar
from scipy.optimize import brentq, root
from scipy.special import j0, jv, roots_legendre

from filters.common import Z0
from filters.cpw import PHI_REDUCED
from filters.lc import U_MAX
from filters.reporting import broadcast_rows, write_csv
from models.transmon import calibrate, state

from .circuit import (
    readout_voltage, bath_impedance, branch_terms, inverse_lj, notch_frequency, terminated_bath,
    TAU,
)
from .resonances import line_emission, three_photon_gap
from .study import evaluate


def branch_participation(f_hz, lj, geometry):
    """Clamp the tee and vary LJ alone to get pJ = −2 d ln(fn)/d ln(LJ)."""
    w, c, z = 2*np.pi*f_hz, geometry["coupling_f"], geometry["line_ohm"]
    cp, ls = geometry["parallel_f"], geometry["series_h"]
    a, b = w*lj/z, 1-w**2*lj*cp
    x, y = w*c*z, 1-w**2*c*ls
    den = a**2 + b**2
    slope = (geometry["delay_s"] + lj/z*(1+w**2*lj*cp)/den
             + c*z*(1+w**2*c*ls)/(x**2+y**2))
    return 2*lj / (z*den*slope)


def peak_phase_per_vrms(f_hz, lj, geometry, ce):
    """Get the peak SQUID phase per rms volt at the readout."""
    x, d = branch_terms(f_hz, lj, **geometry)
    iwce = 1j*2*np.pi*f_hz*ce
    # Vr = Vtee + (Ibranch + Vtee/Z0)/(i*w*Ce). Safe also at Ce=0.
    ij_per_vr = iwce / (iwce*1j*x + d + 1j*x/Z0)
    return np.sqrt(2.)*abs(ij_per_vr)*lj/PHI_REDUCED


def _screen(circuit, s, uq, r, lj0, geometry):
    uf = r*uq
    if np.max(abs(uf)) > U_MAX:
        raise ValueError("Requested trajectory exceeds the chosen flux interval")
    lj = lj0 / np.cos(np.pi*uf)
    fn = notch_frequency("cpw", lj, **geometry)
    result = evaluate(circuit, "cpw", s, lj, geometry=geometry)
    cp = geometry["parallel_f"]
    p = branch_participation(fn, lj, geometry)
    ej = PHI_REDUCED**2 / lj
    # Flux zpf squared follows from U_L,J/U_L=p for the isolated branch mode.
    phase2 = hbar * (2*np.pi*fn)*lj*p / (2*PHI_REDUCED**2)
    phase_v = peak_phase_per_vrms(result["fr_hz"], lj, geometry, circuit.ce_f)
    min_ratio = min(ej)*2*cp/e**2 if cp > 0 else np.nan
    probe = 7.1e9  # Compare capacitive and inductive currents at the top of the readout band.
    readout_pass = bool(np.all(result["readout_ok"]))
    return dict(
        mutual_ratio=r, max_abs_filter_flux=max(abs(uf)),
        zero_flux_ic_sum_a=PHI_REDUCED/lj0, zero_flux_lj_h=lj0,
        max_lj_h=max(lj), min_ej_over_h_hz=min(ej)/h,
        min_notch_hz=min(fn), max_notch_hz=max(fn),
        independent_lobe_min_hz=float(notch_frequency("cpw", lj0/np.cos(np.pi*U_MAX), **geometry)),
        independent_lobe_max_hz=float(notch_frequency("cpw", lj0, **geometry)),
        max_bare_tracking_error_hz=max(abs(fn-s.fq_hz)), min_ext_t1_s=min(result["t1_s"]),
        min_external_linewidth_hz=min(result["kappa_ext_hz"]),
        max_external_linewidth_hz=max(result["kappa_ext_hz"]), min_separation_ratio=min(result["ratio"]),
        all_readout_qualified=readout_pass,
        min_ej_ec_if_ceff_equals_cp=min_ratio,
        min_required_ceff_f_for_10=10*e**2/(2*min(ej)), min_required_ceff_f_for_50=50*e**2/(2*min(ej)),
        min_local_plasma_hz=(1/(2*np.pi*np.sqrt(max(lj)*cp)) if cp else np.nan),
        max_rf_current_ratio_7p1ghz=((2*np.pi*probe)**2 * max(lj)*cp if cp else np.nan),
        branch_mode_pj_min=min(p), branch_mode_pj_max=max(p),
        branch_mode_peak_zpf_rad=max(np.sqrt(phase2)),
        max_branch_mode_abs_kerr_hz=max(ej/h*phase2**2/2),
        max_driven_phase_rad_at_1uv_rms=max(phase_v)*1e-6,
        min_vrms_v_for_0p1_phase=.1/max(phase_v) if max(phase_v) > 0 else np.inf,
        conditional_witness_1ms_ratio50=readout_pass and min(result["t1_s"]) >= 1e-3 and min_ratio >= 50,
    )


def geometry_sweep(out, circuit, qubit, uq, ratio, peak_hz):
    """Match the peak and vary Ic and barrier C together. Assume a 1 μV probe."""
    uq = np.asarray(uq, dtype=float)
    s = state(qubit, uq)
    end = np.argmin(s.fq_hz)
    rows, area_rows = [], []
    for cs, delay, z, ls, cp in product((100, 150, 250), (0, 2, 5), (35, 50, 75),
                                         (0, 300), (0, 10, 40, 100)):
        if delay == 0 and z != 50:
            continue  # Zc is physically irrelevant to a zero-length line.
        geometry = dict(coupling_f=cs*1e-15, delay_s=delay*1e-12, line_ohm=z,
                        series_h=ls*1e-12, parallel_f=cp*1e-15)
        lj0 = inverse_lj("cpw", peak_hz, **geometry)
        lj_end = inverse_lj("cpw", s.fq_hz[end], **geometry)
        r_end = np.arccos(lj0/lj_end)/(np.pi*uq[end])
        for policy, r in [("archived", ratio), ("low_endpoint_redesign", r_end)]:
            metrics = _screen(circuit, s, uq, r, lj0, geometry)
            rows.append(dict(shared_slope=policy, **geometry, **metrics))
    # Fixed example process: Ic_sum=Ic_ref*A/Aref, Cbar=17 fF*A/Aref, Cstray=3 fF.
    geometry = dict(coupling_f=150e-15, delay_s=2e-12, line_ohm=50., series_h=0., parallel_f=20e-15)
    lj_ref = inverse_lj("cpw", peak_hz, **geometry)
    for scale in (.8, .95, 1., 1.05, 1.2):
        cp_bar = 17e-15*scale
        geometry["parallel_f"] = cp_bar+3e-15
        lj0 = lj_ref/scale
        lj_end = inverse_lj("cpw", s.fq_hz[end], **geometry)
        r_end = np.arccos(lj0/lj_end)/(np.pi*uq[end])
        for policy, r in [("archived", ratio), ("low_endpoint_redesign", r_end)]:
            metrics = _screen(circuit, s, uq, r, lj0, geometry)
            area_rows.append(dict(relative_area=scale, barrier_f=cp_bar, stray_f=3e-15,
                                  shared_slope=policy, **geometry, **metrics))
    dest = Path(out)/"regime"
    write_csv(dest/"geometry.csv", rows)
    write_csv(dest/"correlated_area.csv", area_rows)


def _junction_admittance(s, lj, geometry, tee_ohm):
    """LJ || Cp || (CPW terminated by Ls, Cs and the rest of the circuit in series)."""
    z = geometry["line_ohm"]
    end = tee_ohm + s*geometry["series_h"] + 1/(s*geometry["coupling_f"])
    t = np.tanh(s*geometry["delay_s"])
    yline = (z + end*t)/(z*(end + z*t))
    return 1/(s*lj) + s*geometry["parallel_f"] + yline


def junction_port(s, lj, geometry, tee_ohm):
    """Get the impedance at the SQUID, including LJ."""
    return 1/_junction_admittance(s,lj,geometry,tee_ohm)


def vacuum_variance(lj, geometry, tee, order=64):
    """At T=0, <phase²> = ħ/(π φ₀²) ∫ Z_J(s)/s ds for positive real s.

    Rotate away from the sharp poles of Re Z_J(iω)/ω. Finite Cp keeps
    the high-frequency tail of the ideal line integrable.
    """
    if geometry["parallel_f"] <= 0:
        raise ValueError("A finite terminal capacitor is required for the vacuum study")
    nodes, weights = roots_legendre(order)
    shape = (order,) + (1,)*np.ndim(lj)
    x = ((1+nodes)/2).reshape(shape)
    s = TAU*5e9*x/(1-x)
    z = junction_port(s, lj, geometry, tee(s))
    return hbar/(np.pi*PHI_REDUCED**2)*np.sum(weights.reshape(shape)*z/(2*x*(1-x)), axis=0)


def projected_cosine(f_hz, ej_hz, phase_zpf, levels=20):
    """01 shift and anharmonicity of a single clamped mode with its full projected cosine.

    Project -EJ[cos(phi)-1+phi²/2] on the harmonic ladder, retaining the
    remainder of the linear circuit. Low levels are localized in one well.
    """
    f, ej, phase = np.broadcast_arrays(f_hz, ej_hz, phase_zpf)
    a = np.diag(np.sqrt(np.arange(1,levels)), 1)
    x, v = np.linalg.eigh(a+a.T)
    angle = phase[..., None]*x
    remainder = -2*np.sin(angle/2)**2 + angle**2/2
    potential = (v*remainder[..., None,:]) @ v.T
    hamiltonian = f[...,None,None]*np.diag(np.arange(levels)) - ej[...,None,None]*potential
    transitions = np.diff(np.linalg.eigvalsh(hamiltonian)[...,:3], axis=-1)
    return transitions[...,0]-f, transitions[...,1]-transitions[...,0]


def _connected_tee(circuit, qubit, s):
    """Look back through Ce toward the readout and qubit."""
    yq = circuit.cq_f*(s + (TAU*qubit.fq_hz)**2/s)
    yr = (s*(circuit.cr_f-circuit.ce_f) + 1/(s*circuit.lr_h) + circuit.gint_s
          - circuit._oscillator_strength(qubit.fq_hz, qubit.n01)*(s*circuit.cg_f)**2/yq)
    return 1/(1/Z0 + s*circuit.ce_f*yr/(yr+s*circuit.ce_f))


def vacuum_sweep(out, c, q, uq, ratio, peak):
    """Keep Ce fixed. Only the bare-Ic case needs a new vacuum correction."""
    uref = q.inverse(5e9)
    qs, ref = state(q, uq), state(q, uref)
    geo = dict(parallel_f=40e-15, series_h=0., coupling_f=150e-15, line_ohm=50., delay_s=2e-12)
    lj0 = inverse_lj("cpw", peak, **geo)
    lj = lj0/np.cos(np.pi*ratio*uq)
    fn = notch_frequency("cpw", lj, **geo)
    ej_hz = PHI_REDUCED**2/(h*lj)
    p = branch_participation(fn, lj, geo)
    fundamental = p*fn/(2*ej_hz)
    shift, kerr = projected_cosine(fn, ej_hz, np.sqrt(fundamental))
    variance = vacuum_variance(lj,geo,lambda s:_connected_tee(c,qs,s))
    dest = Path(out)/"regime"
    write_csv(dest/"phase_fluctuations.csv", broadcast_rows(dict(uq=uq, fq_hz=qs.fq_hz, linear_notch_hz=fn,
        fundamental_phase_variance=fundamental,
        all_clamped_phase_variance=vacuum_variance(lj,geo,lambda s:0.),
        all_connected_phase_variance=variance, projected_quartic_kerr_hz=-ej_hz*fundamental**2/2,
        projected_cosine_01_shift_hz=shift, projected_cosine_kerr_hz=kerr,
        connected_quartic_notch_shift_hz=-fn*p*variance/4)))

    def softened(lj_bare, qubit):
        v = vacuum_variance(lj_bare,geo,lambda s:_connected_tee(c,qubit,s))
        return lj_bare/(1-v/2)

    # A static trim can still hit 5 GHz when the peak falls short.
    required = inverse_lj("cpw",5e9,**geo)
    uf5 = brentq(lambda u:softened(lj0/np.cos(np.pi*u),ref)/required-1,0,.45)
    offset = uf5-ratio*uref
    # Fit bare Ic once to avoid double counting the measured low-power shift.
    at_peak = state(q,0.)
    scale = brentq(lambda k:softened(k*lj0,at_peak)/lj0-1,.8,1.1)
    rows = []
    for policy, bare_scale, trim, vrms in (
        ("linear_reference",1.,0.,0.), ("fixed_bare_ic",1.,0.,0.),
        ("static_5ghz_flux_trim",1.,offset,0.), ("fit_low_power_peak",scale,0.,0.),
        ("fit_low_power_peak",scale,0.,1e-6), ("fit_low_power_peak",scale,0.,20e-6)):
        uf = ratio*uq + trim
        bare = bare_scale*lj0/np.cos(np.pi*uf)
        effective = bare if policy=="linear_reference" else softened(bare,qs)
        phase_peak = np.zeros_like(uq)
        if vrms:
            read = c.readout(qs.fq_hz,lambda f:bath_impedance("cpw",f,effective,**geo),n01=qs.n01)
            phase_peak = vrms*peak_phase_per_vrms(read["fr_hz"],effective,geo,c.ce_f)
            # At a distinct weak probe frequency, time-averaged differential
            # stiffness changes by J0(A) ~ 1-A²/4 for pump phase A*cos(wt).
            effective = effective/(1-phase_peak**2/4)
        notch = notch_frequency("cpw",effective,**geo)
        mode = c.qubit_mode(qs.fq_hz,qs.n01,lambda f:bath_impedance("cpw",f,effective,**geo))
        rows.extend(broadcast_rows(dict(uq=uq,uf=uf,fq_hz=qs.fq_hz,notch_hz=notch,
            delta_hz=notch-qs.fq_hz,external_t1_s=mode["t1_s"],
            two_channel_t1_s=1/(mode["gamma_ext_s"]+mode["gamma_int_s"]),
            bare_ic_sum_a=PHI_REDUCED/(lj0*bare_scale), flux_offset=trim,phase_peak_rad=phase_peak),
            policy=policy,readout_node_vrms=vrms))
    write_csv(dest/"nonlinear_sensitivity.csv", rows)


def drive_field(c, qs, pump_hz, vrms, lj, geo, cells):
    """Get peak cell phase and incident power for a given rms readout voltage.

    Readout KCL fixes Vtee/Vr including interference with the reflected pump.
    A sinusoidal per-cell phase A gives Ic*2J1(A) at the pump, while the dc
    part of differential stiffness for a weak distinct probe is Ic*J0(A).
    See Kochetov & Fedorov, arXiv:1509.06154 for the Bessel expansion.
    """
    w = TAU*pump_hz
    eta = c._oscillator_strength(qs.fq_hz, qs.n01)
    yq = 1j*c.cq_f*TAU*(pump_hz-qs.fq_hz)*(pump_hz+qs.fq_hz)/pump_hz
    yr = c._rr(pump_hz,0.)[0] + eta*(w*c.cg_f)**2/yq
    vtee = yr*vrms/(1j*w*c.ce_f)
    amplitude = np.zeros_like(vtee.real)
    for _ in range(25):
        gain = np.divide(2*jv(1,amplitude),amplitude,out=np.ones_like(amplitude),where=amplitude>0)
        lp = lj/gain
        x,d = branch_terms(pump_hz,lp,**geo)
        new = np.sqrt(2)*abs(vtee/x)*lp/(cells*PHI_REDUCED)
        if np.max(abs(new-amplitude)) < 1e-11:
            break
        amplitude = new
    else:
        raise ValueError("Single-tone pump fixed point unresolved")
    incident = (vtee+Z0*(vtee*d/(1j*x)+1j*w*c.ce_f*(vtee-vrms)))/2
    return amplitude, abs(incident)**2/Z0


def driven_rates(design, qs, lj, read, n, detuning=0., harmonics=4):
    """Get line emission from the driven g/e pair at T=0.

    Use the mean filter stiffness and a prescribed pump. This secular
    estimate skips higher-state leakage and filter frequency conversion.
    """
    c, geo = design.circuit, design.geometry
    pump = read["fr_hz"] + detuning*read["kappa_hz"]
    vr = readout_voltage(read, n)
    phase, pin = drive_field(c,qs,pump,vr,lj,geo,design.count)
    probe_l = lj/j0(phase)
    bath = terminated_bath("cpw",probe_l,**geo)
    return dict(pump_hz=pump, vrms_v=vr, incident_w=pin, phase_peak_rad=phase,
                cell_voltage_peak_v=phase*PHI_REDUCED*TAU*pump,
                cell_josephson_fundamental_peak_a=2*jv(1, phase)*PHI_REDUCED*design.count/lj,
                notch_hz=notch_frequency("cpw",probe_l,**geo),
                filter_only_t1_s=c.qubit_mode(qs.fq_hz,qs.n01,bath)["t1_s"],
                **line_emission(c,qs,bath,pump,vr,harmonics))


def filter_pole(design, qs, lj, steps=16):
    """Continue a clamped branch zero to a lossy pole by opening the tee to 50 Ω.

    Report the positive resonance frequency and twice its damping in Hz.
    Broad or overlapping poles need not give a Lorentzian half-power width.
    """
    geo, c = design.geometry, design.circuit
    x = [float(notch_frequency("cpw",lj,**geo))/1e9, 0.]
    def residual(x):
        s = 1j*TAU*1e9*complex(*x)
        tee = 1/(1/_connected_tee(c,qs,s)+(1/fraction-1)/Z0)
        y = Z0*_junction_admittance(s,lj,geo,tee)
        return [y.real,y.imag]
    for fraction in np.linspace(1/steps,1,steps):
        sol = root(residual,x,tol=1e-11)
        if not np.linalg.norm(sol.fun)<1e-8 or not np.all(sol.x>0):
            raise ValueError("Unresolved passive filter pole")
        x = sol.x
    return x[0]*1e9, 2*x[1]*1e9


def cell_variance(design, qs, lj):
    """Identical cells, no island-to-ground parasitics: bright + N−1 dark modes.

    The N-cell terminal phase divides equally. Each of the orthogonal internal
    cell coordinates has the local plasma frequency. Their squared projections
    onto one cell sum to 1−1/N. A nonuniform array requires the full mode matrix.
    """
    cells, geo = design.count, design.geometry
    bright = vacuum_variance(lj,geo,lambda s:_connected_tee(design.circuit,qs,s))/cells**2
    plasma = hbar*np.sqrt(lj/geo["parallel_f"])/(2*cells*PHI_REDUCED**2)
    return bright, (1-1/cells)*plasma


def _filter_limit(design, qs, lj, read, detuning):
    """Soften only the filter and leave the qubit undriven."""
    geo,c = design.geometry,design.circuit
    pump = read["fr_hz"] + detuning*read["kappa_hz"]
    v1 = readout_voltage(read)
    def margin(n):
        phase = drive_field(c,qs,pump,v1*np.sqrt(n),lj,geo,design.count)[0]
        bath = terminated_bath("cpw",lj/j0(phase),**geo)
        return 100.-max(c.qubit_mode(qs.fq_hz,qs.n01,bath)["gamma_ext_s"])
    if margin(0.)<0:
        return 0.
    upper = 1.
    while margin(upper)>0:
        upper *= 2
        if upper>1e7:
            return np.nan
    return brentq(margin,0.,upper,xtol=.001)


def _drive_scales(design, qs, lj, read):
    """Readout zero-point phase from the outgoing field, distinct from incident drive."""
    geo, cells = design.geometry, design.count
    f = notch_frequency("cpw",lj,**geo)
    p = branch_participation(f,lj,geo)
    ej = PHI_REDUCED**2/(h*lj)
    branch2 = p*f/(2*ej*cells**2)
    v1 = readout_voltage(read)
    read2 = (v1*peak_phase_per_vrms(read["fr_hz"],lj,geo,design.circuit.ce_f)/(2*cells))**2
    bright,dark = cell_variance(design,qs,lj)
    return dict(notch_hz=f, branch_zpf_rad=np.sqrt(branch2), readout_zpf_rad=np.sqrt(read2),
                bright_variance=bright,dark_variance=dark,
                leading_vacuum_shift_hz=-p*f*(bright+dark)/4,
                clamped_kerr_hz=-cells**2*ej*branch2**2/2,
                outgoing_readout_cross_pull_hz=-cells**2*ej*branch2*read2,
                filter_contribution_readout_kerr_hz=-cells**2*ej*read2**2/2)


def _crossing(design, qs, lj, read, grid, *, detuning=0., harmonics=4):
    """Flag the first 100/s crossing, or NaN if the branch becomes unclear."""

    @lru_cache(None)
    def point(n):
        return driven_rates(design,qs,lj,read,n,detuning,harmonics)

    def boundary(include_up):
        def margin(n):
            y = point(n)
            return max(y["down_s"] + (y["up_s"] if include_up else 0.))-100
        low = grid[0]
        for n in grid:
            if min(point(n)["overlap"]) <= .5:
                return np.nan
            if margin(n)>=0:
                if n==0:
                    return 0.
                root_n = brentq(margin,low,n,xtol=.001)
                return root_n if min(point(root_n)["overlap"])>.5 else np.nan
            low = n
        return np.nan
    return point, boundary(False), boundary(True)


def run_drive(out, designs):
    """Keep the calibrated and bare-Ic cases separate."""
    from matplotlib import pyplot as plt
    dest = Path(out)
    q = calibrate()
    uq = np.linspace(0., q.inverse(4.5e9), 65)
    qs = state(q,uq,9)
    grid = (0.,.1,1.,2.,4.,5.,6.,8.,10.,12.,15.,18.,20.,22.,25.,28.,30.,32.)
    rows, limits, scale_rows, resonances = [], [], [], []
    fig,axes = plt.subplots(2,2,figsize=(10.5,7.5),layout="constrained")
    for name,design in designs.items():
        geo,c = design.geometry, design.circuit
        lj = design.inductance(uq)
        def read(l):
            return c.readout(qs.fq_hz,terminated_bath("cpw",l,**geo),n01=qs.n01)
        ro = read(lj)
        # The ideal array shares its prescribed drive with the single SQUID.
        if design.count==1:
            for n in (1.,10.,19.,28.):
                for levels,harmonics in ((13,6),(15,7)):
                    resonances.append(dict(design=name,readout_photons=n,levels=levels,
                        harmonics=harmonics,**three_photon_gap(design,q,n,levels,harmonics)))
        scales = _drive_scales(design,qs,lj,ro)
        poles = [filter_pole(design,qs[i],l) for i,l in enumerate(lj)]
        scale_rows.extend(broadcast_rows(dict(fq_hz=qs.fq_hz, **scales,
            pole_frequency_hz=np.array(poles)[:,0], pole_energy_width_hz=np.array(poles)[:,1]), design=name))

        def softened(l, spec):
            return l/(1-sum(cell_variance(design,spec,l))/2)
        peak = brentq(lambda k:softened(lj[0]*k,qs[0])/lj[0]-1,.8,1.1)
        u5 = q.inverse(5e9)
        required = inverse_lj("cpw",5e9,**geo)
        ref = state(q,u5)
        uf5 = brentq(lambda uf:softened(design.lj0/np.cos(np.pi*uf),ref)/required-1,0.,.45)
        offset = uf5-design.ratio*u5
        trim = design.lj0/np.cos(np.pi*(design.ratio*uq+offset))
        for policy,l,detuning in [("calibrated",lj,0.), ("calibrated",lj,-.5), ("calibrated",lj,.5),
                                  ("fixed_bare_ic",softened(lj,qs),0.),
                                  ("static_5ghz_flux_trim",softened(trim,qs),0.),
                                  ("refit_peak_ic",softened(lj*peak,qs),0.)]:
            r = ro if policy=="calibrated" else read(l)
            point, threshold, both = _crossing(design,qs,l,r,grid,detuning=detuning)
            line = point(0.)
            lim = point(threshold) if np.isfinite(threshold) else None
            worst = np.argmax(lim["down_s"]) if lim else 0
            counterfactual = _filter_limit(design,qs,l,r,detuning) if policy=="calibrated" else np.nan
            limits.append(dict(design=name, policy=policy, detuning_in_widths=detuning,
                bare_ic_scale=1/peak if policy=="refit_peak_ic" else 1.,
                flux_offset_phi0=offset if policy=="static_5ghz_flux_trim" else design.offset,
                idle_min_radiative_t1_s=1/max(line["down_s"]), down_threshold_n=threshold,
                population_threshold_n=both, filter_only_extrapolated_n=counterfactual,
                limiting_fq_hz=qs.fq_hz[worst] if lim else np.nan,
                limiting_voltage_vrms=lim["vrms_v"][worst] if lim else np.nan,
                limiting_incident_w=lim["incident_w"][worst] if lim else np.nan,
                min_overlap_at_limit=min(lim["overlap"]) if lim else np.nan))
            if policy!="calibrated":
                continue
            trace = []
            for n in grid:
                y = point(n)
                A = y["phase_peak_rad"]
                relative_gain = np.sqrt(n*point(1.)["incident_w"]/y["incident_w"]) if n else np.ones_like(A)
                slope = ((y["incident_w"]-point(previous)["incident_w"])/
                         ((n-previous)*point(1.)["incident_w"])) if n else np.ones_like(A)
                previous = n
                shift = y["notch_hz"]-line["notch_hz"]
                # |2J3/2J1| is a source-current ratio, before filtering at 3*fp.
                third = np.divide(jv(3,A),jv(1,A),out=np.zeros_like(A),where=A>0)
                rows.append(dict(design=name,detuning_in_widths=detuning,readout_photons=n,
                    max_phase_rad=max(A), max_voltage_peak_v=max(y["cell_voltage_peak_v"]),
                    max_jj_fundamental_peak_a=max(y["cell_josephson_fundamental_peak_a"]),
                    max_third_current_ratio=max(abs(third)), max_mixing_coefficient=max(abs(jv(2,A))),
                    min_incident_w=min(y["incident_w"]),max_incident_w=max(y["incident_w"]),
                    max_abs_gain_change_db=max(abs(20*np.log10(relative_gain))),
                    min_normalized_input_slope=min(slope),
                    min_vrms_v=min(y["vrms_v"]),max_vrms_v=max(y["vrms_v"]),
                    min_stark_hz=min(y["stark_hz"]), max_stark_hz=max(y["stark_hz"]),
                    min_notch_shift_hz=min(shift), min_overlap=min(y["overlap"]),
                    max_up_s=max(y["up_s"]),max_down_s=max(y["down_s"]),max_outer_s=max(y["outer_s"]),
                    min_radiative_t1_s=1/max(y["down_s"]),min_population_time_s=1/max(y["down_s"]+y["up_s"]),
                    min_filter_only_s=min(y["filter_only_t1_s"])))
                trace.append(rows[-1])
            if detuning==0.:
                color = {"original_40fF":"#ad5313","single":"#087e83","array":"#684298",
                         "single_800":"#3961a0"}[name]
                label = {"original_40fF":"Original · 40 fF","single":"Single · 600 fF",
                         "array":f"{design.count} SQUIDs","single_800":"Single · 800 fF"}[name]
                for ax,key,scale in zip(axes.flat,("min_radiative_t1_s","max_up_s","min_notch_shift_hz",
                                                   "max_phase_rad"),(1e3,1.,-1e-6,1.),strict=True):
                    ax.plot(grid,[scale*v[key] for v in trace],color=color,label=label,
                            ls="--" if name=="array" else "-")
    for filename,data in [("drive_limits",limits),("drive_response",rows),("drive_modes",scale_rows),
                          ("drive_resonance",resonances)]:
        write_csv(dest/(filename+".csv"),data)
    axes[0,0].set_yscale("log")
    axes[0,0].axhline(10.,ls=":",color="0.3")
    axes[1,0].set_yscale("log")
    for ax,label in zip(axes.flat,("Minimum 1/Γ↓ (ms)","Maximum Γ↑ (1/s)",
                                    "Maximum notch downshift (MHz)","Peak phase per SQUID (rad)"),strict=True):
        ax.set(xlabel="Mean readout photons",ylabel=label)
        ax.grid(alpha=.2)
    axes[1,1].legend(frameon=False)
    fig.suptitle("Coherent drive at the loaded readout frequency · line bath only")
    fig.savefig(dest/"drive_response.png",dpi=165)
    plt.close(fig)
    return resonances
