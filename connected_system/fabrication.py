"""Compare independent junction errors, then add control, capacitance and loss errors.

Use the same draw across designs. Each cell has its own junction pair and Cp,
with no island capacitance to ground. The spreads and return losses are examples.
Report both accessible-band and full-band T1.
"""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.constants import e, h, hbar
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre

from filters.common import Z0
from filters.cpw import PHI_REDUCED
from filters.lc import U_MAX
from filters.reporting import broadcast_rows, write_csv
from models.transmon import calibrate, state

from .circuit import Circuit, TAU, branch_terms, inverse_lj, notch_frequency, terminated_bath
from .loss import _shunt, contact_load
from .nonlinear import _connected_tee, driven_rates
from .plotting import combined_figure, junction_figures

JUNCTION_SEED = 55912
TARGET = .010
HEADROOM = 1/.99  # Allow −1% on both qubit junctions at fixed Cq.
POLICIES = ("fixed", "offset", "ratio_and_offset")
COMBINED_SEED = 55913
# Draw all four cells, even for the single-SQUID comparisons.
SAMPLES = 1024
EJ_ERROR = .01
CQ_ERROR = .005
FILTER_C_ERROR = .01
RATIO_ERROR = .01
OFFSET_ERROR = .002  # Flux quanta.


def pair_gain(pair, u):
    """|E1 exp(iπu)+E2 exp(-iπu)| / nominal summed EJ. Pair holds fractional multipliers."""
    a, b = pair[..., 0], pair[..., 1]
    return np.hypot((a+b)*np.cos(np.pi*u), (a-b)*np.sin(np.pi*u))/2


def _flux(pair, gain):
    """Positive-lobe inverse. A device with inadequate peak EJ stops at zero flux."""
    a, b = pair.T
    cos2 = (gain**2 - ((a-b)/2)**2)/(a*b)
    return np.arccos(np.sqrt(np.clip(cos2, 0., 1.)))/np.pi


def _pair_columns(pair, nominal_hz, prefix):
    """Include the half-flux minimum even though we stay on one lobe."""
    a, b = pair.T
    return {f"{prefix}_asymmetry": (a-b)/(a+b),
            f"{prefix}_peak_ej_hz": nominal_hz*(a+b)/2,
            f"{prefix}_floor_ej_hz": nominal_hz*abs(a-b)/2}


@lru_cache(maxsize=4)
def _spectrum(q):
    """Reuse the bare gap and dipole vs. EJ across the device sweeps."""
    gains = np.linspace(.55, 1.1, 1025)
    s = state(replace(q, ej_sum=1.1*q.ej_sum), np.arccos(gains/1.1)/np.pi)
    return CubicSpline(gains, np.column_stack((s.fq_hz, s.n01)), extrapolate=False)


def _filter_anchor(d, pairs, uref):
    """Trim back to the nominal notch at one bias."""
    nominal = d.lj0/np.cos(np.pi*(d.ratio*uref+d.offset))
    fn = notch_frequency("cpw", nominal, **d.geometry)
    required = inverse_lj("cpw", fn, **dict(d.geometry, parallel_f=0.))
    cp = d.count*d.geometry["parallel_f"]
    lo, hi = np.zeros(len(pairs)), np.full(len(pairs), U_MAX)
    for _ in range(40):
        mid = .5*(lo+hi)
        inv_l = pair_gain(pairs, mid[:, None])*d.count/d.lj0 - (TAU*fn)**2*cp
        # Bracket on the side below the lowest cell's plasma frequency.
        with np.errstate(divide="ignore"):
            crossed = np.any(inv_l <= 0, axis=1) | (np.sum(1/inv_l, axis=1) > required)
        lo, hi = np.where(crossed,lo,mid), np.where(crossed,mid,hi)
    if np.any((lo==0) | (hi==U_MAX)):
        raise ValueError("Static calibration anchor is outside the usable filter lobe")
    return .5*(lo+hi)


def _modes(lj, cp, geo, initial):
    """Solve the clamped branch phase equation and differentiate it per cell.

    p_i = −2 ∂ln(f)/∂ln(L_i) at fixed capacitances. The quartic self-Kerr
    in Hz is −Σ(p_i f)^2/(8 EJ_i/h). These are clamped-mode diagnostics.
    """
    freq = initial
    c, z, ls = geo["coupling_f"], geo["line_ohm"], geo["series_h"]
    for _ in range(10):
        w = TAU*freq
        b = 1 - w[None, ...]**2*lj*cp
        if np.any(b <= 0):
            raise ValueError("Lowest-cell plasma crossing in fabrication sweep")
        a = w/z*np.sum(lj/b, axis=0)
        x, y = w*c*z, 1-w*w*c*ls
        phase = w*geo["delay_s"] + np.arctan(a) - np.arctan2(y,x)
        weights = (w/z/(1+a*a))*(lj/b**2)
        slope = w*geo["delay_s"] + np.sum(weights*(2-b), axis=0) + x*(2-y)/(x*x+y*y)
        step = phase*freq/slope
        if np.max(abs(step)) < .001:
            p = 2*weights/slope
            ej_hz = PHI_REDUCED**2/(h*lj)
            return freq, np.sum((p*freq)**2/(8*ej_hz), axis=0)
        freq = freq-step
    raise ValueError("Disordered branch root failed to converge")


def _series_lj(lj, cp, f):
    """Equivalent inductance of the series string below the cell resonances."""
    return np.sum(lj/(1 - (TAU*f)**2*lj*cp), axis=0)


def _covers_band(low, high):
    # Allow 0.01 Hz for inversion roundoff at either end.
    return (high >= 5.5e9 - .01) & (low <= 4.5e9 + .01)


def _evaluate(d, spectrum, qpair, fpairs, u0, u1, ratio, offset, biases):
    start = np.maximum(u0, (-U_MAX-offset)/ratio)
    stop = np.minimum(np.minimum(U_MAX,u1), (U_MAX-offset)/ratio)
    if np.any((stop<=start) | (ratio<=0)):
        raise ValueError("No continuous current interval for these control settings")
    u = np.linspace(start,stop,biases,axis=1)
    fq, n01 = np.moveaxis(spectrum(pair_gain(qpair[:,None], u)), -1, 0)
    uf = ratio[:,None]*u+offset[:,None]
    # Cell axis first. Every cell retains its own two junctions and parallel capacitance.
    factors = pair_gain(fpairs.transpose(1,0,2)[:,:,None], uf)
    lj = d.lj0/(d.count*factors)
    cp = d.count*d.geometry["parallel_f"]
    geo = dict(d.geometry, parallel_f=0.)
    fn, kerr = _modes(lj,cp,geo,fq)

    def bath(f):
        series = _series_lj(lj, cp, f)
        x, den = branch_terms(f, series, **geo)
        return Z0*(1j*x)/(Z0*den+1j*x)

    mode = d.circuit.qubit_mode(fq,n01,bath)
    worst = np.min(mode["t1_s"],axis=1)
    coverage = np.clip((fq[:,0]-fq[:,-1])/1e9,0.,1.)
    full = _covers_band(fq[:, -1], fq[:, 0])
    return dict(ratio=ratio, offset=offset, low_hz=fq[:,-1], high_hz=fq[:,0],
                coverage=coverage, full_band=full, min_radiative_s=worst,
                min_modeled_s=1/np.max(mode["gamma_ext_s"]+mode["gamma_int_s"],axis=1),
                full_pass=full & (worst>=TARGET), max_mismatch_hz=np.max(abs(fn-fq),axis=1),
                max_loaded_mismatch_hz=np.max(abs(fn-mode["fq_loaded_hz"]),axis=1),
                min_notch_hz=fn.min(axis=1), max_notch_hz=fn.max(axis=1),
                min_cell_ej_ec_if_local=2*cp*PHI_REDUCED**2/(e**2*lj.max(axis=(0,2))),
                max_abs_kerr_hz=kerr.max(axis=1))


def devices(d, multipliers, q, spectrum, biases=129, headroom=False):
    """One current sweep per device. A two-point fit requires a selectable mutual ratio."""
    scales = np.asarray(multipliers,float)
    if (scales.ndim != 2 or scales.shape[1]!=2+2*d.count or
            not np.all(np.isfinite(scales) & (scales>0))):
        raise ValueError("Supply two positive EJ multipliers per SQUID")
    qpair = scales[:,:2]*(HEADROOM if headroom else 1.)
    fpairs = scales[:,2:].reshape(len(scales),d.count,2)
    umid, uend = q.inverse(5e9), q.inverse(4.5e9)
    mid = _flux(qpair,np.cos(np.pi*umid))
    stop = _flux(qpair,np.cos(np.pi*uend))
    start = _flux(qpair,1.)
    fm, fl = (_filter_anchor(d,fpairs,u) for u in (umid,uend))
    adjusted = (fl-fm)/(stop-mid)
    original = np.full(len(scales),d.ratio)
    maps = [(original,np.full(len(scales),d.offset)), (original,fm-original*mid),
            (adjusted,fm-adjusted*mid)]
    return {policy:_evaluate(d,spectrum,qpair,fpairs,start,stop,r,b,biases)
            for policy,(r,b) in zip(POLICIES,maps,strict=True)}


def _summary(metrics, size):
    t = metrics["min_radiative_s"][:size]
    passed = metrics["full_pass"][:size]
    pct = np.percentile(t,[5,50,95])
    mismatch = metrics["max_mismatch_hz"][:size]
    return dict(samples=size, min_s=min(t), p05_s=pct[0], median_s=pct[1], p95_s=pct[2],
                min_modeled_s=min(metrics["min_modeled_s"][:size]),
                median_modeled_s=np.median(metrics["min_modeled_s"][:size]),
                mean_coverage=np.mean(metrics["coverage"][:size]),
                min_coverage=min(metrics["coverage"][:size]),
                full_band_fraction=np.mean(metrics["full_band"][:size]),
                accessible_pass_fraction=np.mean(t>=TARGET), full_pass_fraction=np.mean(passed),
                median_mismatch_hz=np.median(mismatch), p95_mismatch_hz=np.percentile(mismatch,95),
                max_mismatch_hz=max(mismatch),
                max_loaded_mismatch_hz=max(metrics["max_loaded_mismatch_hz"][:size]),
                max_abs_kerr_hz=max(metrics["max_abs_kerr_hz"][:size]),
                min_cell_ej_ec_if_local=min(metrics["min_cell_ej_ec_if_local"][:size]))


def _batched(d, scales, q, spectrum, headroom):
    chunks = [devices(d,scales[i:i+128],q,spectrum,headroom=headroom)
              for i in range(0,len(scales),128)]
    return {policy:{k:np.concatenate([part[policy][k] for part in chunks])
                    for k in chunks[0][policy]} for policy in POLICIES}


def junction_sweep(out, designs):
    """The quoted spreads are uniform half-widths."""
    out.mkdir(parents=True,exist_ok=True)
    q = calibrate()
    spectrum = _spectrum(q)
    trials = 2048
    draws = np.random.default_rng(JUNCTION_SEED).uniform(-1,1,(trials,2+2*max(d.count for d in designs.values())))
    summary, details, curves = [], [], {}
    for label,d in designs.items():
        if d.count<=4:
            values = (-.01,0.,.01) if d.count==1 else (-.01,.01)
            corners = np.array(list(product(values,repeat=2+2*d.count)))
            endpoint = np.all(corners!=0,axis=1)
            groups = {"endpoints":endpoint}
            if d.count==1:
                groups["grid"] = np.ones(len(corners),bool)
            for headroom in (False,True):
                cases = _batched(d,1+corners,q,spectrum,headroom)
                if d.count==1:
                    # q1, q2, f1, f2 are fractional errors relative to the design under test.
                    columns = dict(zip(["q1","q2","f1","f2"],corners.T,strict=True))
                    ej_q = q.ej_sum*(HEADROOM if headroom else 1.)
                    columns.update(_pair_columns(1+corners[:,:2],ej_q,"qubit"))
                    ej_f = PHI_REDUCED**2/(h*d.lj0)
                    columns.update(_pair_columns(1+corners[:,2:],ej_f,"filter"))
                for policy,data in cases.items():
                    if d.count==1:
                        details.extend(broadcast_rows(dict(**columns,endpoint=endpoint,**data),
                                             design=label,policy=policy,headroom=headroom))
                    for kind,mask in groups.items():
                        metrics = {k:v[mask] for k,v in data.items()}
                        study = kind+"_headroom" if headroom else kind
                        summary.append(dict(design=label,study=study,bound=.01,policy=policy,
                                            **_summary(metrics,int(mask.sum()))))
        for bound,headroom in ((.005,False),(.01,False),(.02,False),(.05,False),(.01,True)):
            size = trials if bound==.01 else trials//2
            scales = 1+bound*draws[:size,:2+2*d.count]
            combined = _batched(d,scales,q,spectrum,headroom)
            for policy,data in combined.items():
                for n in (size//2,size):
                    summary.append(dict(design=label,study="headroom" if headroom else "uniform",
                                        bound=bound,policy=policy,**_summary(data,n)))
            if bound==.01 and not headroom:
                curves[label] = combined
    write_csv(out/"junction_sensitivity.csv",summary)
    write_csv(out/"junction_grid.csv",details)
    junction_figures(out, curves)


def driven_corners(out, design, biases=65, label="single"):
    """Combine single-SQUID ±1% endpoints, EJ headroom and the coherent drive.

    Use the same requested bare qubit energies for every device. With fixed EC
    and negligible loop L the charge matrix is then invariant. Invert the
    asymmetric qubit to find the actual current producing each requested gap.
    """
    if design.count != 1:
        raise ValueError("This combined stress test requires a single filter SQUID")
    q = calibrate()
    uq = np.linspace(0.,q.inverse(4.5e9),biases)
    qs = state(q,uq,9)
    scales = 1 + np.array(list(product((-.01,.01),repeat=4)))
    policies = devices(design,scales,q,_spectrum(q),biases,headroom=True)
    pairs = scales[:,:2]*HEADROOM
    u = _flux(pairs,np.cos(np.pi*uq[:,None])).T
    if not np.allclose(pair_gain(pairs[:,None,:],u),np.cos(np.pi*uq),atol=1e-12,rtol=0):
        raise ValueError("A headroom device cannot reach the full requested band")
    c = design.circuit
    rows = []
    for policy, settings in policies.items():
        uf = settings["ratio"][:,None]*u+settings["offset"][:,None]
        lj = design.lj0/pair_gain(scales[:,None,2:],uf)
        bath = terminated_bath("cpw",lj,**design.geometry)
        ro = c.readout(qs.fq_hz,bath,n01=qs.n01)
        for n in (0.,1.,5.,10.):
            y = driven_rates(design,qs,lj,ro,n)
            if np.min(y["overlap"]) <= .5 or not np.all(ro["valid"]):
                raise ValueError("Ambiguous transition or readout mode")
            rows.extend(broadcast_rows(dict(q1=scales[:,0]-1,q2=scales[:,1]-1,
                f1=scales[:,2]-1,f2=scales[:,3]-1,
                min_down_s=1/np.max(y["down_s"],axis=1),
                min_population_s=1/np.max(y["down_s"]+y["up_s"],axis=1),
                min_overlap=np.min(y["overlap"],axis=1),
                max_phase_rad=np.max(y["phase_peak_rad"],axis=1)),
                policy=policy,readout_photons=n))
    write_csv(out/f"driven_corners_{label}.csv",rows)
    return rows


def qubit_band(draw, spectrum, headroom, cq_error, biases):
    """Find the accessible part of the requested bare band on the actual device.

    For Cq' = a Cq the charge Hamiltonian is H(a EJ, EC)/a. The circuit
    susceptibility divided by Cq only depends on (n01/Cq)², so pass n01/a
    to the fixed-Cq mode solver. No coupling capacitor is retuned.
    """
    scale = 1 + cq_error*draw[:, 0]
    pairs = headroom*(1 + EJ_ERROR*draw[:, 1:3])*scale[:, None]
    inverse = CubicSpline(spectrum(spectrum.x)[:, 0], spectrum.x, extrapolate=False)
    start = _flux(pairs, inverse(5.5e9*scale))
    stop = _flux(pairs, inverse(4.5e9*scale))
    u = np.linspace(start, stop, biases, axis=1)
    f, n = np.moveaxis(spectrum(pair_gain(pairs[:, None], u)), -1, 0)
    return u, SimpleNamespace(fq_hz=f/scale[:, None], n01=n/scale[:, None])


def cell_inductance(lj0, pairs, flux, loop_h):
    """Small-signal inductance at zero transport current for equal loop arms.

    Pogorzalek et al., arXiv:1609.09041, Eqs. 2–6 give the symmetric case.
    With unequal junctions, the circulating current j (in units of nominal
    single-junction Ic) obeys asin(j/a)+asin(j/b)+Lloop*j/(2LJ0)=2πu.
    Each arm adds Lloop/2 in series. Cp shunts the complete cell.
    """
    if not loop_h:
        return lj0/pair_gain(pairs, flux)
    a, b = pairs[..., 0], pairs[..., 1]
    j = np.minimum(a, b)*np.sin(np.pi*flux)
    for _ in range(8):
        residual = np.arcsin(j/a) + np.arcsin(j/b) + loop_h*j/(2*lj0) - TAU*flux
        l1 = 2*lj0/np.sqrt(a*a-j*j) + loop_h/2
        l2 = 2*lj0/np.sqrt(b*b-j*j) + loop_h/2
        if np.max(abs(residual)) < 1e-12:
            return l1*l2/(l1+l2)
        j = j - 2*lj0*residual/(l1+l2)
    raise ValueError("No stable principal-branch circulating current")


def cell_variances(circuit, spec, lj, cp, geo, resistance, order=64):
    """Zero-temperature port integral for a string of unequal parallel LC cells."""
    nodes, weights = roots_legendre(order)
    result = np.zeros_like(lj)
    z = geo["line_ohm"]
    for x, weight in zip((1+nodes)/2, weights, strict=True):
        s = TAU*5e9*x/(1-x)
        tee = _connected_tee(circuit, spec, s) + 1/(s*geo["coupling_f"]) + s*geo["series_h"]
        t = np.tanh(s*geo["delay_s"])
        path = z*(tee + z*t)/(z + tee*t) + resistance
        cell = s*lj/(1 + s*s*lj*cp)
        # Each cell sees all other cells and the transformed tee in series.
        port = cell*(1 - cell/(path + cell.sum(axis=0)))
        result += weight*port/(2*x*(1-x))
    return hbar*result/(np.pi*PHI_REDUCED**2)


def trial(d, draw, spectrum, base, *, headroom=HEADROOM, controls=True, filter_caps=True,
          qubit_cap=True, width_hz=5000., resistance=.001, bare_ic=False, loop_h=0., biases=129):
    """Independent fabrication errors, fixed controls and a single ground return."""
    u, spec = qubit_band(draw, spectrum, headroom, CQ_ERROR if qubit_cap else 0., biases)
    ratio = d.ratio*(1 + RATIO_ERROR*draw[:, 3:4]) if controls else d.ratio
    offset = d.offset + OFFSET_ERROR*draw[:, 4:5] if controls else d.offset
    uf = ratio*u + offset
    if np.max(abs(uf)) > U_MAX or np.max(u) > U_MAX:
        raise ValueError("Outside the selected control lobe")
    n = d.count
    change = FILTER_C_ERROR if filter_caps else 0.
    cs = d.geometry["coupling_f"]*(1 + change*draw[:, 5:6])
    cp = n*d.geometry["parallel_f"]*(1 + change*draw[:, 6:6+n].T[..., None])
    geo = dict(d.geometry, coupling_f=cs, parallel_f=0.)
    pairs = 1 + EJ_ERROR*draw[:, 10:10+2*n].reshape(len(draw), n, 2)
    lj = cell_inductance(d.lj0/n, pairs.transpose(1, 0, 2)[:, :, None], uf, loop_h)
    circuit = _shunt(d.circuit, base, width_hz, "constant_G")
    if bare_ic:
        # Only when the nominal Ic is bare. The default already uses low-power LJ.
        lj = lj/(1 - .5*cell_variances(circuit, spec, lj, cp, geo, resistance))
    notch, _ = _modes(lj, cp, geo, spec.fq_hz)

    def load(f):
        series = _series_lj(lj, cp, f)
        return contact_load("cpw", f, series, resistance, geometry=geo)

    mode = circuit.qubit_mode(spec.fq_hz, spec.n01, lambda f: load(f)[0])
    through_ce = mode["gamma_ext_s"]
    _, line, contact = load(mode["fq_loaded_hz"])
    if resistance:
        radiative = through_ce*line/(line+contact)
    else:
        radiative = through_ce
    combined = through_ce + mode["gamma_int_s"]
    # With finite contact loss the clamped lossless zero is a tracking proxy.
    return dict(low_hz=spec.fq_hz[:, -1], high_hz=spec.fq_hz[:, 0],
                max_abs_bare_error_hz=np.max(abs(notch-spec.fq_hz), axis=1),
                max_abs_loaded_error_hz=np.max(abs(notch-mode["fq_loaded_hz"]), axis=1),
                min_rad_s=1/np.max(radiative, axis=1),
                min_line_contact_s=1/np.max(through_ce, axis=1),
                min_modeled_s=1/np.max(combined, axis=1))


def scenarios(spectrum):
    # Largest Cq suppresses the peak. Solve for EJ at the corresponding EC.
    scale = 1 + CQ_ERROR
    inverse = CubicSpline(spectrum(spectrum.x)[:, 0], spectrum.x)
    guarded = inverse(5.5e9*scale)/(scale*(1-EJ_ERROR))
    defaults = dict(headroom=HEADROOM, controls=True, filter_caps=True, qubit_cap=True,
                    width_hz=5000., resistance=.001, bare_ic=False, loop_h=0.)
    cases = {
        "junctions": dict(headroom=1., controls=False, filter_caps=False, qubit_cap=False),
        "with_headroom": dict(controls=False, filter_caps=False, qubit_cap=False),
        "with_controls": dict(filter_caps=False, qubit_cap=False),
        "with_filter_caps": dict(controls=False, qubit_cap=False),
        "fixed_cq": dict(qubit_cap=False),
        "combined": {},
        "guarded": dict(headroom=guarded),
        "ideal_contact": dict(resistance=0.),
        "lossy_contact": dict(resistance=.01),
        "bare_ic": dict(bare_ic=True),
        "loop_20ph": dict(loop_h=20e-12),
    }
    cases.update({f"internal_{k}khz": dict(width_hz=k*1e3) for k in (1, 2, 10)})
    return {label: defaults | opts for label, opts in cases.items()}


def combined_summary(data):
    full = _covers_band(data["low_hz"], data["high_hz"])
    row = dict(samples=len(full), full_coverage_fraction=np.mean(full),
               max_peak_deficit_hz=max(0., 5.5e9-min(data["high_hz"])),
               max_abs_bare_error_hz=max(data["max_abs_bare_error_hz"]),
               max_abs_loaded_error_hz=max(data["max_abs_loaded_error_hz"]))
    for key in ("rad", "line_contact", "modeled"):
        t = data[f"min_{key}_s"]
        row[f"{key}_min_s"] = min(t)
        row[f"{key}_p05_s"], row[f"{key}_median_s"] = np.percentile(t, [5, 50])
        row[f"{key}_accessible_fraction"] = np.mean(t >= TARGET)
        row[f"{key}_full_pass_fraction"] = np.mean(full & (t >= TARGET))
    return row


def combined_sweep(out, designs):
    """Run the combined draws and a separate set of aligned corners."""
    out.mkdir(parents=True, exist_ok=True)
    spectrum = _spectrum(calibrate())
    base = Circuit.from_targets(1.)  # Only Cr at the nominal 7 GHz sets Gint.
    draws = np.random.default_rng(COMBINED_SEED).uniform(-1, 1, (SAMPLES, 18))
    # Sign-align the two qubit junctions and all filter junctions within
    # their respective groups. This subset of corners is not a yield estimate.
    corners = np.array(list(product((-1., 1.), repeat=7)))[:, [0, 1, 1, 2, 3, 4]+[5]*4+[6]*8]
    cases = scenarios(spectrum)
    summary, loops, curves, details = [], [], {}, []
    for name, d in designs.items():
        for label, params in cases.items():
            parts = [trial(d, x, spectrum, base, **params) for x in np.split(draws, SAMPLES//64)]
            data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            for size in (SAMPLES//2, SAMPLES):
                metrics = combined_summary({k: v[:size] for k, v in data.items()})
                summary.append(dict(design=name, case=label, **params, **metrics))
            if label == "combined":
                curves[name] = data
                details.extend(broadcast_rows(dict(draw=np.arange(SAMPLES), **data), design=name))
            if label in ("combined", "guarded"):
                corner = trial(d, corners, spectrum, base, **params)
                summary.append(dict(design=name, case=label+"_corners", **params, **combined_summary(corner)))
        for ph in (0, 5, 10, 20, 50, 100):
            loop = ph*1e-12
            data = trial(d, np.zeros((1, 18)), spectrum, base, loop_h=loop,
                         biases=513, headroom=1., resistance=0.)
            loops.extend(broadcast_rows(data, design=name, loop_ph=ph, beta_l=loop*d.count/(TAU*d.lj0)))
    write_csv(out/"combined_summary.csv", summary)
    write_csv(out/"combined_draws.csv", details)
    write_csv(out/"loop_sensitivity.csv", loops)
    combined_figure(out, curves)
