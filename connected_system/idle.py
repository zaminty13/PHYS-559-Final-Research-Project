"""Compare the original circuits and vary the shared controls at fixed hardware.

The offset trim is set once at the actual 5 GHz bare qubit bias.
Keep the same current interval even when a device misses a band edge.
"""
from dataclasses import replace
from itertools import product

import numpy as np

from filters.cpw import reference_design
from filters.lc import U_MAX
from filters.reporting import broadcast_rows, write_csv
from models.transmon import calibrate, charge_chi_hz, chi_hz, dressed_chi_hz, state
from shared_control.tracking import HIGH, LOW

from . import loss, nonlinear, plotting
from .circuit import Circuit, inverse_lj, notch_frequency, terminated_bath
from .study import (
    CASES, TARGETS_S, evaluate, intervals, matched_circuit, mismatch_scan, settings, trajectory,
)


def nominal(out, base, q, uq, ratio, peak, s, ref, ur):
    target = base.readout(ref.fq_hz, n01=ref.n01)["kappa_ext_hz"]
    baseline = trajectory(base, "none", s, uq, ratio, peak)
    summary, traces, checks, matched = [], [], [], {}
    sample_flux = np.array([q.inverse(f) for f in [4.5e9, 5e9, 5.5e9]])
    sample = state(q, sample_flux, levels=11)
    unfiltered = evaluate(base, "none", sample)
    fr, g = unfiltered["fr_uncoupled_hz"], unfiltered["g_hz"]
    write_csv(out/"chi_decomposition.csv", broadcast_rows(dict(
        fq_hz=sample.fq_hz, alpha_hz=sample.alpha_hz, fr_hz=fr, g_hz=g,
        n12_over_n01=abs(sample.charge[:,1,2])/sample.n01,
        ec_duffing_hz=chi_hz(sample.fq_hz, -q.ec, fr, g),
        duffing_hz=unfiltered["duffing_chi_hz"],
        adjacent_rwa_hz=charge_chi_hz(sample, fr, g, levels=3, rotating_only=True),
        all_rwa_hz=charge_chi_hz(sample, fr, g, rotating_only=True),
        full_5_hz=charge_chi_hz(sample, fr, g, levels=5),
        full_11_hz=unfiltered["chi_hz"],
        dressed_11_7_hz=dressed_chi_hz(sample,fr,g,photons=7))))
    for comparison in ("A", "B"):
        curves = {}
        for case in CASES:
            c = (base if comparison == "A" else matched_circuit(base, case, ref, ur, ratio, peak, target))
            if comparison == "B":
                matched[case] = c
            y = trajectory(c, case, s, uq, ratio, peak)
            y["improvement"] = y["t1_s"]/baseline["t1_s"]
            curves[case] = y
            label = dict(comparison=comparison, case=case)
            traces.extend(broadcast_rows(y, **label))
            mid = trajectory(c, case, ref, ur, ratio, peak)
            row = dict(**label, ce_f=c.ce_f, target_kappa_ext_hz=target,
                       reference_ext_hz=mid["kappa_ext_hz"], reference_fr_hz=mid["fr_hz"],
                       min_t1_s=min(y["t1_s"]), min_bare_t1_s=min(y["bare_t1_s"]),
                       min_two_channel_t1_s=min(y["two_channel_t1_s"]),
                       max_two_channel_t1_s=max(y["two_channel_t1_s"]),
                       min_improvement=min(y["improvement"]), readout_all=np.all(y["readout_ok"]),
                       min_participation=min(y["participation"]),
                       max_abs_error_hz=np.max(abs(y["delta_hz"])))
            for key in ("gamma_ext_s","gamma_int_s","chi_hz","duffing_chi_hz","ratio","kappa_ext_hz",
                        "kappa_int_hz","kappa_hz","fr_hz","g_hz","delta_q_hz"):
                row["min_"+key] = min(y[key])
                row["max_"+key] = max(y[key])
            summary.append(row)
            x = trajectory(c, case, sample, sample_flux, ratio, peak)
            kind, lj, _, _, _ = settings(c, case, sample, sample_flux, ratio, peak)
            bath = terminated_bath(kind, lj)
            qp = c.pole(sample.fq_hz, bath, readout=False, n01=sample.n01)
            rp = c.pole(sample.fq_hz, bath, n01=sample.n01)
            exact = dressed_chi_hz(sample, x["fr_uncoupled_hz"], x["g_hz"], photons=6)
            checks.extend(broadcast_rows(dict(fq_hz=sample.fq_hz, fq_loaded_hz=x["fq_loaded_hz"],
                fq_pole_hz=qp.real, gamma_sum_s=x["gamma_ext_s"]+x["gamma_int_s"],
                gamma_pole_s=-4*np.pi*qp.imag, fr_hz=x["fr_hz"], fr_pole_hz=rp.real,
                kappa_hz=x["kappa_hz"], kappa_pole_hz=-2*rp.imag, t1_s=x["t1_s"],
                formula_chi_hz=x["duffing_chi_hz"], charge_chi_hz=x["chi_hz"],
                diagonal_chi_hz=exact), **label))
        plotting.figures(out, comparison, curves)
    for name, rows in (("architecture_summary",summary),("trajectories",traces),("pole_and_chi_checks",checks)):
        write_csv(out/(name+".csv"),rows)
    return matched


def junction_lj(lj0, uf, asymmetry=0.):
    """Use fixed total Ic and negligible loop inductance."""
    if (not np.isfinite([lj0, asymmetry]).all() or lj0 <= 0 or abs(asymmetry) > 1
            or not np.isfinite(uf).all() or np.any(np.abs(uf) > U_MAX)):
        raise ValueError("Require valid asymmetry and flux inside the archived SQUID operating lobe")
    phase = np.pi * np.asarray(uf)
    return lj0 / np.hypot(np.cos(phase), asymmetry * np.sin(phase))


def anchor_offset(kind, lj0, ratio, uq_anchor, asymmetry=0., geometry=None, target_hz=5e9):
    """Trim the filter at one known qubit bias."""
    needed = inverse_lj(kind, target_hz, **(geometry or {}))
    factor = lj0 / needed
    if abs(asymmetry) >= 1 or not abs(asymmetry) <= factor <= 1:
        raise ValueError("Anchor cannot be reached on this filter")
    uf = np.arccos(np.sqrt((factor**2-asymmetry**2)/(1-asymmetry**2))) / np.pi
    if uf > U_MAX:
        raise ValueError("Anchor requires a flux outside the chosen SQUID lobe")
    return uf - ratio * uq_anchor


def _response(circuit, kind, s, lj0, uf, asymmetry=0., geometry=None):
    lj = junction_lj(lj0, uf, asymmetry)
    freq = notch_frequency(kind, lj, **(geometry or {}))
    # A bare-frequency short can still radiate at the dressed pole.
    same = np.abs(freq - s.fq_hz) < 1e-4
    obs = evaluate(circuit, kind, s, lj, aligned=same, geometry=geometry)
    return dict(notch_hz=freq, delta_hz=freq - s.fq_hz, **obs)


def _bounds(obs):
    """Take extremes over the current sweep."""
    return dict(min_t1_s=np.min(obs["t1_s"], axis=-1),
                max_abs_delta_hz=np.max(abs(obs["delta_hz"]), axis=-1),
                chi_min_hz=np.min(obs["chi_hz"], axis=-1), chi_max_hz=np.max(obs["chi_hz"], axis=-1),
                kappa_min_hz=np.min(obs["kappa_hz"], axis=-1), kappa_max_hz=np.max(obs["kappa_hz"], axis=-1),
                min_readout_ratio=np.min(obs["ratio"], axis=-1), readout_ok_all=np.all(obs["readout_ok"], axis=-1))


def _ratio_study(circuits, q, uq, reference_ratio, peak):
    s = state(q, uq)
    anchor = q.inverse(5e9)
    targets = np.asarray(TARGETS_S)
    ratios = np.unique(np.r_[np.linspace(.8, 1.2, 81), reference_ratio, round(reference_ratio, 2)])
    offsets = np.linspace(-.03, .03, 61)
    rows, edges = [], []
    for kind in ("lc", "cpw"):
        circuit = circuits[kind]
        lj0 = inverse_lj(kind, peak)
        # For each ratio slice b is either fixed or set once at the 5 GHz anchor.
        # Offset slices hold r fixed at representative rounded and archived values.
        slices = [("ratio", b) for b in [-.01, -.005, 0., .005, .01, None]]
        slices += [("offset", r) for r in sorted({1., round(reference_ratio, 2), reference_ratio, 1.04})]
        for axis, fixed in slices:
            grid = ratios if axis == "ratio" else offsets
            def scan(x):
                r = x if axis == "ratio" else np.full_like(x, fixed)
                b = x if axis == "offset" else (anchor_offset(kind, lj0, r, anchor) if fixed is None
                                                  else np.full_like(x, fixed))
                obs = _response(circuit, kind, s, lj0, r[:, None]*uq + b[:, None])
                return r, b, _bounds(obs)
            r, b, metrics = scan(grid)
            label = dict(architecture=kind, scanned=axis,
                         calibration="5GHz_static_offset" if fixed is None else "fixed",
                         fixed_parameter=fixed)
            rows.extend(broadcast_rows(dict(mutual_ratio=r, offset=b, **metrics), **label))
            passed = metrics["readout_ok_all"] & (metrics["min_t1_s"] >= targets[:, None])
            def rule(i, x):
                m = scan(x)[2]
                return m["readout_ok_all"] & (m["min_t1_s"] >= targets[i])
            tol = 2e-5 if axis == "ratio" else 2e-6
            for target, components in zip(targets, intervals(grid, passed, rule, precision_hz=tol), strict=True):
                for low, high in components or [(None, None)]:
                    edges.append(dict(**label, target_s=target, low=low, high=high,
                                      scan_low=grid[0], scan_high=grid[-1], precision=tol,
                                      low_scan_limited=low == grid[0], high_scan_limited=high == grid[-1]))
    return rows, edges


def _devices():
    """Vary total EJ, junction asymmetry and barrier area separately."""
    for qscale, fscale in product((.99, 1., 1.01), repeat=2):
        yield ("ej_factorial", qscale, fscale, 0., 0., 0., 0.)
    for dq, df in ((.15, 0.), (0., .15), (.15, .15)):
        yield ("asymmetry", 1., 1., dq, df, 0., 0.)
    # A separately peak-matched design with an illustrative 5 fF terminal barrier
    # capacitance. Paired cases change only whether Cp follows the junction area.
    for fscale in (.99, 1., 1.01):
        for group, capacitance in (("constant_barrier_cap", 5e-15), ("area_scales_barrier_cap", 5e-15*fscale)):
            yield (group, 1., fscale, 0., 0., 5e-15, capacitance)


def _device_study(circuit, nominal_q, uq, ratio, peak):
    traces, summaries, bands = [], [], []
    targets = np.array(TARGETS_S)
    spectra = {}
    for group, qs, fs, dq, df, base_cap, cap in _devices():
        # Filter variation leaves the bare transmon spectrum unchanged.
        if (qs,dq) not in spectra:
            q = replace(nominal_q, ej_sum=nominal_q.ej_sum * qs, d=dq)
            uq_anchor = q.inverse(5e9)
            currents = np.unique(np.r_[uq, uq_anchor])
            spectra[qs,dq] = q, uq_anchor, currents, state(q,currents)
        q, uq_anchor, currents, s = spectra[qs,dq]
        lj0 = inverse_lj("cpw", peak, parallel_f=base_cap) / fs
        geometry = {"parallel_f": cap}
        for calibration in ("fixed", "5GHz_static_offset"):
            offset = (0. if calibration == "fixed" else
                      anchor_offset("cpw", lj0, ratio, uq_anchor, df, geometry))
            labels = dict(scenario=group, qubit_ej_scale=qs, filter_ej_scale=fs, qubit_asymmetry=dq,
                          filter_asymmetry=df, parallel_f=cap, calibration=calibration,
                          mutual_ratio=ratio, offset=offset)
            def at(x, levels):
                return _response(circuit, "cpw", levels, lj0, ratio*x+offset, df, geometry)
            obs = at(currents, s)
            keys = ("notch_hz", "delta_hz", "fq_loaded_hz", "t1_s", "gamma_ext_s", "chi_hz", "fr_hz",
                    "kappa_ext_hz", "kappa_hz", "ratio", "readout_ok")
            traces.extend(broadcast_rows(dict(uq=currents, uf=ratio*currents+offset, fq_hz=s.fq_hz,
                                         **{k:obs[k] for k in keys}), **labels))
            summaries.append(dict(**labels, min_fq_hz=min(s.fq_hz), max_fq_hz=max(s.fq_hz),
                                  min_notch_hz=min(obs["notch_hz"]), max_notch_hz=max(obs["notch_hz"]),
                                  **_bounds(obs)))
            passed = obs["readout_ok"] & (obs["t1_s"] >= targets[:, None])
            def rule(i, x):
                values = at(x, state(q, x))
                return values["readout_ok"] & (values["t1_s"] >= targets[i])
            for target, components in zip(targets, intervals(currents, passed, rule, precision_hz=1e-7), strict=True):
                ranges = []
                for a, b in components:
                    # Limit the reported qualified frequency range to the requested band.
                    low, high = max(LOW, q.frequency(b)), min(HIGH, q.frequency(a))
                    if high >= low:
                        ranges.append((low, high))
                fraction = sum(high-low for low, high in ranges)/(HIGH-LOW)
                for low, high in ranges or [(None, None)]:
                    bands.append(dict(**labels, target_s=target, low_hz=low, high_hz=high,
                                      fraction_of_requested_band=fraction))
    return traces, summaries, bands


def _current_example(circuit, q, ratio, peak):
    anchor = q.inverse(5e9)
    lj0 = inverse_lj("cpw", peak)
    rows = []
    for mode in ("shared_current", "filter_flux_only"):
        for step in (-.001, 0., .001):
            uq = anchor + (step if mode == "shared_current" else 0.)
            uf = ratio*(anchor + step)
            s = state(q, uq)
            obs = _response(circuit, "cpw", s, lj0, uf)
            rows.append(dict(perturbation=mode, normalized_step=step, uq=uq, uf=uf, fq_hz=s.fq_hz,
                             **{k:obs[k] for k in ("notch_hz","delta_hz","t1_s","chi_hz","kappa_hz","ratio")}))
    return rows


def control_sweeps(out, circuits, qubit, uq, ratio, peak_hz):
    """Write ratio, static-offset and fabrication sensitivities under out/variation."""
    out = out / "variation"
    uq = np.unique(uq)
    ratio_rows, ratio_edges = _ratio_study(circuits, qubit, uq, ratio, peak_hz)
    cpw = circuits["cpw"]
    traces, summary, bands = _device_study(cpw, qubit, uq, ratio, peak_hz)
    for name, rows in (("ratio_offset_samples", ratio_rows), ("ratio_offset_intervals", ratio_edges),
                       ("device_trajectories", traces), ("device_summary", summary),
                       ("device_qualified_bands", bands), ("current_perturbation", _current_example(cpw, qubit, ratio, peak_hz))):
        write_csv(out / f"{name}.csv", rows)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    q = calibrate()
    _, actuator, peak = reference_design()
    uq = np.linspace(0., q.inverse(4.5e9), 257)
    u_anchor = q.inverse(5e9)
    s, ref = state(q, uq), state(q, u_anchor)
    base = Circuit.from_targets(ref.n01, kappa_int_hz=.1e6)
    matched = nominal(out, base, q, uq, actuator.ratio, peak, s, ref, u_anchor)
    scan, sensitivity = [], []
    for g in (50, 100, 150):
        for k in (1, 5, 10):
            c = Circuit.from_targets(ref.n01, g_hz=g*1e6, kappa_ext_hz=k*1e6, kappa_int_hz=.1e6)
            scan.extend(broadcast_rows(dict(fq_hz=s.fq_hz, cg_f=c.cg_f, ce_f=c.ce_f,
                                   **evaluate(c,"none",s)),
                              target_g_mhz=g,target_kext_mhz=k))
            target = c.readout(ref.fq_hz, n01=ref.n01)["kappa_ext_hz"]
            for kind in ("lc", "cpw"):
                case = kind + "_shared"
                calibrated = matched_circuit(c, case, ref, u_anchor, actuator.ratio, peak, target)
                for policy, controls in (("shared", uq), ("held_at_5ghz_qubit_setting", u_anchor)):
                    # For parked control, tune the qubit and leave the filter at its 5 GHz bias.
                    _, lj, _, _, _ = settings(calibrated, case, s, controls, actuator.ratio, peak)
                    y = evaluate(calibrated, kind, s, lj)
                    sensitivity.append(dict(kind=kind, policy=policy, target_g_mhz=g,
                        target_kext_mhz=k, ce_f=calibrated.ce_f, reference_ext_hz=target,
                        min_t1_s=min(y["t1_s"]), min_ratio=min(y["ratio"]),
                        min_two_channel_t1_s=min(y["two_channel_t1_s"]),
                        min_kext_hz=min(y["kappa_ext_hz"]), max_kext_hz=max(y["kappa_ext_hz"]),
                        all_readout_ok=y["readout_ok"].all(),
                        **{f"full_band_joint_{int(round(t*1e6))}us":bool(np.all(
                            y["readout_ok"] & (y["t1_s"] >= t))) for t in TARGETS_S}))
    write_csv(out/"no_filter_parameter_sweep.csv",scan)
    write_csv(out/"coupling_sensitivity.csv",sensitivity)
    shared = {kind:matched[kind+"_shared"] for kind in ("lc","cpw")}
    mismatch = mismatch_scan(out, shared, q, uq, actuator.ratio, peak)
    plotting.mismatch_figures(out / "tolerance", mismatch)
    control_sweeps(out, shared, q, uq, actuator.ratio, peak)
    nonlinear.geometry_sweep(out, shared["cpw"], q, uq, actuator.ratio, peak)
    loss.run(out, matched)
    nonlinear.vacuum_sweep(out, shared["cpw"], q, uq, actuator.ratio, peak)
