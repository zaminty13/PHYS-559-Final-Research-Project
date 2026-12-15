"""Loss channels with Ce held at the 5 GHz match.

The 50-ohm line, readout shunt and filter ground-return contacts dissipate
independently. For peak voltages, P=G|V|²/2 and U=Cmode|V|²/2 at an isolated
weakly damped resonance. Thus Gamma=P/U. See Houck et al., PRL 101, 080502.
Widths labeled "nominal" are ordinary Hz at the original 7 GHz, 50 ohm mode.
"""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from filters.common import Z0
from filters.cpw import reference_design
from filters.reporting import broadcast_rows, write_csv
from models.transmon import calibrate, state

from .circuit import (
    _STUBS, _LINES, bath_impedance, inverse_lj, notch_frequency, terminated_bath, Circuit, TAU,
)
from .study import CASES, matched_circuit, settings, TARGETS_S, evaluate, intervals


def contact_load(kind, f, lj_h, resistance, *, geometry=None):
    """Get Zin and each dissipated power per squared rms input current (Ω).

    Add a series R at the CPW-SQUID ground return or at each shorted Yan stub.
    Keep the lines lossless. Use branch currents to resolve tiny stopband powers.
    """
    f = np.asarray(f)
    if not np.isfinite(resistance) or resistance < 0:
        raise ValueError("Ground-return resistance must be finite and nonnegative")
    if kind == "cpw":
        w = TAU*f
        geo = geometry or {}
        delay, zc = geo.get("delay_s", 2e-12), geo.get("line_ohm", Z0)
        c, s = np.cos(w*delay), np.sin(w*delay)
        # Normalize to Josephson-arm current so an open parallel LC is nonsingular.
        terminal_current = 1-w**2*lj_h*geo.get("parallel_f", 0.)
        v = resistance*terminal_current + 1j*w*lj_h
        d = c*terminal_current + 1j*s*v/zc
        series = 1j*w*geo.get("series_h", 0.) + 1/(1j*w*geo.get("coupling_f", 150e-15))
        h = c*v + 1j*zc*s*terminal_current + d*series
        junction_current = 1/(d+h/Z0)
        z = h*junction_current
        contact_current = terminal_current*junction_current
        line, loss = abs(z)**2/Z0, resistance*abs(contact_current)**2
    elif kind == "yan":
        z, line, loss = Z0, Z0, 0.
        for k in range(len(_STUBS)-1, -1, -1):
            theta = _STUBS[k]*f/7e9
            c, s = np.cos(theta), np.sin(theta)
            h, d = resistance*c + 1j*Z0*s, c + 1j*s*resistance/Z0
            denom = h+d*z
            downstream, ground = h/denom, z/denom
            line = line*abs(downstream)**2
            loss = loss*abs(downstream)**2 + resistance*abs(ground)**2
            z = z*downstream
            if k:
                theta = _LINES[k-1]*f/7e9
                c, s = np.cos(theta), np.sin(theta)
                downstream = 1/(c+1j*s*z/Z0)
                z = (c*z+1j*Z0*s)*downstream
                line, loss = line*abs(downstream)**2, loss*abs(downstream)**2
    else:
        raise ValueError("Ground-return study supports the CPW and Yan filters")
    return (z if np.iscomplexobj(f) else line+loss+1j*z.imag), line, loss


def _shunt(circuit, reference, width_hz, law):
    """Match G at 7 GHz. Real dielectric loss can depend on power."""
    g7 = TAU*reference.cr_f*width_hz
    if law == "constant_G":
        return replace(circuit, gint_s=g7, dielectric_f=0.)
    if law == "dielectric":
        return replace(circuit, gint_s=0., dielectric_f=g7/(TAU*reference.fr_hz))
    raise ValueError("Unknown readout-loss law")


def _budget(c, s, kind, lj, r, *, aligned=False, readout=False, geometry=None):
    def split(f):
        return contact_load(kind, f, lj, r, geometry=geometry)
    bath = (lambda f: split(f)[0]) if r else terminated_bath(kind, lj, **(geometry or {}))
    mode = c.qubit_mode(s.fq_hz, s.n01, bath, exact_short=aligned if r == 0 else False)
    output = mode["gamma_ext_s"]  # Total conductance reached through Ce.
    if r:
        _, line, contact = split(mode["fq_loaded_hz"])
        radiated = output*line/(line+contact)
        absorbed = output*contact/(line+contact)
    else:
        radiated = output
        absorbed = np.zeros_like(output)
    rates = (radiated, absorbed, mode["gamma_int_s"])
    if not readout:
        return rates
    ro = c.readout(s.fq_hz,bath,n01=s.n01)
    remote = ro["kappa_ext_hz"]
    if r:
        _, line, contact = split(ro["fr_hz"])
        remote = remote*line/(line+contact)
    return rates, remote, ro


def _limits(c, ref, s, kind, lj, law, targets, *, geometry=None):
    """Root-solve the worst bias with freshly loaded modes at every trial width."""
    @lru_cache(maxsize=32)
    def channels(width):
        return _budget(_shunt(c, ref, width, law), s, kind, lj, 0., geometry=geometry)
    def equal(width, reducer):
        line, _, internal = channels(width)
        return reducer(internal-line)
    first = brentq(equal, 0., 10e6, args=(np.max,), xtol=1e-9)
    every = brentq(equal, 0., 10e6, args=(np.min,), xtol=1e-9)
    rows = []
    for target in targets:
        def residual(width):
            return np.max(sum(channels(width))) - 1/target
        limit = (brentq(residual,0.,10e6,xtol=1e-6) if residual(0.) <= 0 else np.nan)
        rows.append(dict(kind=kind, law=law, target_s=target, max_internal_width_hz=limit,
                         int_dominates_at_any_bias_above_hz=first,
                         int_dominates_at_all_biases_above_hz=every))
    return rows


def _mismatch(c, ref, s, law, width, r, targets):
    """All-bias lifetime-only intersections, with qubit bias fixed on each row.

    Each grid position is a common deliberate notch displacement from the bare
    transmon. These are electrical intervals before actuator/readout constraints.
    """
    c = _shunt(c, ref, width, law)
    fq, n = s.fq_hz[:,None], s.n01[:,None]
    def worst(delta):
        lj = inverse_lj("cpw", fq+delta)
        bath = (lambda f: contact_load("cpw", f, lj, r)[0]) if r else (
            lambda f: bath_impedance("cpw", f, lj))
        y = c.qubit_mode(fq, n, bath)
        return np.max(y["gamma_ext_s"]+y["gamma_int_s"], axis=0)
    grid = np.linspace(-750e6,750e6,601)
    maxima = np.concatenate([worst(x) for x in np.array_split(grid,8)])
    targets = np.asarray(targets)
    passed = maxima <= 1/targets[:,None]
    components = intervals(grid, passed, lambda row,x: worst(x) <= 1/targets[row])
    return [dict(target_s=t, component=j if family else -1, low_hz=a, high_hz=b,
                 scan_limited=(a==grid[0] or b==grid[-1]))
            for t,family in zip(targets,components,strict=True)
            for j,(a,b) in enumerate(family or [(np.nan,np.nan)])]


def run(out, matched):
    """Reuse the audit’s 5 GHz matches while changing the loss channels."""

    q = calibrate()
    uq = np.linspace(0., q.inverse(4.5e9), 257)
    s, mid = state(q,uq), state(q,q.inverse(5e9))
    _, actuator, peak = reference_design()
    base = Circuit.from_targets(mid.n01,kappa_int_hz=100e3)
    scans, limits, mismatch = [], [], []
    for case in ("none","lc_shared","cpw_shared","yan","cpw_dressed"):
        c = matched[case]
        kind, lj, _, _, aligned = settings(c,case,s,uq,actuator.ratio,peak)
        scenarios = [(law,w,0.) for law in ("constant_G","dielectric")
                     for w in (0.,100.,1000.,2000.,5000.,1e4,5e4,1e5,1e6)]
        if kind in ("cpw","yan"):
            scenarios += [("constant_G",w,r) for w in (0.,5000.,1e5) for r in (1e-4,.001,.01,.1)]
        for law,width,r in scenarios:
            device = _shunt(c,base,width,law)
            rates, kext, ro = _budget(device,s,kind,lj,r,aligned=aligned,readout=True)
            line, filt, intr = rates
            total = line+filt+intr
            i = np.argmax(total)
            def min_t1(rate):
                return 1/np.max(rate) if np.any(rate) else np.inf
            scans.append(dict(case=case,law=law,nominal_internal_width_hz=width,contact_ohm=r,
                min_radiative_t1_s=min_t1(line),min_filter_plus_line_t1_s=min_t1(line+filt),
                min_modeled_t1_s=min_t1(total),worst_bare_fq_hz=s.fq_hz[i],
                line_rate_at_worst_s=line[i],filter_rate_at_worst_s=filt[i],
                readout_int_rate_at_worst_s=intr[i],min_remote_readout_width_hz=min(kext),
                max_remote_readout_width_hz=max(kext),min_total_readout_width_hz=min(ro["kappa_hz"]),
                max_total_readout_width_hz=max(ro["kappa_hz"]),valid_readout_mode=all(ro["valid"])))
        if case!="cpw_dressed":
            for law in ("constant_G","dielectric"):
                limits.extend(_limits(c,base,s,kind,lj,law,TARGETS_S))
    settings_grid = [
        (100,5,"constant_G",0.,0.), (100,5,"constant_G",5000.,0.),
        (100,5,"constant_G",1e5,0.), (100,5,"dielectric",1e5,0.),
        (100,5,"constant_G",0.,.01), (100,5,"constant_G",5000.,.01),
        (50,5,"constant_G",0.,0.), (150,5,"constant_G",0.,0.),
        (100,1,"constant_G",0.,0.), (100,10,"constant_G",0.,0.)]
    sample = state(q,uq[::2])
    for g,k,law,width,r in settings_grid:
        ref = Circuit.from_targets(mid.n01,g_hz=g*1e6,kappa_ext_hz=k*1e6,kappa_int_hz=100e3)
        target = ref.readout(mid.fq_hz, n01=mid.n01)["kappa_ext_hz"]
        calibrated = matched_circuit(ref, "cpw_shared", mid, q.inverse(5e9), actuator.ratio, peak, target)
        for row in _mismatch(calibrated,ref,sample,law,width,r,TARGETS_S):
            mismatch.append(dict(g_ref_mhz=g,kext_ref_mhz=k,law=law,
                                 nominal_internal_width_hz=width,contact_ohm=r,**row))
    out = Path(out)
    for filename, rows in (("loss_sensitivity",scans),("internal_loss_limits",limits),
                           ("loss_mismatch",mismatch)):
        write_csv(out/(filename+".csv"),rows)


WIDTHS_HZ = (0., 1e3, 2e3, 5e3, 1e4, 1e5)


def compare(out, designs):
    """Compare fixed fabricated circuits, matched at 5 GHz, across two internal loss laws.

    Only the independent controls follow a new trajectory when the internal bath
    changes. All widths are energy linewidths in Hz, referred to the original Cr.
    """

    out = Path(out)
    q = calibrate()
    _, actuator, peak = reference_design()
    anchor = q.inverse(5e9)
    uq = np.unique(np.r_[np.linspace(0., q.inverse(4.5e9), 257), anchor])
    iref = np.searchsorted(uq, anchor)
    s = state(q, uq, levels=9)
    ref = s[iref]
    base = Circuit.from_targets(ref.n01, kappa_int_hz=5000.)
    target = base.readout(ref.fq_hz, n01=ref.n01)["kappa_ext_hz"]
    summary, limits, contacts = [], [], []
    quantities = ("gamma_ext_s", "gamma_int_s", "t1_s", "two_channel_t1_s", "chi_hz",
                  "kappa_ext_hz", "kappa_int_hz", "kappa_hz", "fr_hz", "ratio")

    def trajectories():
        for case in (*CASES, *designs):
            design = designs.get(case)
            if design is None:
                c = matched_circuit(base, case, ref, anchor, actuator.ratio, peak, target)
                geometry = {}
            else:
                c, geometry = design.circuit, design.geometry
            for law in ("constant_G", "dielectric"):
                crossing_at_zero_loss = False
                for width in WIDTHS_HZ:
                    device = _shunt(c, base, width, law)
                    if design is None:
                        kind, lj, uf, aligned, dressed = settings(device, case, s, uq, actuator.ratio, peak)
                    else:
                        kind, aligned, dressed = "cpw", False, False
                        uf = design.ratio*uq + design.offset
                        lj = design.inductance(uq)
                    fn = (notch_frequency(kind, lj, **geometry) if lj is not None
                          else np.full_like(uq, np.nan))
                    y = evaluate(device, kind, s, lj, aligned=aligned, dressed_aligned=dressed,
                                 geometry=geometry)
                    anchor_width = y["kappa_ext_hz"][iref]
                    if abs(anchor_width-target) > 1:
                        raise ValueError(f"{case} misses the external linewidth match at 5 GHz")
                    labels = dict(case=case, law=law, nominal_internal_width_hz=width)
                    fields = dict(uq=uq, uf=uf, fq_hz=s.fq_hz, fq_loaded_hz=y["fq_loaded_hz"],
                                  notch_hz=fn, delta_hz=fn-s.fq_hz,
                                  loaded_delta_hz=fn-y["fq_loaded_hz"], readout_ok=y["readout_ok"])
                    fields.update({key:y[key] for key in quantities})
                    yield from broadcast_rows(fields, **labels)
                    row = dict(**labels, ce_f=c.ce_f, reference_ext_hz=anchor_width,
                               max_abs_delta_hz=np.max(abs(fields["delta_hz"])),
                               max_abs_loaded_delta_hz=np.max(abs(fields["loaded_delta_hz"])),
                               all_readout_ok=np.all(y["readout_ok"]),
                               radiative_pass_10ms=np.min(y["t1_s"]) >= .01,
                               two_channel_pass_10ms=np.min(y["two_channel_t1_s"]) >= .01)
                    for key in quantities:
                        row["min_"+key] = np.min(y[key])
                        row["max_"+key] = np.max(y[key])
                    # A change of sign certifies an ideal short between samples.
                    delta = fields["loaded_delta_hz"]
                    crossing = np.min(delta) <= 0 <= np.max(delta)
                    if width == 0:
                        crossing_at_zero_loss = crossing
                    row["ideal_short_in_band"] = bool(crossing or np.any(dressed))
                    row["sampled_max_t1_s"] = row["max_t1_s"]
                    if row["ideal_short_in_band"]:
                        row["max_t1_s"] = np.inf
                        if width == 0:
                            row["max_two_channel_t1_s"] = np.inf
                    summary.append(row)
                if case.endswith(("_dressed", "_independent")):
                    continue  # Crossover thresholds refer to fixed shared or passive hardware.
                for row in _limits(c, base, s, kind, lj, law, TARGETS_S, geometry=geometry):
                    if crossing_at_zero_loss:
                        row["int_dominates_at_any_bias_above_hz"] = 0.
                    limits.append(dict(case=case, **row))
            if design is not None or case in ("yan", "cpw_shared"):
                # One terminal contact for the entire CPW branch, including an array,
                # or one per grounded Yan stub. This does not model inter-cell loss.
                for width in (0., 5e3, 1e4):
                    device = _shunt(c, base, width, "constant_G")
                    for resistance in (1e-4, 1e-3, .01, .1):
                        line, ground, internal = _budget(device, s, kind, lj, resistance,
                                                         geometry=geometry)
                        total = line+ground+internal
                        i = np.argmax(total)
                        contacts.append(dict(case=case, nominal_internal_width_hz=width,
                            contact_ohm=resistance, min_radiative_t1_s=1/max(line),
                            min_line_and_filter_t1_s=1/max(line+ground),
                            min_modeled_t1_s=1/total[i], worst_bare_fq_hz=s.fq_hz[i],
                            line_rate_at_worst_s=line[i], filter_rate_at_worst_s=ground[i],
                            readout_int_rate_at_worst_s=internal[i]))

    write_csv(out/"linewidth_trajectories.csv", trajectories())
    write_csv(out/"linewidth_summary.csv", summary)
    write_csv(out/"linewidth_limits.csv", limits)
    write_csv(out/"ground_return.csv", contacts)
    _plot_comparison(out, summary)
    return summary


def _plot_comparison(out, rows):
    import matplotlib.pyplot as plt

    styles = {
        "none": ("No filter", "#35383a"), "lc_shared": ("Shared LC", "#80623d"),
        "lc_independent": ("LC · bare alignment", "#80623d"),
        "cpw_shared": ("Shared CPW", "#37618c"),
        "cpw_independent": ("CPW · bare alignment", "#37618c"),
        "original_40fF": ("CPW · 40 fF", "#ad5313"), "single": ("Single SQUID", "#087e83"),
        "array": ("SQUID array", "#684298"), "yan": ("Yan N4", "#b04470"),
        "single_800": ("Single · 800 fF", "#3961a0"),
    }
    data = {(r["case"],r["law"],r["nominal_internal_width_hz"]):r for r in rows}
    fig, (ax, loss) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    cases = [case for case in styles if (case,"constant_G",5000.) in data]
    for i,case in enumerate(cases):
        name, color = styles[case]
        row = data[case,"constant_G",5000.]
        left, right = row["min_two_channel_t1_s"]*1e3, row["min_t1_s"]*1e3
        ax.plot([left,right],[i,i],color=color,alpha=.6)
        ax.scatter(right,i,facecolor="white",edgecolor=color,s=40,zorder=3,
                   label="Radiative" if i==0 else None)
        ax.scatter(left,i,color=color,s=16,zorder=4,label="With 5 kHz internal loss" if i==0 else None)
    ax.set(xscale="log",yticks=np.arange(len(cases)),yticklabels=[styles[k][0] for k in cases],
           xlabel="Minimum lifetime (ms)", title="Matched readout at 5 GHz")
    ax.invert_yaxis()
    ax.axvline(10,color="0.4",ls=":",lw=1)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.32),ncol=2,frameon=False,fontsize=9)
    widths = np.array(WIDTHS_HZ[1:])
    for case, marker, size in (("cpw_shared","o",6), ("single","D",4), ("yan","x",3)):
        if case not in cases:
            continue
        name, color = styles[case]
        if case == "single" and "array" in cases:
            name = "Single / array"
        for law, line, tag in (("constant_G", "-", "constant G"), ("dielectric", "--", "dielectric")):
            life = [1e3*data[case,law,width]["min_two_channel_t1_s"] for width in widths]
            loss.loglog(widths/1e3, life, line, color=color, marker=marker,
                        ms=size, mfc="none", lw=1.2, label=f"{name} · {tag}")
    loss.axhline(10, color="0.4", ls=":", lw=1)
    loss.set(xticks=widths/1e3, xticklabels=["1","2","5","10","100"],
             xlabel="Nominal internal readout linewidth (kHz)",
             ylabel="Minimum two-channel lifetime (ms)",title="Readout loss narrows the lifetime gap")
    handles, names = loss.get_legend_handles_labels()
    order = [*range(0, len(names), 2), *range(1, len(names), 2)]
    loss.legend([handles[i] for i in order], [names[i] for i in order],
                loc="lower center", bbox_to_anchor=(.5,-.37), ncol=2, frameon=False, fontsize=8)
    for axis in (ax,loss):
        axis.grid(alpha=.18)
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"linewidth_comparison.png",dpi=175)
    plt.close(fig)
