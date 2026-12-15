"""LC and CPW two-port results, plotted from the same rows as the CSVs."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .tracking import attenuation

STYLES = {
    "ideal": ("Original LC", "#16385a", "-"),
    "series_coil": ("+ 100 pH series coil", "#d37926", "--"),
    "cpw_fixed": ("CPW, original junctions", "#a64154", "-"),
    "cpw_peak_matched": ("CPW, matched peak", "#148074", "-."),
    "cpw_ej_minus_1pct": ("Matched CPW, −1% EJ", "#a36d15", "--"),
    "cpw_ej_plus_1pct": ("Matched CPW, +1% EJ", "#6554a2", ":"),
    "cpw_terminal_cap": ("Matched CPW + terminal C", "#535459", ":"),
}
MAIN = ("ideal", "series_coil", "cpw_fixed", "cpw_peak_matched")


def col(rows, key):
    return np.asarray([row[key] for row in rows])


def save(fig, path, title=None):
    # The LC plots use automatic legends. CPW panels set their own.
    if title:
        fig.suptitle(title)
    for ax in fig.axes:
        ax.grid(alpha=.22 if title else .2)
        if title and ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8)
    if title:
        fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(path, dpi=150 if title else 155)
    plt.close(fig)


def lc_figures(out, spec, summaries, curves, yan):
    f,axes=plt.subplots(2,3,figsize=(13,7))
    u=col(spec,'uq')
    for key in ('e0_over_h_hz','e1_over_h_hz','e2_over_h_hz'):
        axes[0,0].plot(u,col(spec,key)/1e9,label=key[:2].upper())
    axes[0,0].set(xlabel='Qubit flux / Φ₀',ylabel='Energy / h (GHz)')
    for key,label in [('f01_hz','Diagonalized'),('approx_hz','Quartic')]:
        axes[0,1].plot(u,col(spec,key)/1e9,label=label)
    axes[0,1].set(xlabel='Qubit flux / Φ₀',ylabel='Transition frequency (GHz)')
    for ax,key,scale,name in [(axes[1,0],'alpha_hz',1e6,'Anharmonicity (MHz)'),(axes[1,1],'ej_ec',1,'Josephson / charging energy')]:
        ax.plot(u,col(spec,key)/scale)
        ax.set(xlabel='Qubit flux / Φ₀',ylabel=name)
    for ax,subset,label in [(axes[0,2],[r for r in spec if r['in_candidate_branch']],'Candidate branch'),
                            (axes[1,2],spec,'Extended branch')]:
        ax.plot(col(subset,'f01_hz')/1e9,col(subset,'approx_minus_exact_hz')/1e6,label=label)
        ax.set(xlabel='Numerical qubit frequency (GHz)',ylabel='Quartic − numerical (MHz)')
    save(f,out/'transmon/spectrum.png','Symmetric transmon · EC/h = 250 MHz · numerical 5.5 GHz peak · ng = 0')
    groups={r['case']:[v for v in curves if v['case']==r['case']] for r in summaries}
    f,ax=plt.subplots(2,2,figsize=(12,8))
    selected=['A-original','B-equal','C-r1.02','C-local5','D-b0.004']
    subset=groups['B-equal']
    ax[0,0].plot(col(subset,'uq'),col(subset,'fq_hz')/1e9,color='black',lw=3,label='Qubit')
    for label in selected:
        r=groups[label]
        ax[0,0].plot(col(r,'uq'),col(r,'fn_hz')/1e9,ls='--',label=label)
        target=ax[1,0] if label=='A-original' else ax[0,1]
        target.plot(col(r,'fq_hz')/1e9,col(r,'delta_hz')/1e6,label=label)
        if label!='A-original':
            ax[1,1].plot(col(r,'fq_hz')/1e9,col(r,'abs_error_hz')/1e6,label=label)
    ax[1,1].axhline(10,color='black',ls=':',label='10 MHz budget')
    ax[0,0].set(xlabel='Normalized current Mq I / Φ₀ (zero qubit offset)',ylabel='Frequency (GHz)')
    for a in [ax[0,1],ax[1,0],ax[1,1]]:
        a.set(xlabel='Numerical qubit frequency (GHz)',ylabel='Notch − qubit (MHz)' if a!=ax[1,1] else 'Absolute error (MHz)')
    save(f,out/'tracking/tracking.png','Paired frequencies on one current sweep · case parameters in cases.csv')
    f,axes=plt.subplots(1,3,figsize=(14,4.8))
    for ax,labels in zip(axes,[[k for k in groups if k.startswith('C-r')]+['B-equal'],
                              [k for k in groups if k.startswith('D-')]+['B-equal'],
                              ['E-r1.02','E-qAsym','E-bothAsym']]):
        for label in labels:
            r=groups[label]
            ax.plot(col(r,'fq_hz')/1e9,col(r,'delta_hz')/1e6,label=label)
        ax.axhspan(-10,10,color='gray',alpha=.14)
        ax.set(xlabel='Qubit frequency (GHz)',ylabel='Notch − qubit (MHz)')
    save(f,out/'tracking/sensitivities.png','Controlled sweeps · mutual ratio, fixed offset and junction imbalance')
    f,axes=plt.subplots(1,3,figsize=(15,5))
    for label in ['A-original','B-equal','C-r1.02','E-equal','E-r1.02','E-local5','F-retuned']:
        r=groups[label]
        x=col(r,'fq_hz')/1e9
        if label!='F-retuned':
            axes[0].plot(x,np.minimum(attenuation(col(r,'actual_power')),90),label=label)
        axes[1].plot(x,col(r,'readout_min_power'),label=label)
        axes[2].plot(x,attenuation(col(r,'imposed_power')),label=label)
    for label in ['Yan modes','Yan lines']:
        r=[v for v in yan if v['model']==label]
        axes[0].plot(col(r,'fq_hz')/1e9,np.minimum(col(r,'actual_db'),90),ls='--',label=label)
    axes[1].axhline(.9,color='black',ls=':',label='Readout screen')
    for ax,y in zip(axes,['Actual rejection (dB, clipped at 90)','Minimum 6.9–7.1 GHz power','Worst imposed ±10 MHz rejection (dB)']):
        ax.set(xlabel='Qubit frequency (GHz)',ylabel=y)
    save(f,out/'performance/response.png','Ideal matched 50 Ω ports · A–D: 1 pF · E/F: 150 fF · F has an exact aligned null')
    f,ax=plt.subplots(figsize=(9,5.5))
    for row in summaries:
        color='tab:green' if row['tracking_pass'] else 'tab:orange'
        ax.scatter(row['readout_min'],row['additional_db'],color=color,marker='x' if row['case']=='F-retuned' else 'o')
    for label in ['A-original','B-equal','E-equal','E-r1.02','F-retuned']:
        r=next(v for v in summaries if v['case']==label)
        shift=6 if label=='B-equal' else -65
        ax.annotate(label,(r['readout_min'],r['additional_db']),xytext=(shift,4),textcoords='offset points',fontsize=8)
    ax.axvline(.9,ls='--',color='black',label='90% power')
    ax.set(xlabel='Worst readout-band power over current',ylabel='Worst rejection with additional ±10 MHz (dB)')
    save(f,out/'performance/tradeoff.png','All trials · green meets 10 MHz tracking · orange misses · × independent reference')


def curve(ax, rows, x, y, label, xscale=1, yscale=1):
    """Scale axes only for display."""
    name, color, style = STYLES[label]
    ax.plot(col(rows, x)/xscale, col(rows, y)/yscale, style, color=color, label=name, lw=2)


def cpw_figures(out, trajectories, spectra, lengths, regimes):
    grouped = {name: [row for row in trajectories if row["case"] == name] for name in STYLES}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), layout="constrained")
    fig.suptitle("One current sweep across the 4.5–5.5 GHz qubit band")
    for name in MAIN:
        rows = grouped[name]
        curve(axes[0, 0], rows, "uf", "notch_hz", name, yscale=1e9)
        curve(axes[0, 1], rows, "fq_hz", "notch_hz", name, 1e9, 1e9)
        curve(axes[1, 0], rows, "fq_hz", "delta_hz", name, 1e9, 1e6)
    axes[0, 1].plot([4.5, 5.5], [4.5, 5.5], color="0.3", lw=1, ls=":", label="Exact tracking")
    for name in ("ideal", "cpw_peak_matched", "cpw_ej_minus_1pct", "cpw_ej_plus_1pct"):
        curve(axes[1, 1], grouped[name], "fq_hz", "delta_hz", name, 1e9, 1e6)
    axes[1, 1].axhspan(-10, 10, color="#148074", alpha=0.08, label="Historical ±10 MHz screen")
    axes[0, 0].set(xlabel="Filter flux / Φ₀", ylabel="First transmission zero (GHz)")
    axes[0, 1].set(xlabel="Qubit frequency (GHz)", ylabel="First transmission zero (GHz)")
    for ax in axes[1]:
        ax.set(xlabel="Qubit frequency (GHz)", ylabel="Notch − qubit (MHz)")
        ax.axhline(0, color="0.4", lw=0.8)
    axes[0, 0].legend(fontsize=9)
    axes[0, 1].legend(handles=axes[0, 1].lines[-1:], fontsize=9)
    axes[1, 1].legend(fontsize=8)
    save(fig, out/"tracking.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained",
                             gridspec_kw={"height_ratios": [1.4, 1]})
    fig.suptitle("Bare 50 Ω through-line response at two fixed shared currents")
    for j, target in enumerate((4.5e9, 5.5e9)):
        for name in (*MAIN, "cpw_terminal_cap"):
            rows = [r for r in spectra if r["case"] == name and abs(r["fq_hz"]-target) < 1]
            freq, power = col(rows, "probe_hz")/1e9, col(rows, "power")
            label, color, style = STYLES[name]
            axes[0, j].plot(freq, 10*np.log10(np.maximum(power, 1e-7)), style, color=color, label=label)
            band = (freq >= 6.9) & (freq <= 7.1)
            axes[1, j].plot(freq[band], 100*power[band], style, color=color)
        axes[0, j].axvline(target/1e9, color="0.35", ls=":", lw=1, label="Qubit")
        axes[0, j].axvspan(6.9, 7.1, color="#148074", alpha=0.1)
        axes[0, j].set(title=f"Qubit at {target/1e9:.1f} GHz", xlabel="Probe frequency (GHz)",
                       ylabel="Transmission (dB, floor −70)")
        axes[1, j].axhline(90, color="0.35", ls=":", label="90% readout screen")
        axes[1, j].set(xlabel="Readout probe (GHz)", ylabel="Transmitted power (%)")
    axes[0, 0].legend(fontsize=8, ncol=2, loc="lower right")
    axes[1, 0].legend(fontsize=8)
    save(fig, out/"transmission.png")

    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    fig.suptitle("Ordinary series inductance and a line with the same total inductance")
    line_l = col(lengths, "line_l_h")*1e9
    for target, cut in [(ax, np.full(len(line_l), True)), (zoom, line_l <= .25)]:
        for kind, color in [("cpw", STYLES["cpw_fixed"][1]), ("coil", STYLES["series_coil"][1])]:
            for key, bias, style in [("peak_hz", "5.5 GHz qubit", "-"), ("at_low_qubit_hz", "4.5 GHz qubit", "--")]:
                target.plot(line_l[cut], col(lengths, kind+"_"+key)[cut]/1e9,
                            color=color, ls=style, label=f"{kind.upper()} · {bias}")
        target.axvline(.1, color="0.4", ls=":", lw=1, label="2 ps line / 100 pH coil")
        target.set(xlabel="Added coil L or CPW Zcτ (nH)", ylabel="First transmission zero (GHz)")
    ax.set_title("Up to a bare quarter wave at the original peak")
    zoom.set_title("Short-line region, Zc = 50 Ω")
    ax.legend(fontsize=8)
    save(fig, out/"linear_inductance.png")

    fig, (energy, caps) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    fig.suptitle("Filter SQUID energy and conditional capacitance requirements")
    for name in ("ideal", "cpw_peak_matched"):
        rows = [r for r in regimes if r["case"] == name]
        curve(energy, rows, "fq_hz", "ej_over_h_hz", name, 1e9, 1e9)
    rows = [r for r in regimes if r["case"] == "cpw_peak_matched"]
    for key, label, style in [
        ("min_charging_f_for_ratio_10", "Minimum effective C for EJ/EC = 10", "-"),
        ("min_charging_f_for_ratio_50", "Minimum effective C for EJ/EC = 50", "--"),
        ("max_parallel_f_for_10pct_admittance", "Maximum terminal C for |YC/YL| ≤ 0.1", ":"),
    ]:
        caps.plot(col(rows, "fq_hz")/1e9, col(rows, key)*1e15, style, label=label, lw=2)
    energy.set(xlabel="Qubit frequency (GHz)", ylabel="Effective filter EJ / h (GHz)")
    caps.set(title="Peak-matched CPW · plasma check at 7.1 GHz",
             xlabel="Qubit frequency (GHz)", ylabel="Capacitance (fF)", ylim=(0, None))
    energy.legend(fontsize=9)
    caps.legend(fontsize=8)
    save(fig, out/"junction_regime.png")
