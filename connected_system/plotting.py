"""Comparison plots with the qubit-frequency axis kept in the original bias convention."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

from filters.reporting import broadcast_rows, write_csv
from models.transmon import calibrate, state
from .study import TARGETS_S, evaluate

STYLES = {
    "none": ("No filter", "#35383a", "-"),
    "lc_shared": ("LC shared", "#ad5313", "-"),
    "lc_independent": ("LC independent · bare", "#ad5313", "--"),
    "cpw_shared": ("CPW shared", "#087e83", "-"),
    "cpw_independent": ("CPW independent · bare", "#087e83", "--"),
    "yan": ("Yan N4", "#764993", "-"),
    "lc_dressed": ("LC independent · dressed", "#ad5313", ":"),
    "cpw_dressed": ("CPW independent · dressed", "#087e83", ":"),
}


def figures(out, comparison, curves):
    sets = [
        ("radiation", [("t1_s","Radiative lifetime (ms)",1e3,True),
                       ("gamma_ext_s","External energy-decay rate (1/s)",1.,True),
                       ("improvement","Lifetime / no-filter lifetime",1.,True),
                       ("loaded_delta_hz","Notch − loaded qubit (MHz)",1e-6,False)]),
        ("readout", [("chi_hz","Dispersive half-splitting χ / 2π (MHz)",1e-6,False),
                     ("kappa_hz","Total linewidth κ / 2π (MHz)",1e-6,False),
                     ("fr_hz","Loaded readout frequency (GHz)",1e-9,False),
                     ("ratio","Readout separation 2|χ| / κ",1.,False)]),
    ]
    for name, specs in sets:
        fig, axes = plt.subplots(2,2,figsize=(11.7,7.8))
        fig.suptitle(("Fixed physical capacitors" if comparison=="A" else
                      "External linewidth matched at 5 GHz") + "  |  " +
                     ("Qubit radiation" if name=="radiation" else "Readout response"))
        for ax,(key,label,scale,log) in zip(axes.flat,specs,strict=True):
            for case,y in curves.items():
                title,color,style = STYLES[case]
                data = np.asarray(y[key])*scale
                mask = np.isfinite(data) & ((data>0) if log else True)
                ax.plot(y["fq_hz"]*1e-9,np.where(mask,data,np.nan),
                        label=title,color=color,linestyle=style,linewidth=1.7)
            if log:
                ax.set_yscale("log")
            ax.set(xlabel="Isolated transmon transition (GHz)",ylabel=label)
            ax.grid(alpha=.22,which="major")
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,fontsize=9,
                   bbox_to_anchor=(.5,.042))
        note = ("Dressed-aligned settings short the radiative port throughout the sampled band. "
                "Their zero rate and infinite radiative lifetime lie off the log axes."
                if name=="radiation" else "χ uses the multilevel charge matrix. "
                "Coincident curves overlap. The diagonalization comparison is in pole_and_chi_checks.csv.")
        fig.text(.5,.025,note,ha="center",fontsize=8)
        fig.tight_layout(rect=(0,.13,1,.96))
        fig.savefig(out/(name+"_"+comparison+".png"),dpi=155)
        plt.close(fig)


def redesign_figures(out, scan, selected, arrays, tracking):
    """Show projected branch quantities separately from driven connected results."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
    specs = [("linear_h",1e9,"Low-frequency linear inductance (nH)"),
             ("min_p",100,"Minimum junction participation (%)"),
             ("available_span_hz",1e-9,"Independent tuning span to 0.45 Φ₀ (GHz)"),
             ("min_t1_s",1e3,"Minimum radiative lifetime (ms)")]
    groups = [([r for r in scan if not r["feasible"]],"Excluded after matching","#c7c9ce","o",10),
              ([r for r in scan if r["feasible"]],"Feasible","#7196b1","o",14),
              ([r for r in scan if r["pareto"]],"Three-objective front","#183858","D",20),
              ([selected[0]],"Original · 40 fF","#ad5313","*",145),
              ([selected[1]],"600 fF","#087e83","*",155),
              ([selected[3]],"800 fF","#3961a0","*",155)]
    for ax, (key, scale, label) in zip(axes.flat,specs,strict=True):
        for data, name, color, marker, size in groups:
            ax.scatter([r[key]*scale for r in data], [r["max_abs_kerr_hz"]*1e-6 for r in data],
                       s=size,color=color,marker=marker,edgecolor="white",linewidth=.32,label=name)
        ax.set(xlabel=label, yscale="log", ylabel="Peak clamped |K| / 2π (MHz)")
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    axes[1,1].set_xscale("log")
    axes[1,1].axvline(10,ls=":",color=".3")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=6,
               frameon=False,fontsize=9)
    fig.suptitle("Single SQUIDs   /   Trade-offs after readout matching")
    fig.savefig(out/"design_tradeoffs.png",dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(13.6,4.2),layout="constrained")
    for ax,(key,(arc,bands,loaded)),color,title in zip(
            axes,tracking.items(),["#ad5313","#087e83","#3961a0"],
            ["Original · 150 / 40 fF","600 / 100 fF · single or array","800 / 200 fF · single"],
            strict=True):
        x = arc["fq_hz"]/1e9
        central = [next((a,b) for a,b in row if a<=0<=b) for row in bands]
        a,b = np.asarray(central).T/1e6
        ax.fill_between(x,a,b,color=color,alpha=.14,label="10 ms + readout · bare reference")
        ax.plot(x,arc["nominal_delta_hz"]/1e6,color=color,lw=2,label="Notch − bare qubit")
        ax.plot(x,loaded/1e6,color=".18",ls="--",lw=1.3,label="Notch − loaded qubit")
        high = arc["physical_high_hz"]/1e6
        ax.plot(x,np.where(high<=b,high,np.nan),ls=":",color=".3",label="Positive-flux upper edge")
        ax.axhline(0,lw=.6,color=".35")
        ax.set(xlabel="Bare qubit frequency (GHz)",ylabel="Signed mismatch (MHz)",title=title)
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=4,
               fontsize=8.5,frameon=False)
    fig.savefig(out/"tracking_windows.png",dpi=175)
    plt.close(fig)

    fig, (left,right) = plt.subplots(1,2,figsize=(10.4,4.3),layout="constrained")
    ideal = [r for r in arrays if r["ground_per_island_ff"]==0]
    counts = [r["count"] for r in ideal]
    left.semilogy(range(len(counts)),[r["ideal_kerr_hz"]*1e-6 for r in ideal],"o-",color="#684298")
    left.set(xticks=range(len(counts)),xticklabels=counts,xlabel="Series SQUIDs",
             ylabel="Peak clamped |K| / 2π (MHz)",title="Identical cells at fixed total inductance")
    for n, color in zip(counts[1:],["#a07353","#684298","#3c688b","#008074"],strict=True):
        rows = [r for r in arrays if r["count"]==n and not r["flux_half_spread"]]
        right.plot([r["ground_per_island_ff"] for r in rows],
                   [r["min_radiative_s"]*1e3 for r in rows],"o-",color=color,label=f"N = {n}")
    right.set(xlabel="Ground capacitance per island (fF)",ylabel="Minimum radiative lifetime (ms)",
              title="Parasitic loading without retrimming")
    right.axhline(10,ls=":",lw=1,color=".2")
    right.legend(frameon=False,ncol=2,fontsize=8)
    for ax in (left,right):
        ax.grid(alpha=.2)
    fig.savefig(out/"array_loading.png",dpi=165)
    plt.close(fig)


# Colors are shared by the final comparisons and the redesign studies.
DESIGNS = {
    "none": ("No filter","#35383a"),
    "lc_shared": ("Shared LC","#80623d"),
    "cpw_shared": ("Shared CPW","#37618c"),
    "cpw_independent": ("Independent CPW","#617f9b"),
    "original_40fF": ("Original · 40 fF","#ad5313"),
    "single": ("600 fF","#087e83"),
    "single_800": ("800 fF","#3961a0"),
    "array": ("4 SQUIDs","#684298"),
    "yan": ("Yan N4","#b04470"),
}


def _finish(fig, out, stem):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(alpha=.19)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/(stem+".png"),dpi=240)
    plt.close(fig)


def final_figures(out,cases,rows,pulses,rates):
    """Compare the same harmonic encounter under three different drive conditions."""

    centers = {(r["case"],r["match"]):r for r in rows if not r["ng"] and r["reference_n"]==10}
    end = {(r["case"],r["match"]):r["p_after"] for r in pulses if r["envelope"]=="sin2"
           and not r["ng"] and r["reference_n"]==10 and not r["offset_hz"] and r["plateau_cycles"]==2800}
    bath = {r["case"]:r for r in rates if r["match"]=="local" and r["probe"]=="center_plus_10MHz"}
    fig,axes = plt.subplots(1,3,figsize=(13.4,5),sharey=True,layout="constrained")
    for i,(key,(label,color)) in enumerate(DESIGNS.items()):
        for condition,marker in (("occupation","o"),("local","|"),("power","^")):
            args = dict(color=color,marker=marker,s=42 if marker!="|" else 140,zorder=3)
            axes[0].scatter(centers[key,condition]["fq_hz"]/1e9,i,**args)
            axes[1].scatter(100*end[key,condition],i,**args)
        axes[2].scatter(bath[key]["down_s"],i,edgecolors=color,facecolors="white",s=42)
        axes[2].scatter(bath[key]["leakage_s"],i,color=color,marker="x",s=36)
    axes[0].set(yticks=range(len(DESIGNS)),yticklabels=[x[0] for x in DESIGNS.values()],
                xlabel="Bare transition at center (GHz)",title="Three-photon resonance")
    axes[0].invert_yaxis()
    axes[0].ticklabel_format(useOffset=False,axis="x")
    axes[1].set(xlabel="Residual leakage (%)",xlim=(0,102),title="At each center · 2,800-cycle plateau")
    axes[2].set(xscale="log",xlabel="Line emission rate (1/s)",title="Common local drive · center +10 MHz")
    handles = [plt.Line2D([],[],ls="",color=".25",marker=m,ms=10 if m=="|" else 6,
                          mfc="white" if i==3 else ".25",label=label)
               for i,(m,label) in enumerate([("o","10 photons"),("|","Fixed voltage at 7 GHz"),
                   ("^","Fixed input power"),("o","Decay to g"),("x","Escape to higher states")])]
    fig.legend(handles=handles,loc="outside lower center",ncol=5,frameon=False,fontsize=9)
    _finish(fig,out,"architecture_leakage")

    fig,axes = plt.subplots(1,3,figsize=(12.4,4.1),layout="constrained")
    for key,marker in zip(("none","yan","single","single_800"),("o","x","s","^"),strict=True):
        name,color = DESIGNS[key]
        vals = [r for r in rows if r["case"]==key and r["match"]=="occupation" and r["reference_n"]==10]
        for ax,field,scale in [(axes[0],"fq_hz",1e-9),(axes[1],"gap_hz",1e-6)]:
            ax.plot([r["ng"] for r in vals],[r[field]*scale for r in vals],
                    color=color,marker=marker,label=name,lw=1.,ms=6,mfc="none")
        vals = [r for r in pulses if r["case"]==key and r["match"]=="occupation" and
                r["reference_n"]==10 and r["plateau_cycles"]==2800 and r["envelope"]=="sin2"
                and r["offset_hz"]==0]
        axes[2].plot([r["ng"] for r in vals],[100*r["p_after"] for r in vals],
                     marker=marker,color=color,lw=1.,ms=6,mfc="none")
    for ax,label in zip(axes,("Resonance center (GHz)","Local gap (MHz)","Residual leakage (%)"),strict=True):
        ax.set(xlabel="Offset charge (Cooper pairs)",xticks=[0,.125,.25,.375,.5],ylabel=label)
    fig.suptitle("Ten photons at each loaded readout · markers trace selected crossings, including mixed partners")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    _finish(fig,out,"offset_charge")

    q = calibrate()
    u = np.linspace(0,q.inverse(4.5e9),257)
    s = state(q,u,9)
    traces = []
    fig,axes = plt.subplots(2,2,figsize=(10.7,7.2),sharex=True,layout="constrained")
    for k in ("original_40fF","single","single_800","yan"):
        dev = cases[k]
        _,kind,lj,geo = dev.operating_point(u,s)
        y = evaluate(dev.circuit,kind,s,lj,geometry=geo)
        name,color = DESIGNS[k]
        if k=="single":
            name = "600 fF / ideal array"
        data = dict(fq_hz=s.fq_hz)
        for ax,field,scale,label in zip(axes.flat,("fr_hz","kappa_ext_hz","chi_hz","ratio"),
                 (1e-9,1e-6,1e-6,1.),("Loaded readout (GHz)","κext / 2π (MHz)",
                 "χ / 2π (MHz)","Separation 2|χ| / κ"),strict=True):
            data[field] = y[field]
            ax.plot(s.fq_hz/1e9,y[field]*scale,color=color,label=name,lw=1.7,ls="--" if k=="yan" else "-")
            ax.set_ylabel(label)
        traces.extend(broadcast_rows(data,case=k))
    for ax in axes[1]:
        ax.set_xlabel("Bare qubit frequency (GHz)")
    fig.suptitle("Readout at 5 kHz internal linewidth · external coupling matched at 5 GHz")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    write_csv(out/"readout.csv",traces)
    _finish(fig,out,"readout")


def mismatch_figures(out, data):
    fig, line = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True, layout="constrained")
    heat, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), sharey=True, layout="constrained")
    regions, boxes = plt.subplots(2, 4, figsize=(15.2, 7.1), sharex=True, layout="constrained")
    for k, (kind, (values, bounds)) in enumerate(data.items()):
        f = values["fq_hz"] / 1e9
        d = values["delta_hz"] / 1e6
        nominal = values["nominal_delta_hz"] / 1e6
        life = values["t1_s"] * 1e3
        for f0 in (4.5, 5., 5.5):
            i = np.argmin(abs(f-f0))
            line[k].semilogy(d, life[i], label=f"{f[i]:.2f} GHz")
        for target in TARGETS_S:
            line[k].axhline(target*1e3, lw=.65, ls=":", color="0.55")
        line[k].set(title=kind.upper(), xlabel="Signed mismatch (MHz)")
        line[k].legend()
        image = axes[k].pcolormesh(f, d, np.log10(np.maximum(life.T, 1e-15)),
                                    vmin=-2, vmax=3, shading="auto", cmap="viridis")
        axes[k].plot(f, nominal, 'w--', lw=1.5, label="Shared-current trajectory")
        physical_high = values['physical_high_hz']/1e6
        axes[k].plot(f, np.where(physical_high <= d[-1], physical_high, np.nan), ':',
                     lw=1.3, color='white', label="Maximum reachable mismatch")
        axes[k].set(title=kind.upper(), xlabel="Bare qubit frequency (GHz)")
        axes[k].legend(loc='lower left', fontsize=8)
        for t, target in enumerate(TARGETS_S):
            ax = boxes[k, t]
            # Assign every interval to its bias cell. This preserves disconnected islands.
            sides = np.r_[f[0], (f[:-1] + f[1:])/2, f[-1]]
            for joint, color, label in ((False, '#aebfcc', 'Lifetime'),
                                        (True, '#4c9a91', 'Lifetime and readout')):
                polygons = [[(sides[i], a/1e6), (sides[i+1], a/1e6),
                             (sides[i+1], b/1e6), (sides[i], b/1e6)]
                            for i, family in enumerate(bounds[target, joint]) for a, b in family]
                ax.add_collection(PolyCollection(polygons, facecolors=color, edgecolors='none',
                                                 antialiased=False, label=label))
            ax.plot(f, nominal, color='#882255', lw=1.7, label='Shared current')
            ylim = ax.get_ylim()
            ax.plot(f, values["physical_high_hz"]/1e6, color='0.25', ls=':', lw=1.3,
                    label="Maximum reachable")
            ax.set_ylim(*ylim)
            if not k:
                ax.set_title(f"{1e3*target:g} ms target")
            else:
                ax.set_xlabel("Bare qubit frequency (GHz)")
            if not t:
                ax.set_ylabel(f"{kind.upper()} mismatch (MHz)")
    line[0].set(ylabel="Radiative lifetime (ms)", ylim=(1e-2, 1e3))
    fig.suptitle("Radiative lifetime diverges at dressed-frequency alignment (shown to 1 s)")
    axes[0].set_ylabel("Signed mismatch (MHz)")
    heat.colorbar(image, ax=axes, extend="max", label="log₁₀ [radiative lifetime / ms]")
    handles, labels = boxes[0, 0].get_legend_handles_labels()
    regions.legend(handles, labels, loc="outside lower center", ncol=4)
    for canvas, name in ((fig, 'lifetime_slices'), (heat, 'lifetime_maps'),
                         (regions, 'qualified_mismatch')):
        canvas.savefig(out / (name+'.png'), dpi=155)
        plt.close(canvas)


def junction_figures(out, curves):
    fig, axes = plt.subplots(1, 3, figsize=(12.4,4.2), layout="constrained")
    for i, (label, cases) in enumerate(curves.items()):
        color = DESIGNS[label][1]
        for policy,style in [("fixed","-"), ("offset","--")]:
            data = cases[policy]
            for ax,k,scale in zip(axes[:2],["max_mismatch_hz","min_radiative_s"],[1e-6,1e3],strict=True):
                vals = np.sort(data[k]*scale)
                ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),ls=style,color=color)
        width = .8/len(curves)
        axes[2].bar(np.arange(3)+(i-(len(curves)-1)/2)*width,
                    [np.mean(x["full_pass"]) for x in cases.values()],
                    .92*width,color=color,label=label.replace("_"," "))
    for ax in axes:
        ax.set_ylim(0,1.02)
        ax.grid(alpha=.25)
    axes[0].set(xlabel="Max |notch − bare qubit| (MHz)", ylabel="Cumulative fraction")
    axes[1].set(xscale="log",xlabel="Min radiative lifetime (ms)")
    axes[1].axvline(10,ls=":",lw=1.3,color="0.15")
    axes[2].set_xticks([0,1,2],["Fixed","Offset","Ratio + offset"])
    axes[2].set_ylabel("Full band and ≥10 ms fraction")
    axes[2].legend(fontsize=8,loc="upper left")
    fig.suptitle("Independent uniform ±1% junction errors  |  Accessible band CDFs, fixed (solid) and offset (dashed)")
    fig.savefig(out/"fabrication.png",dpi=165)
    plt.close(fig)


def combined_figure(out, curves):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    for name, data in curves.items():
        label, color = DESIGNS[name]
        if name == "original_40fF":
            label = "Original"
        for ax, key in zip(axes, ("min_rad_s", "min_modeled_s"), strict=True):
            values = np.sort(1e3*data[key])
            ax.step(values, np.arange(1, len(values)+1)/len(values), where="post",
                    color=color, label=label, lw=1.6)
    for ax, title in zip(axes, ("Measurement line", "Line + contact + internal readout"), strict=True):
        ax.axvline(10, color=".3", ls=":", lw=1)
        ax.set(xscale="log", xlabel="Minimum idle lifetime over accessible band (ms)",
               ylabel="Cumulative fraction", title=title, ylim=(0, 1.01))
        ax.grid(alpha=.2)
    fig.suptitle("Combined variation with EJ headroom · 1 mΩ return · 5 kHz internal linewidth")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=4, frameon=False)
    fig.savefig(out/"combined_variation.png", dpi=200)
    plt.close(fig)
