"""Generate the paper-nominal static study without touching earlier results."""

from dataclasses import replace
import json
import numpy as np
from filters.reporting import RESULTS, write_csv
from .parameters import FilterParameters, ReadoutParameters, REPORTED_FILTER_RANGE_HZ, DISPERSIVE_SPLITTING_RAD_S
from .model import (
    filter_frequency, tuning_curve,
    flux_for_frequency, effective_linewidth, linewidth_target_frequencies,
    closed_matrix, normal_modes, linewidth_from_poles, susceptibility,
)
from .plotting import plt, save_figure

PAPER = RESULTS / "xiao_tunable" / "paper_reproduction"
SWEEPS = RESULTS / "xiao_tunable" / "parameter_sweeps"


def tuning_rows(flux):
    """Keep exact-boundary and approximate frequencies separate in the exported sweep."""
    curve = tuning_curve(flux)
    exact = curve["exact_s6_frequency_hz"]
    curve["induced_linewidth_s10_hz"] = effective_linewidth(exact) / (2 * np.pi)
    columns = dict(flux_phi0=flux, **curve)
    return [dict(zip(columns, values)) for values in zip(*columns.values(), strict=True)]


def linewidth_rows(frequencies, parameters=ReadoutParameters()):
    """Export S10 and both damped poles without conflating their linewidth definitions."""
    poles,weights=normal_modes(frequencies,parameters)
    closed=np.linalg.eigvalsh(closed_matrix(frequencies,parameters))/(2*np.pi)+parameters.readout_hz
    approximate=effective_linewidth(frequencies,parameters)/(2*np.pi)
    exact = linewidth_from_poles(frequencies, parameters, poles, weights) / (2 * np.pi)
    rows=[]
    for index,f in enumerate(frequencies):
        linewidth = exact[index]
        # S10 is induced loss. Comparing with a total pole linewidth requires zero intrinsic loss.
        comparable = np.isfinite(linewidth) and linewidth > 0 and parameters.readout_decay_rad_s == 0
        row=dict(filter_hz=f,readout_hz=parameters.readout_hz,
                 detuning_hz=f-parameters.readout_hz,coupling_rad_s=parameters.coupling_rad_s,
                 filter_decay_rad_s=parameters.filter_decay_rad_s,
                 intrinsic_readout_decay_rad_s=parameters.readout_decay_rad_s,
                 s10_induced_linewidth_hz=approximate[index],
                 readout_like_pole_linewidth_hz=linewidth if np.isfinite(linewidth) else None,
                 relative_s10_minus_pole=(approximate[index]-linewidth)/linewidth if comparable else None)
        for mode in range(2):
            row.update({f"mode_{mode}_frequency_hz":poles[index,mode].real/(2*np.pi)+parameters.readout_hz,
                        f"mode_{mode}_linewidth_hz":-2*poles[index,mode].imag/(2*np.pi),
                        f"mode_{mode}_readout_participation":weights[index,mode],
                        f"closed_mode_{mode}_frequency_hz":closed[index,mode]})
        rows.append(row)
    return rows


def make_tuning_figures():
    """Show what the printed parameters predict, including their endpoint discrepancy."""
    rows=tuning_rows(np.linspace(0,1,1001))
    write_csv(PAPER/"flux_tuning.csv",rows)
    u=np.array([r["flux_phi0"] for r in rows])
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    axes[0].plot(u,[r["exact_s6_frequency_hz"]/1e9 for r in rows],label="Exact isolated boundary S6")
    axes[0].plot(u,[r["approximate_s8_frequency_hz"]/1e9 for r in rows],ls="--",label="Published approximation S8")
    for index,endpoint in enumerate(REPORTED_FILTER_RANGE_HZ):
        axes[0].axhline(endpoint/1e9,color="gray",ls=":",
                       label="Reported 6.02–7.06 GHz endpoints" if index == 0 else None)
    axes[0].set(xlabel="Normalized filter flux Φ/Φ0",ylabel="Filter frequency (GHz)")
    axes[0].legend(fontsize=8,loc="upper center")
    axes[1].plot(u,[r["squid_inductance_h"]*1e9 for r in rows])
    axes[1].set(xlabel="Normalized filter flux Φ/Φ0",ylabel="Midpoint SQUID inductance (nH)")
    save_figure(fig,PAPER/"flux_tuning.png",
                "Paper-nominal static calculation: Table S2, S6/S8/S9\n"
                "Asymmetric junctions 0.085 / 0.315 µA; bare line 9.3 GHz; no fit to measured curve")
    fig,ax=plt.subplots(figsize=(8,4.7))
    ax.plot(u,[r["frequency_sensitivity_hz_per_phi0"]/1e9 for r in rows])
    ax.set(xlabel="Normalized filter flux Φ/Φ0",ylabel="df_filter / du (GHz per Φ0)")
    save_figure(fig,SWEEPS/"flux_sensitivity.png",
                "Static control sensitivity: implicit derivative of S6/S9\n"
                "Table S2 parameters; independent normalized flux; zero-drive approximation")
    return rows


def make_linewidth_figures():
    """Reconstruct the supported linewidth trend and show the two-mode diagnostic."""
    frequencies=np.linspace(*REPORTED_FILTER_RANGE_HZ,1041)
    rows=linewidth_rows(frequencies)
    write_csv(PAPER/"linewidth_frequency.csv",rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    for key,label in [("s10_induced_linewidth_hz","S10 eliminated-environment rate"),
                      ("readout_like_pole_linewidth_hz","Derived two-mode pole linewidth")]:
        axes[0].plot((frequencies-6.45e9)/1e6,[r[key]/1e6 for r in rows],label=label)
    axes[0].axhline(1.4,color="gray",ls="--",label="Q6 splitting = 1.4 MHz")
    axes[0].set(xlabel="Filter − readout detuning (MHz)",ylabel="Energy linewidth / 2π (MHz)")
    axes[0].legend(fontsize=8)
    axes[1].plot((frequencies-6.45e9)/1e6,[100*r["relative_s10_minus_pole"] for r in rows])
    axes[1].set(xlabel="Filter − readout detuning (MHz)",ylabel="(S10 − pole) / pole (%)")
    save_figure(fig,PAPER/"linewidth_frequency.png",
                "Paper-nominal static response: Q6-like readout 6.45 GHz\n"
                "g / 2π = 20 MHz; κ_filter / 2π = 150 MHz; intrinsic readout loss assumed zero")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    # Follow participation in this nominal weak-coupling regime. Sorting by real
    # frequency would exchange labels at resonance and draw an artificial jump.
    readout_indices = np.argmax([[row["mode_0_readout_participation"], row["mode_1_readout_participation"]]
                                 for row in rows], axis=1)
    for indices, label in [(readout_indices, "Readout-like pole"), (1-readout_indices, "Filter-like pole")]:
        axes[0].plot(frequencies/1e9,[r[f"mode_{m}_frequency_hz"]/1e9 for r,m in zip(rows,indices)],label=label)
        axes[1].plot(frequencies/1e9,[r[f"mode_{m}_readout_participation"] for r,m in zip(rows,indices)],label=label)
    axes[0].set(xlabel="Filter frequency (GHz)",ylabel="Real pole frequency (GHz)")
    axes[1].set(xlabel="Filter frequency (GHz)",ylabel="Readout participation",ylim=(-.02,1.02))
    for ax in axes: ax.legend(fontsize=8)
    save_figure(fig,PAPER/"mode_spectrum.png",
                "Derived linear two-mode diagnostic at paper-nominal parameters\n"
                "Readout 6.45 GHz; g / 2π = 20 MHz; κ_filter / 2π = 150 MHz; no qubit")
    return rows


def operating_points():
    """Record reference settings without calling them simulated readout or reset operations."""
    targets=linewidth_target_frequencies(DISPERSIVE_SPLITTING_RAD_S)
    names=["Reported lower frequency bound","Lower S10 readout target","On resonance",
           "Upper S10 readout target","Nominal idle/reset filter frequency (static only)","Reported upper frequency bound"]
    frequencies=np.array([6.02e9,targets[0],6.45e9,targets[1],7e9,7.06e9])
    rows=linewidth_rows(frequencies)
    for name,row in zip(names,rows):
        row["setting"]=name
        row["s6_flux_phi0_on_positive_branch"]=flux_for_frequency(row["filter_hz"])
        row["s6_frequency_reachable"]=row["s6_flux_phi0_on_positive_branch"] is not None
        row["measured_flux_calibration"]=False
    write_csv(PAPER/"operating_points.csv",rows)
    return rows


def make_frequency_response():
    """Plot SI-unit susceptibilities and separately normalized line shapes."""
    parameters=ReadoutParameters()
    frequency=parameters.readout_hz+np.linspace(-40e6,40e6,8001)
    settings=[("Idle-frequency example",7e9),("Lower S10 target",linewidth_target_frequencies(DISPERSIVE_SPLITTING_RAD_S)[0]),
              ("Filter on resonance",parameters.readout_hz)]
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    rows=[]
    for label,ff in settings:
        chi=susceptibility(frequency,ff)
        power=abs(chi[:,0,0])**2
        normalized=power/np.max(power)
        axes[0].plot((frequency-parameters.readout_hz)/1e6,abs(chi[:,0,0])*1e9,label=f"{label}: {ff/1e9:.4f} GHz")
        axes[1].plot((frequency-parameters.readout_hz)/1e6,normalized,label=label)
        for index,f in enumerate(frequency):
            row=dict(setting=label,filter_hz=ff,probe_hz=f,readout_hz=parameters.readout_hz,
                     abs_chi_rr_squared_s2=power[index],normalized_abs_chi_rr_squared=normalized[index])
            for a in range(2):
                for b in range(2):
                    row[f"chi_{a}{b}_real_s"]=chi[index,a,b].real
                    row[f"chi_{a}{b}_imag_s"]=chi[index,a,b].imag
            rows.append(row)
    axes[0].set(xlabel="Probe − bare readout frequency (MHz)",ylabel="|χ_rr| (ns)")
    axes[1].set(xlabel="Probe − bare readout frequency (MHz)",ylabel="Normalized |χ_rr|² (each peak = 1)",xlim=(-15,15))
    axes[0].legend(fontsize=7,loc="upper right")
    axes[1].legend(fontsize=8,loc="upper right")
    save_figure(fig,PAPER/"frequency_response.png",
                "Static mode susceptibility at paper-nominal settings\n"
                "Response units are seconds; normalized curves are not transmitted-power fractions")
    write_csv(PAPER/"frequency_response.csv",rows)


def coupling_sweep():
    """Explore nearby couplings while leaving the published nominal value visible."""
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    rows=[]
    for offset in (0,200e6,550e6):
        subset=[]
        for coupling in np.linspace(5e6,30e6,101):
            parameters=replace(ReadoutParameters(),coupling_rad_s=2*np.pi*coupling)
            row=linewidth_rows(np.array([parameters.readout_hz+offset]),parameters)[0]
            row["scope"]="Exploratory g sweep; 20 MHz is the paper nominal value"
            rows.append(row);subset.append(row)
        g=np.array([r["coupling_rad_s"]/(2*np.pi*1e6) for r in subset])
        axes[0].plot(g,[r["s10_induced_linewidth_hz"]/1e6 for r in subset],label=f"Δ / 2π = {offset/1e6:g} MHz")
        axes[1].plot(g,[100*r["relative_s10_minus_pole"] for r in subset],label=f"Δ / 2π = {offset/1e6:g} MHz")
    axes[0].set(xlabel="Coupling g / 2π (MHz)",ylabel="S10 induced linewidth / 2π (MHz)")
    axes[1].set(xlabel="Coupling g / 2π (MHz)",ylabel="(S10 − pole) / pole (%)")
    for ax in axes:
        ax.axvline(20,color="gray",ls="--");ax.legend(fontsize=8)
    save_figure(fig,SWEEPS/"coupling_sensitivity.png",
                "Exploratory static coupling sensitivity; paper nominal g / 2π = 20 MHz\n"
                "fr = 6.45 GHz; κ_filter / 2π = 150 MHz; other parameters held fixed")
    write_csv(SWEEPS/"coupling_sensitivity.csv",rows)


def main():
    """Generate the bounded Milestone 3B study using the existing environment."""
    make_tuning_figures()
    make_linewidth_figures()
    points=operating_points()
    make_frequency_response()
    coupling_sweep()
    p=FilterParameters()
    print(json.dumps(dict(line_impedance_ohm=p.line_impedance_ohm,length_m=p.length_m,
                         exact_range_hz=filter_frequency([.5,0]).tolist(),
                         approximate_range_hz=filter_frequency([.5,0],approximation=True).tolist(),
                         operating_points=points),indent=2))
    print(f"Wrote static results under {PAPER.parent}")


if __name__ == "__main__":
    main()
