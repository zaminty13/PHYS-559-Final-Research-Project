"""Compare architectures and control laws without equating linewidth with S21."""

from dataclasses import replace
import json
import numpy as np
from filters.reporting import RESULTS, write_csv
from filters.tunable_notch.squid import notch_frequency
from filters.xiao_tunable.parameters import ReadoutParameters, REPORTED_FILTER_RANGE_HZ, DISPERSIVE_SPLITTING_RAD_S
from filters.xiao_tunable.model import filter_frequency, flux_for_frequency, linewidth_target_frequencies
from filters.xiao_tunable.simulate import linewidth_rows
from filters.xiao_tunable.plotting import plt, save_figure
from comparisons.broadband_comparison import designs, evaluate_requirement

OUTPUT=RESULTS/"comparisons"/"xiao_vs_existing"


def control_comparison_rows(flux):
    """Compare independently normalized flux coordinates, not a common physical wire."""
    old=notch_frequency(flux)
    new=filter_frequency(flux)
    old_zero=float(notch_frequency(0))
    new_zero=float(filter_frequency(0))
    return [dict(independent_flux_phi0=u,squid_notch_hz=a,xiao_filter_hz=b,
                 squid_frequency_over_zero_flux=a/old_zero,xiao_frequency_over_zero_flux=b/new_zero,
                 common_control_line_demonstrated=False) for u,a,b in zip(flux,old,new)]


def adapted_case_rows():
    """Move the readout to 7 GHz while explicitly holding effective g and kappa fixed."""
    cases=[("A: paper-nominal Q6-like readout",ReadoutParameters()),
           ("B: exploratory 7 GHz readout",replace(ReadoutParameters(),readout_hz=7e9))]
    curves,points=[],[]
    for label,parameters in cases:
        rows=linewidth_rows(np.linspace(*REPORTED_FILTER_RANGE_HZ,1041),parameters)
        for row in rows:
            row.update(case=label,assumption="Single readout; constant g and kappa; zero intrinsic readout decay")
        curves.extend(rows)
        frequencies=linewidth_target_frequencies(DISPERSIVE_SPLITTING_RAD_S,parameters)
        for kind,frequency in [("S10 splitting target",float(f)) for f in frequencies]+[("Original 7 GHz idle frequency",7e9)]:
            row=linewidth_rows(np.array([frequency]),parameters)[0]
            row.update(case=label,setting=kind,
                       within_reported_filter_span=REPORTED_FILTER_RANGE_HZ[0]<=frequency<=REPORTED_FILTER_RANGE_HZ[1],
                       s6_flux_phi0=flux_for_frequency(frequency),
                       two_port_screen_applicable=False,two_port_transmitted_power=None)
            points.append(row)
    return curves,points


def architecture_rows():
    """State what each model measures and what hardware its tuning would require."""
    specifications=[
        ("Fixed shunt-LC notch","None","Fixed rejection zero","No flux actuator in model","Bare two-port S parameters","Connect a readout and specify its attachment"),
        ("Simple series-LC bandpass","None","Fixed transmission maximum","No flux actuator in model","Bare two-port S parameters","Connect a readout and calculate its loading"),
        ("SQUID shunt-LC notch","Independent SQUID loop flux","Rejection-zero frequency","One filter loop actuator; shared qubit line untested","Bare two-port S parameters","Supply qubit/filter flux maps and coupling-point environment"),
        ("Yan N4 broadband bandpass","None in implemented design","Fixed multistage passband","Four coupled modes; no tuning actuator in model","Bare two-port S and stage LDOS","Select and load a filter stage with an equivalent readout"),
        ("Xiao tunable resonator filter","Independent asymmetric-SQUID flux","Filter resonance and induced readout linewidth","Midpoint SQUID, dedicated Z control; coupler path for reset","Static tuning, linewidth and mode susceptibility","Calibrate mode/port couplings and add a common connected environment"),
    ]
    return [dict(architecture=name,control=control,controlled_quantity=quantity,hardware_context=hardware,
                 implemented_observables=observables,required_for_common_lifetime_comparison=missing,
                 demonstrated_shared_control_tracking=False)
            for name,control,quantity,hardware,observables,missing in specifications]


def existing_context_rows():
    """Retain the earlier two-port benchmark solely as separately labeled context."""
    selected={"Broadband N4 symmetric","Simple series-LC bandpass","Fixed 5 GHz notch","SQUID held at 4.75 GHz"}
    rows=[]
    for name,evaluate,_ in designs():
        if name in selected:
            metric=evaluate_requirement(evaluate)
            rows.append(dict(architecture=name,observable="Bare two-port power",screen_applicable=True,
                             min_readout_band_power=metric["min_readout_band_power"],
                             worst_candidate_attenuation_db=metric["worst_candidate_attenuation_db"],
                             passes_90_percent=metric["meets_readout_requirement"]))
    rows.append(dict(architecture="Xiao static linewidth model",observable="Induced linewidth and susceptibility",
                     screen_applicable=False,min_readout_band_power=None,
                     worst_candidate_attenuation_db=None,passes_90_percent=None))
    return rows


def main():
    """Save separate control-law, frequency-placement, and architecture comparisons."""
    flux=np.linspace(0,.45,451)
    controls=control_comparison_rows(flux)
    write_csv(OUTPUT/"control_comparison.csv",controls)
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    for name,key,ratio in [("Existing SQUID notch","squid_notch_hz","squid_frequency_over_zero_flux"),
                            ("Xiao midpoint-SQUID resonator","xiao_filter_hz","xiao_frequency_over_zero_flux")]:
        axes[0].plot(flux,[r[key]/1e9 for r in controls],label=name)
        axes[1].plot(flux,[r[ratio] for r in controls],label=name)
    axes[0].set(ylabel="Notch / filter frequency (GHz)")
    axes[1].set(ylabel="Frequency divided by its own zero-flux value")
    for ax in axes:
        ax.set(xlabel="Independent normalized loop flux u");ax.legend(fontsize=8)
    save_figure(fig,OUTPUT/"control_comparison.png",
                "Architecture comparison: independent flux coordinates\n"
                "Existing symmetric SQUID shunt notch vs Xiao asymmetric midpoint SQUID; no shared-line mapping")
    curves,points=adapted_case_rows()
    write_csv(OUTPUT/"adapted_linewidth.csv",curves)
    write_csv(OUTPUT/"case_operating_points.csv",points)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,label in zip(axes,dict.fromkeys(r["case"] for r in curves)):
        selected=[r for r in curves if r["case"]==label]
        f=np.array([r["filter_hz"] for r in selected])/1e9
        ax.plot(f,[r["s10_induced_linewidth_hz"]/1e6 for r in selected],label="S10 induced linewidth")
        ax.plot(f,[r["readout_like_pole_linewidth_hz"]/1e6 for r in selected],ls="--",label="Two-mode pole diagnostic")
        ax.axhline(1.4,color="gray",ls=":",label="Selected 1.4 MHz target")
        ax.axvspan(7.06,7.22,color="gray",alpha=.12,label="Outside reported tuning span")
        ax.axvline(7,color="tab:red",ls=":",label="Original 7 GHz idle setting")
        ax.set(title=label,xlabel="Filter frequency (GHz)",ylabel="Linewidth / 2π (MHz)",xlim=(6.02,7.22))
        ax.legend(fontsize=7,loc="upper right" if label.startswith("A:") else "upper left")
    save_figure(fig,OUTPUT/"adapted_linewidth.png",
                "Case A versus Case B: static readout-frequency placement\n"
                "Same filter hardware; g / 2π = 20 MHz and κ_filter / 2π = 150 MHz assumed fixed; no S21 screen")
    write_csv(OUTPUT/"architecture_comparison.csv",architecture_rows())
    write_csv(OUTPUT/"existing_two_port_context.csv",existing_context_rows())
    print(json.dumps(points,indent=2))
    print(f"Wrote two figures and five CSVs to {OUTPUT}")


if __name__ == "__main__":
    main()
