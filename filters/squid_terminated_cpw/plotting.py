"""Figures use the same unrounded rows as the accompanying CSV files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# The same design retains its color across figures.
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


def column(rows, key):
    return np.asarray([row[key] for row in rows])


def curve(ax, rows, x, y, label, xscale=1, yscale=1):
    """Plot a named configuration with physical units applied only for display."""
    name, color, style = STYLES[label]
    ax.plot(column(rows, x)/xscale, column(rows, y)/yscale, style, color=color, label=name, lw=2)


def finish(fig, path):
    for ax in fig.axes:
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def figures(out, trajectories, spectra, lengths, regimes):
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
    finish(fig, out/"tracking.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained",
                             gridspec_kw={"height_ratios": [1.4, 1]})
    fig.suptitle("Bare 50 Ω through-line response at two fixed shared currents")
    for j, target in enumerate((4.5e9, 5.5e9)):
        for name in (*MAIN, "cpw_terminal_cap"):
            rows = [r for r in spectra if r["case"] == name and abs(r["fq_hz"]-target) < 1]
            freq, power = column(rows, "probe_hz")/1e9, column(rows, "power")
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
    finish(fig, out/"transmission.png")

    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    fig.suptitle("Ordinary series inductance and a line with the same total inductance")
    line_l = column(lengths, "line_l_h")*1e9
    for target, cut in [(ax, np.full(len(line_l), True)), (zoom, line_l <= .25)]:
        for kind, color in [("cpw", STYLES["cpw_fixed"][1]), ("coil", STYLES["series_coil"][1])]:
            for key, bias, style in [("peak_hz", "5.5 GHz qubit", "-"), ("at_low_qubit_hz", "4.5 GHz qubit", "--")]:
                target.plot(line_l[cut], column(lengths, kind+"_"+key)[cut]/1e9,
                            color=color, ls=style, label=f"{kind.upper()} · {bias}")
        target.axvline(.1, color="0.4", ls=":", lw=1, label="2 ps line / 100 pH coil")
        target.set(xlabel="Added coil L or CPW Zcτ (nH)", ylabel="First transmission zero (GHz)")
    ax.set_title("Up to a bare quarter wave at the original peak")
    zoom.set_title("Short-line region, Zc = 50 Ω")
    ax.legend(fontsize=8)
    finish(fig, out/"linear_inductance.png")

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
        caps.plot(column(rows, "fq_hz")/1e9, column(rows, key)*1e15, style, label=label, lw=2)
    energy.set(xlabel="Qubit frequency (GHz)", ylabel="Effective filter EJ / h (GHz)")
    caps.set(title="Peak-matched CPW · plasma check at 7.1 GHz",
             xlabel="Qubit frequency (GHz)", ylabel="Capacitance (fF)", ylim=(0, None))
    energy.legend(fontsize=9)
    caps.legend(fontsize=8)
    finish(fig, out/"junction_regime.png")
