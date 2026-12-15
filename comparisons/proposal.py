"""Redraw the four proposal plots from the saved tables, without running the solvers."""
import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator

mpl.use("Agg")
import matplotlib.pyplot as plt


# Keep the proposal's order, colors and line styles across all four figures.
STYLES = {
    "original_40fF": ("Original", "#1f77b4", "-"),
    "single": ("600 fF", "#ff7f0e", "--"),
    "single_800": ("800 fF", "#2ca02c", "-"),
    "none": ("No filter", "#d62728", "-."),
    "yan": ("Adapted Yan", "#9467bd", ":"),
}
SINGLES = ("original_40fF", "single", "single_800")


def _curve(ax, key, x, y, **kwargs):
    label, color, style = STYLES[key]
    ax.plot(x, y, label=label, color=color, ls=style, **kwargs)


def _panels(left, right, height):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, height), layout="constrained")
    for ax, title in zip(axes, (f"(a) {left}", f"(b) {right}"), strict=True):
        ax.set_title(title, loc="left", pad=7)
        ax.grid(True, alpha=.19, linewidth=.6)
        ax.set_axisbelow(True)
    return fig, *axes


def _save(fig, path):
    fig.savefig(path, dpi=350, bbox_inches="tight", pad_inches=.055, facecolor="white")
    plt.close(fig)


def _nominal(out, traces, intervals):
    fixed = traces[traces["law"] == "constant_G"]
    nominal = fixed[fixed["nominal_internal_width_hz"] == 0]
    lossy = fixed[fixed["nominal_internal_width_hz"] == 5000]
    windows = intervals[(intervals["target_s"] == .01) &
                        (intervals["criterion"] == "lifetime_readout") &
                        (intervals["perturbation"] == "artificial")]

    fig, a, b = _panels("Nominal frequency mismatch", "Common 10 ms tolerance", 3)
    for i, key in enumerate(SINGLES):
        d = nominal[nominal["case"] == key]
        delta = d["delta_hz"] / 1e6
        _curve(a, key, d["fq_hz"] / 1e9, delta)
        window, = windows[windows["design"] == key]
        lo, hi = window["common_low_hz"] / 1e6, window["common_high_hz"] / 1e6
        color = STYLES[key][1]
        b.hlines(i, lo, hi, color=color, lw=5, alpha=.75)
        b.plot([lo, hi], [i, i], "|", color=color, ms=11, mew=1.3)
        b.plot([delta.min(), delta.max()], [i, i], "o-", color=color, ms=3, mec="white", mew=.5)
        for edge in (lo, hi):
            b.text(edge, i - .18, f"{edge:.1f}", ha="center", va="bottom", fontsize=7.5)
    a.axhline(0, color=".35", lw=.7)
    a.set(xlabel="Bare transmon frequency (GHz)", ylabel=r"$f_{\mathrm{notch}}-f_{01}$ (MHz)",
          xlim=(4.49, 5.51))
    a.xaxis.set_major_locator(MultipleLocator(.25))
    a.legend(loc="best")
    b.axvline(0, color=".35", lw=.7)
    b.set_yticks(range(3), [STYLES[k][0] for k in SINGLES])
    b.set(ylim=(2.55, -.55), xlim=(-112, 112), xlabel="Allowed signed mismatch (MHz)")
    b.grid(axis="y", visible=False)
    _save(fig, out / "frequency_tracking.png")

    fig, a, b = _panels("Radiative protection", "External readout linewidth", 3.15)
    for key in STYLES:
        d = nominal[nominal["case"] == key]
        _curve(a, key, d["fq_hz"] / 1e9, d["t1_s"] * 1e3)
        d = lossy[lossy["case"] == key]
        _curve(b, key, d["fq_hz"] / 1e9, d["kappa_ext_hz"] / 1e6)
    a.set(yscale="log", ylabel=r"Idle radiative $T_1$ (ms)")
    a.axhline(10, color=".25", lw=.9, ls="--")
    a.text(4.51, 13, "10 ms target", fontsize=7.5, va="bottom")
    b.set_ylabel(r"$\kappa_{\mathrm{ext}}/2\pi$ (MHz)")
    for ax in (a, b):
        ax.set(xlabel="Bare transmon frequency (GHz)", xlim=(4.49, 5.51))
        ax.xaxis.set_major_locator(MultipleLocator(.25))
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    _save(fig, out / "radiative_protection.png")


def _fabrication(out, draws, summary):
    fig, a, b = _panels("Accessible-band lifetime", "Coverage and 10 ms criterion", 3.1)
    stats = summary[(summary["case"] == "combined") & (summary["samples"] == 1024)]
    rows = []
    for key in SINGLES:
        row, = stats[stats["design"] == key]
        rows.append(row)
        times = np.sort(draws["min_rad_s"][draws["design"] == key]) * 1e3
        if len(times) != row["samples"] or not np.all(times > 0):
            raise ValueError(f"Check the combined draws for {key}")
        _curve(a, key, times, np.arange(1, len(times) + 1) / len(times), drawstyle="steps-post")
    a.axvline(10, color=".25", lw=.9, ls="--")
    a.axhline(.05, color=".55", lw=.7, ls=":")
    a.set(xscale="log", xlabel=r"Minimum radiative $T_1$ (ms)", ylabel="Cumulative fraction",
          ylim=(0, 1.01))
    a.legend(loc="lower right")
    x = np.arange(3)
    for offset, field, label, hatch, alpha in (
        (-.17, "rad_full_pass_fraction", "Radiative only", None, 1),
        (.17, "modeled_full_pass_fraction", "With extra losses", "///", .8),
    ):
        bars = b.bar(x + offset, [100 * r[field] for r in rows], .34, label=label,
                     hatch=hatch, alpha=alpha, edgecolor=".25", linewidth=.45)
        b.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.5)
    b.set_xticks(x, [STYLES[k][0] for k in SINGLES])
    b.set(ylim=(0, 112), ylabel="Full-band passing fraction (%)")
    b.legend(loc="upper left", bbox_to_anchor=(0, -.15))
    _save(fig, out / "fabrication_sensitivity.png")


def _response(out, drive, pulses):
    fig, a, b = _panels("Resonant-drive notch shift", "At three-photon resonance", 3.25)
    for key in SINGLES:
        d = drive[(drive["design"] == key) & (drive["detuning_in_widths"] == 0)]
        d.sort(order="readout_photons")
        _curve(a, key, d["readout_photons"], -d["min_notch_shift_hz"] / 1e6, marker="o", ms=2.8)
    a.axvline(20, color=".45", ls=":", lw=.8)
    a.set(xlabel="Nominal readout occupation (photons)", ylabel="Maximum notch downshift (MHz)")
    a.legend(loc="upper left")
    # Each trace uses that circuit's own resonance and pulse duration.
    selected = pulses[(pulses["ng"] == 0) & (pulses["match"] == "occupation") &
                      (pulses["reference_n"] == 10) & (pulses["offset_hz"] == 0) &
                      (pulses["envelope"] == "sin2")]
    for key, marker in (("single", "s"), ("single_800", "o"), ("none", "x"), ("yan", "^")):
        d = selected[selected["case"] == key]
        d.sort(order="plateau_s")
        _curve(b, key, d["plateau_s"] * 1e9, d["p_after"] * 100, marker=marker, ms=4, mfc="none")
    b.set(xlabel="Pulse plateau duration (ns)", ylabel="Residual leakage (%)", ylim=(0, 105))
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=2)
    _save(fig, out / "nonlinear_response.png")


def run(root, font):
    """Use Latin Modern Roman for text and Computer Modern for the equations."""
    if font is not None:
        font_manager.fontManager.addfont(font)
    family = "Latin Modern Roman"
    try:
        font_manager.findfont(family, fallback_to_default=False)
    except ValueError as exc:
        raise ValueError("Use --font with lmroman10-regular.otf for the proposal") from exc

    def table(name):
        return np.genfromtxt(root / name, delimiter=",", names=True, dtype=None, encoding="utf-8")

    out = root / "proposal"
    out.mkdir(exist_ok=True)
    with mpl.rc_context({
        "font.family": family, "mathtext.fontset": "cm", "font.size": 9,
        "axes.titlesize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.fontsize": 8, "legend.frameon": False, "lines.linewidth": 1.65,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
    }):
        traces = table("redesign/linewidth_trajectories.csv")
        traces.sort(order="fq_hz")
        _nominal(out, traces, table("redesign/common_intervals.csv"))
        _fabrication(out, table("final/combined_draws.csv"), table("final/combined_summary.csv"))
        _response(out, table("redesign/drive_response.csv"), table("final/pulses.csv"))
    print(f"Proposal figures saved in {out}")
