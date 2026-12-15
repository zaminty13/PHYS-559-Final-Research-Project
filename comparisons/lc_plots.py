"""Plots for the fixed LC and independently tuned notch comparisons."""
from itertools import cycle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from filters.lc import NOTCH_TOL_HZ, shunt_network
from filters.reporting import magnitude_db


STYLES = {
    "notch": {"label": "Fixed notch", "color": "#175680", "linestyle": "-"},
    "bandpass": {"label": "Fixed bandpass", "color": "#ae4e21", "linestyle": "--"},
}
DISPLAY_DB = 60
GHZ = 1e9
BLUE = "#175680"
RUST = "#aa491c"
TEAL = "#007769"
GRAY = "#565e65"
FLUX = r"Normalized flux $u = \Phi/\Phi_0$"
TRANSMISSION = r"Transmission $20\,\log_{10}|S_{21}|$ (dB)"
ATTENUATION = r"Attenuation $-20\,\log_{10}|S_{21}|$ (dB)"


def plot_response(output, freq_hz, coefficients, title, ylabel, *, attenuation=False):
    """Clip only the plotted trace at 60 dB."""
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    fig.subplots_adjust(left=0.105, right=0.97, top=0.79, bottom=0.21)
    fig.suptitle(title, x=0.105, y=0.96, ha="left", fontsize=17, fontweight="bold")
    for kind, coefficient in coefficients.items():
        shown_db = np.maximum(magnitude_db(coefficient), -DISPLAY_DB)
        ax.plot(freq_hz / GHZ, -shown_db if attenuation else shown_db,
                linewidth=2, **STYLES[kind])
    for target in (5e9, 7e9):
        if freq_hz[0] <= target <= freq_hz[-1]:
            ax.axvline(target / GHZ, color="#6d7379", linestyle=":", linewidth=1, zorder=0)
    ax.set_xlim(freq_hz[0] / GHZ, freq_hz[-1] / GHZ)
    if attenuation:
        ax.set_xticks(np.linspace(freq_hz[0], freq_hz[-1], 11) / GHZ)
    ax.set_ylim((-2, DISPLAY_DB + 2) if attenuation else (-DISPLAY_DB - 2, 2))
    ax.set_xlabel("Evaluation frequency (GHz)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#d9dee1", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0,
              frameon=False, ncols=2, handlelength=2.8)
    if attenuation:
        note = "Fixed components throughout. Attenuation above 60 dB is drawn at 60 dB."
    else:
        note = "Dotted lines mark the 5 GHz notch and 7 GHz readout. The display floor is −60 dB."
    fig.text(0.105, 0.045, note, fontsize=9, color="#40494e")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def values(rows, name):
    """Blank fields become gaps in the plot."""
    return np.array([row[name] for row in rows], dtype=float)


def save(fig, path, title, note):
    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.supxlabel(note, fontsize=9, color=GRAY)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_inductance(path, rows, u):
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    inductance_nh = values(rows, "inductance_h") * 1e9
    ax.axvspan(u[-1], 0.5, color="#e5e8e9", label="Excluded near half flux")
    ax.plot(u, inductance_nh, color=BLUE)
    ax.plot(0, inductance_nh[0], "o", color=RUST, clip_on=False,
            label=f"Zero-flux reference  ·  {inductance_nh[0]:.3f} nH")
    ax.set(xlim=(0, 0.5), xlabel=FLUX, ylabel=r"Effective inductance $L_J$ (nH)")
    ax.legend(loc="upper left")
    save(fig, path, "SQUID inductance rises toward half flux",
         f"The model includes the endpoint u = {u[-1]:.2f}. The inductance diverges at u = 0.50.")


def plot_tuning(path, rows, u, markers):
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    predicted = values(rows, "analytical_notch_hz")
    extracted = values(rows, "network_notch_hz")
    ax.plot(u, predicted / GHZ, color=BLUE, label="Analytical tuning law")
    ax.plot(u[markers], extracted[markers] / GHZ, "o", color=RUST, mfc="white",
            clip_on=False, label="scikit-rf minima (selected samples)")
    ax.set(xlim=(0, u[-1]), xlabel=FLUX, ylabel="Notch frequency (GHz)")
    ax.legend(loc="lower left")
    error_hz = np.max(abs(extracted - predicted))
    save(fig, path, "Notch frequency across the allowed flux range",
         f"Maximum discrepancy across all {len(u)} biases is {error_hz:.3g} Hz "
         f"(acceptance tolerance {NOTCH_TOL_HZ:g} Hz).")


def plot_transmission(path, rows):
    fig, ax = plt.subplots(figsize=(8.5, 4.9), layout="constrained")
    grid = np.linspace(3 * GHZ, 9 * GHZ, 3001)
    colors = cycle([TEAL, "#7a4488", "#755d16", "#606c79"])
    for row in rows:
        center = row["analytical_notch_hz"]
        # Sample the center explicitly when it falls between two plotting points.
        freq = np.unique(np.append(grid, center)) if grid[0] <= center <= grid[-1] else grid
        s21 = shunt_network(freq, row["inductance_h"]).s[:, 1, 0]
        shown = np.maximum(magnitude_db(s21), -DISPLAY_DB)
        u = row["normalized_flux_phi0"]
        if row["filter_type"] == "fixed":
            label, style = "Fixed notch", dict(color=BLUE, linewidth=3.4)
        elif u == 0:
            label, style = "SQUID at zero flux", dict(color=RUST, linestyle="--")
        else:
            label = f"u = {u:.4f}   ({center / GHZ:.2f} GHz)"
            style = dict(color=next(colors))
        ax.plot(freq / GHZ, shown, label=label, **style)
    ax.set(xlim=(3, 9), ylim=(-DISPLAY_DB - 2, 2), xlabel="Evaluation frequency (GHz)",
           ylabel=TRANSMISSION)
    ax.legend(loc="lower right", fontsize=9)
    save(fig, path, "Transmission at fixed and tunable operating points",
         "The fixed and zero-flux traces coincide. The display floor is −60 dB.")


def plot_depth_bandwidth(path, rows, u, markers):
    fig, (depth, width) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    depth.plot(u, values(rows, "ideal_center_abs_s21"), color=TEAL)
    depth.set(xlim=(0, u[-1]), ylim=(-0.065, 1.0), yticks=[0, 0.5, 1],
              xlabel=FLUX, ylabel=r"Center transmission $|S_{21}|$",
              title="Exact resonance")
    width.plot(u, values(rows, "analytical_bandwidth_hz") / GHZ, color=BLUE,
               label=r"Analytical $Z_0/(4\pi L_J)$")
    widths_ghz = values(rows, "network_bandwidth_hz") / GHZ
    width.plot(u[markers], widths_ghz[markers], "o", color=RUST, mfc="white",
               clip_on=False, label="scikit-rf half-power crossings")
    width.set(xlim=(0, u[-1]), ylim=(0, None), xlabel=FLUX, ylabel="Bandwidth (GHz)",
              title="Half-power rejection interval")
    width.legend(loc="lower left", fontsize=9)
    save(fig, path, "Ideal notch depth and rejection bandwidth",
         "Zero center transmission means +∞ dB ideal attenuation.\n"
         "Bandwidth is the interval with transmitted power below ½.")


def plot_readout(path, rows, u, fixed):
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    db = values(rows, "network_s21_db_7ghz")
    ax.axhline(fixed["network_s21_db_7ghz"], color=RUST, linestyle="--",
               label="Fixed notch")
    ax.plot(u, db, color=BLUE, label="SQUID notch")
    ax.set(xlim=(0, u[-1]), ylim=(None, 0), xlabel=FLUX, ylabel=TRANSMISSION)
    ax.legend(loc="center right")
    power = 10 ** (db / 10)
    save(fig, path, "Transmission at the 7 GHz readout frequency",
         f"At u = 0, {db[0]:.3f} dB transmits {power[0]:.2%} of incident power. "
         f"At u = {u[-1]:.2f}, {db[-1]:.3f} dB transmits {power[-1]:.2%}.")


def plot_targets(path, rows):
    fig, (main, offset) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    target = values(rows, "target_hz") / GHZ
    reachable = np.array([row["reachable"] for row in rows])
    matched = target[reachable]
    main.axvspan(matched[-1], target[-1], color="#eceeef")
    main.axvline(matched[-1], color=GRAY, linestyle=":", linewidth=1)
    main.plot(target, np.minimum(values(rows, "fixed_attenuation_db"), DISPLAY_DB),
              color=BLUE, linewidth=3.4, label="Fixed notch")
    main.plot(target, np.minimum(values(rows, "zero_flux_attenuation_db"), DISPLAY_DB),
              color=RUST, linestyle="--", label="SQUID at zero flux")
    ideal = values(rows, "retuned_ideal_attenuation_db")[reachable]
    main.plot(matched, np.minimum(ideal, DISPLAY_DB), color=TEAL,
              label="Independently retuned (+∞ dB)")
    main.text((target[-1] + matched[-1]) / 2, DISPLAY_DB - 2,
              "Retuning\nunreachable", color=GRAY, ha="center", va="top")
    main.set(xlim=(target[0], target[-1]), xticks=np.linspace(target[0], target[-1], 5),
             ylim=(0, DISPLAY_DB + 4),
             xlabel="Target frequency (GHz)", ylabel=ATTENUATION, title="On target")
    main.legend(loc="lower center", fontsize=8.5)
    for field, label, color, line in [
        ("minus_10mhz_attenuation_db", "10 MHz below target", BLUE, "-"),
        ("plus_10mhz_attenuation_db", "10 MHz above target", RUST, "--"),
    ]:
        offset.plot(matched, values(rows, field)[reachable], color=color,
                    linestyle=line, label=label)
    offset.set(xlim=(matched[0], matched[-1]), xlabel="Reachable target frequency (GHz)",
               ylabel=ATTENUATION, title="At fixed bias after tuning")
    offset.legend(loc="upper left", fontsize=9)
    save(fig, path, "Rejection across the candidate qubit interval",
         "The fixed and zero-flux curves overlap. The left panel caps attenuation at 60 dB.\n"
         "The right panel holds the bias fixed for both illustrative 10 MHz frequency errors.")


STYLE = {"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
         "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": "#dce1e3",
         "grid.linewidth": 0.7, "legend.frameon": False, "lines.linewidth": 2.1,
         "lines.markersize": 5.5}


def tunable_figures(design, comparison, flux_rows, target_rows, representative):
    u = values(flux_rows, "normalized_flux_phi0")
    markers = np.linspace(0, len(u) - 1, min(len(u), 13), dtype=int)
    fixed = next(row for row in representative if row["filter_type"] == "fixed")
    with plt.rc_context(STYLE):
        plot_inductance(design / "inductance.png", flux_rows, u)
        plot_tuning(design / "notch_frequency.png", flux_rows, u, markers)
        plot_depth_bandwidth(design / "depth_bandwidth.png", flux_rows, u, markers)
        plot_transmission(comparison / "transmission.png", representative)
        plot_readout(comparison / "readout.png", flux_rows, u, fixed)
        plot_targets(comparison / "target_attenuation.png", target_rows)
