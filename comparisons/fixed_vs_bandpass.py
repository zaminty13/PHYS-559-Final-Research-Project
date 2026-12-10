"""Compare the existing shunt notch with the series-LC bandpass baseline."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from filters.fixed_notch.simulate import simulate as simulate_notch
from filters.bandpass.simulate import simulate as simulate_bandpass
from filters.reporting import RESULTS, magnitude_db, write_csv


OUTPUT = RESULTS / "comparisons" / "fixed_vs_bandpass"
STYLES = {
    "notch": {"label": "Fixed notch", "color": "#175680", "linestyle": "-"},
    "bandpass": {"label": "Fixed bandpass", "color": "#ae4e21", "linestyle": "--"},
}
DISPLAY_LIMIT_DB = 60
GHZ = 1e9


def plot_response(output, freq_hz, coefficients, title, ylabel, *, attenuation=False):
    """Draw the original comparison with the 60 dB limit applied only to display."""
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    fig.subplots_adjust(left=0.105, right=0.97, top=0.79, bottom=0.21)
    fig.suptitle(title, x=0.105, y=0.96, ha="left", fontsize=17, fontweight="bold")
    for kind, coefficient in coefficients.items():
        shown_db = np.maximum(magnitude_db(coefficient), -DISPLAY_LIMIT_DB)
        ax.plot(freq_hz / GHZ, -shown_db if attenuation else shown_db,
                linewidth=2, **STYLES[kind])
    for target in (5e9, 7e9):
        if freq_hz[0] <= target <= freq_hz[-1]:
            ax.axvline(target / GHZ, color="#6d7379", linestyle=":", linewidth=1, zorder=0)
    ax.set_xlim(freq_hz[0] / GHZ, freq_hz[-1] / GHZ)
    if attenuation:
        ax.set_xticks(np.linspace(freq_hz[0], freq_hz[-1], 11) / GHZ)
    ax.set_ylim((-2, DISPLAY_LIMIT_DB + 2) if attenuation else (-DISPLAY_LIMIT_DB - 2, 2))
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


def main():
    """Regenerate the three comparison figures and the original two-row CSV."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    notch, notch_row = simulate_notch()
    bandpass, bandpass_row = simulate_bandpass()
    freq_hz = notch.f
    candidate = (freq_hz >= 4.5e9) & (freq_hz <= 5.5e9)
    transmission = {"notch": notch.s[:, 1, 0], "bandpass": bandpass.s[:, 1, 0]}
    reflection = {"notch": notch.s[:, 0, 0], "bandpass": bandpass.s[:, 0, 0]}
    plot_response(OUTPUT / "transmission.png", freq_hz, transmission,
                  "Transmission through the fixed filters", r"$20\,\log_{10}|S_{21}|$ (dB)")
    plot_response(OUTPUT / "reflection.png", freq_hz, reflection,
                  "Reflection from the fixed filters", r"$20\,\log_{10}|S_{11}|$ (dB)")
    plot_response(OUTPUT / "candidate_attenuation.png", freq_hz[candidate],
                  {kind: s21[candidate] for kind, s21 in transmission.items()},
                  "Attenuation across the candidate qubit interval", r"$-20\,\log_{10}|S_{21}|$ (dB)",
                  attenuation=True)
    write_csv(OUTPUT / "comparison.csv", [notch_row, bandpass_row])
    print(f"Wrote three figures and comparison.csv to {OUTPUT}")


if __name__ == "__main__":
    main()
