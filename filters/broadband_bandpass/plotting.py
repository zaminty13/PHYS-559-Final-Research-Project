"""Shared plotting and CSV helpers for the new broadband study."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from filters.reporting import magnitude_db, write_csv


def save_figure(fig, path, title):
    """Save a labeled research figure without keeping GUI windows open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, fontsize=12)
    for ax in fig.axes:
        ax.grid(True, alpha=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def network_rows(freq_hz, scattering, label, **metadata):
    """Keep every complex coefficient and unrounded power value behind a trace."""
    freq_hz = np.asarray(freq_hz, dtype=float)
    scattering = np.asarray(scattering)
    if freq_hz.ndim != 1 or scattering.shape != (freq_hz.size, 2, 2):
        raise ValueError("Each exported frequency needs one complete 2-by-2 scattering matrix.")
    decibels = magnitude_db(scattering)
    rows = []
    for frequency, s, db in zip(freq_hz, scattering, decibels, strict=True):
        row = {"design": label, **metadata, "frequency_hz": frequency}
        for output in range(2):
            for input_ in range(2):
                name = f"s{output + 1}{input_ + 1}"
                value = s[output, input_]
                row.update({f"{name}_real": value.real, f"{name}_imag": value.imag,
                            f"{name}_db": float(db[output, input_])})
        transmitted = abs(s[1, 0]) ** 2
        reflected = abs(s[0, 0]) ** 2
        row.update(transmitted_power=transmitted, reflected_power=reflected,
                   power_balance_residual=transmitted + reflected - 1)
        rows.append(row)
    return rows


def plot_response(ax, freq_hz, scattering, label, reflection=False, **kwargs):
    """Draw raw transmission or reflection, leaving display limits to the caller."""
    coefficient = scattering[:, 0 if reflection else 1, 0]
    ax.plot(np.asarray(freq_hz) / 1e9, magnitude_db(coefficient), label=label, **kwargs)
    ax.set(xlabel="Frequency (GHz)", ylabel="Reflection |S11| (dB)" if reflection
           else "Transmission |S21| (dB)")


def export_traces(path, freq_hz, traces):
    """Write several same-grid traces with their explicit design metadata."""
    rows = (row for label, scattering, metadata in traces
            for row in network_rows(freq_hz, scattering, label, **metadata))
    write_csv(path, rows)
