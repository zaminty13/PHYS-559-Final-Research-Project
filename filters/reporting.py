"""CSV and figure output for filter sweeps."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"


def magnitude_db(coefficient):
    """Keep a true transmission zero at -inf dB."""
    with np.errstate(divide="ignore"):
        return 20 * np.log10(np.abs(coefficient))


def column_rows(columns, **labels):
    """Put case labels first and reject uneven columns."""
    for values in zip(*columns.values(), strict=True):
        yield {**labels, **dict(zip(columns, values, strict=True))}


def broadcast_rows(columns, **labels):
    """Expand scalars and mesh axes before flattening a parameter sweep."""
    arrays = np.broadcast_arrays(*columns.values())
    flat = {key: a.ravel() for key, a in zip(columns, arrays, strict=True)}
    return list(column_rows(flat, **labels))


def write_csv(path, rows):
    """Replace the old CSV only after all rows have been written."""
    path = Path(path)
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        raise ValueError(f"No rows to export to {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, prefix=".phys559-", suffix=".tmp", delete=False,
                                mode="w", newline="", encoding="utf-8")
    pending = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=first.keys())
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def save_figure(fig, path, title, *, top=.94):
    from matplotlib import pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, fontsize=12)
    for ax in fig.axes:
        ax.grid(True, alpha=.25)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=180)
    plt.close(fig)
