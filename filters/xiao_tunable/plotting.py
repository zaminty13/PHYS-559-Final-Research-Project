"""Figure helpers for static susceptibility and linewidth, with explicit units."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_figure(figure, path, title):
    """Save a readable scientific figure without opening an interactive window."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.suptitle(title, fontsize=12)
    for axis in figure.axes:
        axis.grid(True, alpha=.25)
    figure.tight_layout(rect=(0,0,1,.92))
    figure.savefig(path,dpi=180)
    plt.close(figure)
