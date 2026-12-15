"""Rebuild the results, or run one group of calculations."""
import argparse
from pathlib import Path
from time import perf_counter

from comparisons import lc, xiao, yan
from connected_system import final_study, idle, redesign
from filters.reporting import RESULTS
from shared_control import simulate as tracking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS, help="Results root (default: results/)")
    parser.add_argument("study", nargs="?", default="all",
                        choices=("all", "references", "tracking", "idle", "redesign", "final", "proposal"),
                        help="Run calculations, or redraw the proposal plots from CSVs under --out")
    parser.add_argument("--font", type=Path, help="Latin Modern Roman OTF file for the proposal plots")
    args = parser.parse_args()
    out = args.out
    if args.study == "proposal":
        from comparisons import proposal

        proposal.run(out, args.font)
        return
    if args.font is not None:
        parser.error("--font only applies to proposal")
    # Leave the historical results/connected_system/ dataset alone.
    for group, study, folder in (
        ("references", lc, out),
        ("references", yan, out),
        ("references", xiao, out),
        ("tracking", tracking, out),
        ("idle", idle, out / "connected_system_audit"),
        ("redesign", redesign, out / "redesign"),
        ("final", final_study, out / "final"),
    ):
        if args.study in ("all", group):
            start = perf_counter()
            study.run(folder)
            print(f"{study.__name__}  {perf_counter() - start:.2f} s  {folder}", flush=True)


if __name__ == "__main__":
    main()
