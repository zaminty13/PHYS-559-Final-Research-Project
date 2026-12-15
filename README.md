# PHYS 559 · Shared-current Purcell filters

Can one flux-control current protect a transmon across 4.5–5.5 GHz while preserving its 7 GHz readout? This repository includes the qubit spectrum, flux map, bare filter scattering and a connected qubit–readout–bath calculation.

The ideal LC design tracks within 0.541 MHz. An illustrative 2 ps, 50 Ω coplanar waveguide (CPW) terminated by a SQUID and peak-matched at zero flux gives 13.12 MHz maximum error. In a lossless filter with matched external readout linewidth, this shared CPW gives at least 82.4 ms radiative lifetime with the reference couplings. Including the assumed readout-internal loss reduces the minimum to 0.542 ms. [Current status](PROJECT_STATUS.md) · [Research history](RESEARCH_SUMMARY.md)

## Models and results

| Study | Implementation | Results or interpretation |
|---|---|---|
| Fixed shunt notch and through-path series-LC bandpass | [Notch](filters/fixed_notch/model.py) · [Bandpass](filters/bandpass/model.py) | [Comparison](results/comparisons/fixed_vs_bandpass) |
| Independently tuned SQUID notch | [SQUID and LC circuit](filters/tunable_notch) | [Held-bias and retuned responses](results/comparisons/fixed_vs_tunable) |
| Yan broadband bandpass | [Coupled modes and distributed shorted stubs](filters/broadband_bandpass) | [Paper and adapted designs](results/broadband_bandpass) · [Common-band comparison](results/comparisons/broadband_vs_notch) |
| Xiao tunable resonator filter | [Midpoint SQUID and damped readout/filter modes](filters/xiao_tunable) | [Source audit](docs/xiao_model_audit.md) · [Static linewidths](results/xiao_tunable) · [7 GHz adaptation](results/comparisons/xiao_vs_existing) |
| Single-current LC design | [Charge-basis transmon](models/transmon.py) · [Flux map and tracking](shared_control) | [Trial results](docs/milestone_4_tracking_results.md) · [Numerical tables](results/shared_control) |
| SQUID-terminated waveguide | [Shunt-branch model](filters/squid_terminated_cpw/model.py) | [Circuit, derivation and limits](docs/squid_terminated_cpw.md) · [Data and figures](results/squid_terminated_cpw) |
| Connected qubit, readout and bath | [Circuit](connected_system/circuit.py) · [Comparisons and calibration](connected_system/simulate.py) | [Architecture summary](results/connected_system/architecture_summary.csv) · [Allowable mismatch](results/connected_system/tolerance) · [Control and fabrication](results/connected_system/variation) · [SQUID regime](results/connected_system/regime) |

Numerical frequencies in the tables are in Hz unless the column specifies angular units. Through power is `|S21|²` between matched ports. Rejection is `−10 log10(power)` in dB. Xiao’s readout linewidth and susceptibility have different units and cannot be ranked on the power screen. [Scientific review](docs/scientific_review.md)

## Reproduce the studies

From the repository root in PowerShell, use the existing Python 3.14 environment. The [requirements](requirements.txt) pin the four scientific packages and pytest. For a fresh environment, install them with the environment’s Python and `-m pip install -r requirements.txt`.

~~~powershell
$projectPython = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $projectPython -m pytest -q -p no:cacheprovider
& $projectPython -m filters.fixed_notch.simulate
& $projectPython -m filters.bandpass.simulate
& $projectPython -m comparisons.fixed_vs_bandpass
& $projectPython -m comparisons.fixed_vs_tunable
& $projectPython -m filters.broadband_bandpass.simulate
& $projectPython -m comparisons.broadband_comparison
& $projectPython -m filters.xiao_tunable.simulate
& $projectPython -m comparisons.xiao_tunable_comparison
& $projectPython -m shared_control.simulate
& $projectPython -m filters.squid_terminated_cpw.simulate
~~~

These commands regenerate all 51 CSVs and 38 figures in `results/`. The fixed-versus-tunable comparison includes the standalone `filters.tunable_notch.simulate` outputs. The last two commands also accept `--out DIRECTORY`. For an independent full rebuild, copy `filters/`, `models/`, `comparisons/` and `shared_control/` into an empty directory and run the simulation commands there with the original environment’s absolute Python path. Run the archive tests in the project checkout, where the saved data and manifests live.

Run `& $projectPython -m connected_system.simulate` for the connected study. Its default destination is `results/connected_system/`. Use `--out DIRECTORY` to generate an independent copy. The `*_mismatch_grid.npz` files open with `numpy.load`. Rows index qubit flux and columns index signed notch displacement. The companion CSVs contain refined boundaries and the overlap with the fixed device’s reachable flux range.
