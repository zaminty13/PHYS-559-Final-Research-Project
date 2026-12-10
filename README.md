# PHYS 559 · Shared-current Purcell filters

Can one flux-control current keep a protective filter notch aligned with a transmon across 4.5–5.5 GHz while passing readout power across 6.9–7.1 GHz? This repository models the qubit spectrum, flux map, and filter response. The connected qubit lifetime is the next research question.

The ideal LC design tracks within 0.541 MHz. A 2 ps, 50 Ω coplanar waveguide (CPW) terminated by a SQUID and matched at zero flux gives 13.12 MHz maximum error, 23.23 dB worst rejection at the qubit, and 96.49% minimum readout power. The waveguide parameters are illustrative. The present two-port screen requires 90% readout power. A target lifetime will be needed to set an allowable tracking error. [Current status](PROJECT_STATUS.md) · [Research history](RESEARCH_SUMMARY.md)

## Models and results

| Study | Implementation | Results or interpretation |
|---|---|---|
| Fixed shunt notch and through-path series-LC bandpass | [Notch](filters/fixed_notch/model.py) · [Bandpass](filters/bandpass/model.py) | [Comparison](results/comparisons/fixed_vs_bandpass) |
| Independently tuned SQUID notch | [SQUID and LC circuit](filters/tunable_notch) | [Held-bias and retuned responses](results/comparisons/fixed_vs_tunable) |
| Yan broadband bandpass | [Coupled modes and distributed shorted stubs](filters/broadband_bandpass) | [Paper and adapted designs](results/broadband_bandpass) · [Common-band comparison](results/comparisons/broadband_vs_notch) |
| Xiao tunable resonator filter | [Midpoint SQUID and damped readout/filter modes](filters/xiao_tunable) | [Source audit](docs/xiao_model_audit.md) · [Static linewidths](results/xiao_tunable) · [7 GHz adaptation](results/comparisons/xiao_vs_existing) |
| Single-current LC design | [Charge-basis transmon](models/transmon.py) · [Flux map and tracking](shared_control) | [Trial results](docs/milestone_4_tracking_results.md) · [Numerical tables](results/shared_control) |
| SQUID-terminated waveguide | [Shunt-branch model](filters/squid_terminated_cpw/model.py) | [Circuit, derivation and limits](docs/squid_terminated_cpw.md) · [Data and figures](results/squid_terminated_cpw) |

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
