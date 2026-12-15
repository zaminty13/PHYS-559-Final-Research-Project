# PHYS 559 — Shared-Current Purcell Filters

Can one flux-control current tune a superconducting transmon and its Purcell filter while maintaining sufficient protection against Purcell decay?

This project compares shared-current SQUID filters with conventional Purcell filters for a transmon tunable from 4.5 to 5.5 GHz, with readout near 7 GHz. The simulations show that a wider rejection bandwidth can compensate for imperfect frequency tracking.

Both single-SQUID redesigns exceed the 10 ms radiative lifetime target under nominal circuit conditions.

| Series capacitance | Parallel SQUID capacitance | Minimum radiative T₁ | External linewidth |
| ---: | ---: | ---: | ---: |
| 600 fF | 100 fF | 252 ms | 2.96–6.09 MHz |
| 800 fF | 200 fF | 197 ms | 2.27–7.87 MHz |

The external linewidths are calculated with a nominal internal linewidth of 5 kHz.

The 800 fF design was selected for its lower projected Kerr magnitude and better radiative protection under the assumed parameter variations. The 600 fF design provides a longer nominal radiative lifetime and more uniform readout coupling. An idealized four-SQUID array was also investigated to reduce nonlinearity.

## Reproduce the calculations

Tested on Windows with Python 3.14.7. From the repository root in PowerShell:

```powershell
py -3.14 -m venv .venv
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m pip install -r requirements.txt

$testtmp = Join-Path $env:TEMP ("phys559-tests-" + [guid]::NewGuid())
& $python -W error -m pytest -q --basetemp $testtmp

$out = Join-Path $env:TEMP ("phys559-" + [guid]::NewGuid())
& $python -W error -m simulate --out $out
```

The full simulation regenerates the current numerical results and figures. Using `--out` prevents the existing results from being overwritten.

Individual workflows are available through `references`, `tracking`, `idle`, `redesign`, and `final`. For example:

```powershell
& $python -W error -m simulate idle --out $out
```

## Repository

- [models/](models/) — Transmon models and dispersive shifts.
- [filters/](filters/) — Conventional and tunable filter models.
- [comparisons/](comparisons/) — Reference calculations and figures.
- [shared_control/](shared_control/) — Shared-current flux mapping and frequency tracking.
- [connected_system/](connected_system/) — Connected circuit models, relaxation, fabrication sensitivity, and driven response.
- [tests/](tests/) — Numerical validation and regression tests.
- [results/](results/) — Simulation data and figures.

## Main results

- [Frequency tracking](results/shared_control/)
- [Selected filter designs](results/redesign/selected.csv)
- [Relaxation times and readout linewidths](results/redesign/linewidth_summary.csv)
- [Frequency mismatch tolerance](results/redesign/common_intervals.csv)
- [Fabrication sensitivity](results/final/combined_summary.csv)
- [Driven-transmon calculations](results/final/)
- [Numerical convergence](results/final/convergence.csv)

The earlier `results/connected_system/` dataset is retained for historical comparison. Current connected-system calculations are stored in `results/connected_system_audit/`.

## Proposal figures

After running the full simulation, regenerate the four proposal data plots using Latin Modern Roman:

```powershell
$font = Join-Path $out 'lmroman10-regular.otf'
Invoke-WebRequest -Uri 'https://mirrors.mit.edu/CTAN/fonts/lm/fonts/opentype/public/lm/lmroman10-regular.otf' -OutFile $font
& $python -W error -m simulate proposal --out $out --font $font
```

The figures are saved in `$out\proposal`.

The [circuit schematic](comparisons/architecture.tex) can be compiled separately using Tectonic:

```powershell
tectonic --untrusted --outdir "$out\proposal" comparisons\architecture.tex
```

Neither TeX nor the additional font is required for the numerical simulations.

## Limitations

The radiative relaxation times exclude internal and contact losses. Fabrication sensitivity results depend on the assumed parameter variations and do not establish experimental fabrication yield. Projected Kerr coefficients describe the filter branch under a short-circuit boundary condition. The driven-transmon calculations estimate coherent leakage rather than experimental readout fidelity.

## References

- [Koch et al. — Transmon theory](https://arxiv.org/abs/cond-mat/0703002)
- [Sete et al. — Purcell filtering](https://arxiv.org/abs/1504.06030)
- [Yan et al. — Broadband Purcell filter](https://arxiv.org/abs/2306.06258v3)
- [Xiao et al. — Tunable Purcell filter](https://arxiv.org/abs/2507.06988v2)
- [Dumas et al. — Driven-transmon dynamics](https://arxiv.org/abs/2402.06615)