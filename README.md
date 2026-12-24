# Shared-current Purcell filters for a tunable transmon

Can one bias current tune a superconducting qubit and its Purcell filter together? For USC PHYS 559, I modeled a 4.5–5.5 GHz transmon, a readout resonator near 7 GHz, and a filter tuned by a superconducting quantum interference device (SQUID). I compared three single-SQUID designs after matching their external readout linewidths at the 5 GHz qubit bias.

**The design that tracked the qubit most closely gave the shortest minimum radiative lifetime.** The redesigned filters suppressed decay over a wider range of frequency mismatch. In simulation, the minimum radiative lifetime rose from 79 ms to 197 ms or 252 ms, depending on the design.

**[Read the PHYS 559 research proposal (PDF, 14 pages)](docs/purcell-filter-proposal.pdf)**

*Design and Feasibility of a Shared-Current Purcell Filter for Frequency-Tunable Superconducting Qubits* — Zayar Myint

The circuit diagram is on page 5. Tables 1 and 2 on pages 9–10 compare the three filter designs and show how internal losses limit the relaxation time. Figure 4 on page 11 shows how component variations affect each design.

## Which design would I choose?

| Series / parallel capacitance | Peak bare tracking error | Minimum radiative lifetime | Minimum with internal loss | External readout linewidth |
| --- | ---: | ---: | ---: | ---: |
| 150 / 40 fF · baseline | 10.8 MHz | 79.2 ms | 10.24 ms | 4.83–5.05 MHz |
| 600 / 100 fF | 24.2 MHz | 251.8 ms | 10.72 ms | 2.96–6.09 MHz |
| 800 / 200 fF | 33.2 MHz | 196.5 ms | 10.56 ms | 2.27–7.87 MHz |

The [nominal comparison](results/redesign/selected.csv) uses 257 uniformly spaced **flux** points, including the endpoints, and a nominal 5 kHz internal readout linewidth. Several geometry and control parameters change together. The table compares complete designs. All values are simulations.

- **For nominal protection and a narrower spread in readout coupling, choose 600 fF.** Its minimum radiative lifetime is the longest of the three.
- **For lower projected nonlinearity and better lower-tail radiative protection, I selected 800 fF.** Its peak projected Kerr magnitude drops from 11.4 to 7.44 MHz relative to 600 fF. Across 1,024 combined variation trials per design, the fifth percentile of the per-trial minimum radiative lifetime rises from 17.6 to 22.0 ms.
- **Losses change the decision.** Once contact and internal losses enter the variation study, 30.3% of the 800 fF trials and 32.8% of the 600 fF trials cover the full band and meet the 10 ms modeled lifetime target. These fractions depend on the assumed parameter distributions.

[Variation summary](results/final/combined_summary.csv) · [Individual draws](results/final/combined_draws.csv) · [Readout and decay trajectories](results/redesign/linewidth_trajectories.csv)

![Design sweep comparing estimated Kerr magnitude against geometry, frequency range, participation, and minimum radiative lifetime](results/redesign/design_tradeoffs.png)

The stars mark the three single-SQUID designs. The bottom-right panel shows the tradeoff between minimum radiative lifetime and projected Kerr magnitude.

## Run the calculations

For a quick check, open [selected.csv](results/redesign/selected.csv). Compare `min_t1_s` and `min_two_channel_s` in the `original_40fF`, `single`, and `single_800` rows. The separate `array` row models an idealized four-SQUID array.

From the repository root on Linux, create a new environment and run the transmon tests. This workflow was checked with Python 3.12.16 and the pinned [requirements](requirements.txt).

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg
python -W error -m pytest -q tests/test_transmon.py -p no:cacheprovider
```

Run the complete test suite and rebuild into separate temporary directories. **Always specify a fresh `--out`.** Without it the simulation writes to the tracked `results/` directory.

```bash
tmp=$(mktemp -d)
python -W error -m pytest -q -p no:cacheprovider --basetemp "$tmp/tests"
python -W error -m simulate --out "$tmp/rebuilt"
echo "$tmp/rebuilt"
```

The full calculation includes the reference comparisons, tracking, idle circuit, redesign, and final variation and drive studies. For a shorter run, supply one of `references`, `tracking`, `idle`, `redesign`, or `final` after `simulate`. The separate `proposal` command redraws plots from existing CSVs. Historical files in `results/connected_system/` are retained. The current idle study writes to `connected_system_audit/`.

**Reproduction notes.** A Linux run reproduced the table at the displayed precision. One Xiao comparison test required byte-identical CSVs and failed on a small numeric difference in `adapted_linewidth.csv`. An independent-flux mismatch bound for 800 fF also falls very close to zero. The corresponding zero-centered margins can change between finite and missing values across runs. Treat that boundary as unresolved.

<details>
<summary>PowerShell workflow from the original Windows setup (Python 3.14.7, not rerun here)</summary>

```powershell
py -3.14 -m venv .venv
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -m pip install -r requirements.txt
$testtmp = Join-Path $env:TEMP ("phys559-tests-" + [guid]::NewGuid())
& $python -W error -m pytest -q -p no:cacheprovider --basetemp $testtmp
$out = Join-Path $env:TEMP ("phys559-" + [guid]::NewGuid())
& $python -W error -m simulate --out $out
```

</details>

## How the model works

**Tuning and tracking.** A transmon is a weakly anharmonic superconducting circuit. Magnetic flux changes its transition frequency. The same current threads the filter SQUID through a different mutual inductance. In [the redesign model](connected_system/redesign.py),

$$
u_f = a u_q + b,\qquad L_J(u_f)=\frac{L_{J0}}{\cos(\pi u_f)}.
$$

Here $u_q$ and $u_f$ are qubit and filter flux in units of the flux quantum, $a$ is the mutual-inductance ratio, $b$ is a flux offset, and $L_{J0}$ is the zero-flux Josephson inductance. The operating range stays within one SQUID lobe. The tracking error is the filter notch frequency minus the bare qubit frequency. The [connected circuit](connected_system/circuit.py) also calculates the frequency shifted by loading.

**Decay and readout.** The readout line lets the qubit radiate energy through the resonator. A filter suppresses that path near the qubit frequency while leaving a transmission band near the resonator. The [rate calculation](connected_system/study.py) uses the loaded mode and rates in inverse seconds,

$$
T_{1,\mathrm{rad}}=\frac{1}{\Gamma_{\mathrm{ext}}},\qquad
T_{1,\mathrm{two}}=\frac{1}{\Gamma_{\mathrm{ext}}+\Gamma_{\mathrm{int}}}.
$$

The external rate describes radiation into the line in the nominal model. The internal rate adds resonator loss. Neither lifetime includes every device loss mechanism. The readout screen requires a valid mode at 6.9–7.1 GHz, external linewidth of 1–10 MHz, and $2|\chi|/\kappa \ge 0.10$, where $\chi$ is the dispersive shift and $\kappa$ the total readout linewidth, both in Hz.

**Rejection and limits.** For a 10 ms radiative target with the readout screen, the common artificial notch-offset windows are approximately −24.5 to +14.8 MHz for the baseline, −77.1 to +72.5 MHz for 600 fF, and −91.6 to +89.1 MHz for 800 fF. These [diagnostic windows](results/redesign/common_intervals.csv) describe allowed mismatch across the sweep. A physical flux actuator can have a narrower reach. They do not measure a 3 dB bandwidth.

The [variation study](connected_system/fabrication.py) samples junctions, capacitances, and control parameters. The quoted percentiles include the accessible band of each draw. See the full-coverage fractions separately. Projected Kerr uses a short-circuit boundary condition. [Driven calculations](results/final/) estimate coherent leakage. The project establishes neither fabrication yield nor measured readout fidelity.

## Code and references

Start with the [transmon model](models/transmon.py), [filters](filters/), and [shared control](shared_control/). The [reference comparisons](comparisons/), [tests](tests/), and [convergence data](results/final/convergence.csv) document the numerical checks.

- Koch et al., [transmon theory](https://arxiv.org/abs/cond-mat/0703002).
- Sete et al., [Purcell suppression](https://arxiv.org/abs/1504.06030).
- Yan et al., [broadband Purcell filtering](https://arxiv.org/abs/2306.06258).
- Xiao et al., [tunable Purcell filtering](https://arxiv.org/abs/2507.06988).
- Dumas et al., [driven-transmon dynamics](https://arxiv.org/abs/2402.06615).
