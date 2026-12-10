# Physics 559 project status

**9 December 2026 · local branch `filter-development`.** The models cover static qubit and filter frequencies, shared-current tracking, bare two-port scattering, and a separate Xiao readout/filter linewidth calculation. The proposed shunt filter’s connected Purcell lifetime, dispersive shift, and readout linewidth are still open.

| Design on the same 4.5–5.5 GHz qubit trajectory | Max / RMS mismatch (MHz) | Worst rejection at qubit (dB) | Min power throughout 6.9–7.1 GHz |
|---|---:|---:|---:|
| Original 150 fF local match | 0.541 / 0.204 | 52.89 | 92.58% |
| Add 100 pH series coil | 48.96 / 37.64 | 17.21 | 93.21% |
| Illustrative 2 ps CPW, original junctions | 648.30 / 585.16 | 0.32 | 99.16% |
| Same CPW, junctions resized for the old zero-flux peak | 13.12 / 8.40 | 23.23 | 96.49% |

The CPW result depends on the chosen impedance, delay and attachment. For the peak-matched design, keeping an illustrative filter-SQUID $E_J/E_C$ of at least 50 would require at least 38.30 fF effective phase capacitance. Limiting local capacitive admittance to 10% of the inductive value through 7.1 GHz allows at most 7.77 fF directly across the junctions. Actual capacitances and on-chip drive are missing. [Tracking and circuit data](results/squid_terminated_cpw/cases.csv) · [Classical-regime calculation](docs/squid_terminated_cpw.md)

## Validation

The pre-cleanup and current suites passed 175 and 182 tests respectively. Clean builds of the original and revised sources reproduced all 51 numerical tables and 38 figures byte-for-byte in the pinned Windows environment. The cleanup corrected Xiao’s sub-resolution inductance limit and the export of ambiguous or undefined linewidth comparisons. All archived nominal studies retain their numerical values. [Test suite](tests) · [Reproduction commands](README.md#reproduce-the-studies) · [Milestone history](RESEARCH_SUMMARY.md)

## Next research decision

Choose a target radiative lifetime and supply the qubit/readout coupling, readout mode and attachment, loss channels, signed mutuals and junction/layout capacitances. Model the electrical environment at the qubit and readout in the same circuit. Compare a no-filter control, a passive Yan implementation and the SQUID-terminated branch at comparable readout linewidth and dispersive shift. The resulting lifetime margin can set the allowable tracking error. [Connected-system equations and required measurements](docs/squid_terminated_cpw.md#next-decision-for-a-connected-system)
