"""Compare a lumped coil and a resolved line on the archived E-local5 trajectory."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from filters.common import Z0, inductance
from filters.reporting import RESULTS, write_csv
from filters.benchmarks import MIN_READOUT_POWER, MISMATCH_HZ, READOUT_BAND_HZ
from models.transmon import calibrate
from shared_control.actuator import FluxMap
from shared_control.performance import attenuation
from shared_control.tracking import HIGH, LOW, trials
from .model import Branch, junction_regime
from .plotting import figures

READOUT_LOW, READOUT_HIGH = READOUT_BAND_HZ
OUTPUT = RESULTS / "squid_terminated_cpw"


def reference_design():
    """Use the same LC value-and-slope design that generated the archived E-local5 row."""
    case = next(case for case in trials() if case.label == "E-local5")
    return Branch(case.c, inductance(case.peak, case.c)), FluxMap(case.ratio, case.offset), case.peak


def designs(ideal, peak, end_flux):
    """Controlled changes. Only the named peak match changes the nominal junction sum."""
    line = replace(ideal, delay_s=2e-12)
    matched = line.match_zero_flux(peak)
    regime = junction_regime(matched.junction_h(end_flux), probe_hz=READOUT_HIGH)
    return {
        "ideal": ideal,
        "series_coil": replace(ideal, series_h=line.line_ohm * line.delay_s),
        "cpw_fixed": line,
        "cpw_peak_matched": matched,
        "cpw_ej_minus_1pct": replace(matched, lj0_h=matched.lj0_h / 0.99),
        "cpw_ej_plus_1pct": replace(matched, lj0_h=matched.lj0_h / 1.01),
        "cpw_terminal_cap": replace(matched, parallel_f=regime["max_parallel_f_for_10pct_admittance"]),
    }


def paired(branch, uq, uf, fq):
    """Hold the hardware and shared current fixed during every frequency probe."""
    fn = np.array([branch.fundamental_hz(u) for u in uf])
    transmission = np.abs(branch.scattering(fq, uf)[1])**2
    readout_min, _ = branch.band_power(READOUT_LOW, READOUT_HIGH, uf)
    _, imposed = branch.band_power(fn - MISMATCH_HZ, fn + MISMATCH_HZ, uf)
    _, additional = branch.band_power(fq - MISMATCH_HZ, fq + MISMATCH_HZ, uf)
    return dict(uq=uq, uf=uf, fq_hz=fq, notch_hz=fn, delta_hz=fn-fq,
                lj_h=branch.junction_h(uf), actual_power=transmission,
                readout_7ghz_power=np.abs(branch.scattering(7e9, uf)[1])**2,
                min_readout_power=readout_min, imposed_worst_power=imposed,
                additional_worst_power=additional)


def summary(data):
    """Frequency-uniform RMS and worst sampled biases. Each probe band is continuous."""
    fq, delta = data["fq_hz"], data["delta_hz"]
    max_index = np.argmax(np.abs(delta))
    return dict(
        min_notch_hz=min(data["notch_hz"]), max_notch_hz=max(data["notch_hz"]),
        max_abs_error_hz=abs(delta[max_index]), fq_at_max_error_hz=fq[max_index],
        rms_error_hz=np.sqrt(np.trapezoid(delta[::-1]**2, fq[::-1]) / (fq[0]-fq[-1])),
        worst_actual_db=attenuation(max(data["actual_power"])),
        fq_at_worst_actual_hz=fq[np.argmax(data["actual_power"])],
        min_readout_power=min(data["min_readout_power"]),
        fq_at_worst_readout_hz=fq[np.argmin(data["min_readout_power"])],
        worst_imposed_db=attenuation(max(data["imposed_worst_power"])),
        worst_additional_db=attenuation(max(data["additional_worst_power"])),
    )


def records(label, columns):
    """Preserve unrounded values for plotting, independent review and reuse."""
    return [dict(case=label, **dict(zip(columns, values, strict=True)))
            for values in zip(*columns.values(), strict=True)]


def run(out=OUTPUT):
    """Write only the new comparison under out. All frequencies in the CSVs use Hz."""
    out = Path(out)
    ideal, actuator, peak = reference_design()
    qubit = calibrate(peak=HIGH)
    uq = np.linspace(0, qubit.inverse(LOW), 1025)
    uf = actuator.filter_flux(uq)
    fq = np.array([qubit.frequency(u) for u in uq])
    study = designs(ideal, peak, uf[-1])

    metrics, trajectories, regimes, spectra = [], [], [], []
    for label, branch in study.items():
        data = paired(branch, uq, uf, fq)
        trajectories.extend(records(label, data))
        fine = summary(data)
        coarse = summary({key: values[::4] for key, values in data.items()})
        zero = junction_regime(branch.lj0_h, probe_hz=READOUT_HIGH)
        row = dict(case=label, coupling_f=branch.coupling_f, lj0_h=branch.lj0_h,
                   ic_sum_a=zero["effective_critical_current_a"], series_h=branch.series_h,
                   delay_s=branch.delay_s, line_ohm=branch.line_ohm,
                   line_l_h=branch.line_ohm*branch.delay_s, line_c_f=branch.delay_s/branch.line_ohm,
                   terminal_cap_in_rf_model_f=branch.parallel_f, mutual_ratio=actuator.ratio,
                   normalized_offset=actuator.offset, qubit_low_hz=fq[-1], qubit_high_hz=fq[0],
                   **fine)
        for key in ("max_abs_error_hz", "rms_error_hz", "worst_actual_db", "min_readout_power",
                    "worst_imposed_db", "worst_additional_db"):
            row["fine_minus_coarse_" + key] = fine[key] - coarse[key]
        row["passes_tracking_and_readout"] = (fine["max_abs_error_hz"] <= MISMATCH_HZ
                                              and fine["min_readout_power"] >= MIN_READOUT_POWER)
        metrics.append(row)
        gain = abs(branch.junction_current_per_volt(7e9, uf))
        for bias, flux, qubit_hz, lj, amps_per_volt in zip(uq, uf, fq, data["lj_h"], gain, strict=True):
            regime = junction_regime(lj, probe_hz=READOUT_HIGH, parallel_f=branch.parallel_f or None)
            # Incident rms voltage is sqrt(Z0*P). The phase criterion uses the peak current.
            peak_amps = 0.1 * regime["effective_critical_current_a"]
            regimes.append(dict(case=label, uq=bias, uf=flux, fq_hz=qubit_hz, lj_h=lj,
                                probe_hz=READOUT_HIGH, drive_hz=7e9, gain_a_per_v=amps_per_volt,
                                incident_w_at_0p1_ic_peak=(peak_amps/amps_per_volt)**2/(2*Z0),
                                **regime))
        for index in (0, len(fq)-1):
            # Include the calculated zero and actual qubit point on top of the plot grid.
            probes = np.unique(np.r_[np.linspace(3.3e9, 7.6e9, 861), fq[index], data["notch_hz"][index]])
            s11, s21 = branch.scattering(probes, uf[index])
            spectra.extend(records(label, dict(fq_hz=np.full_like(probes, fq[index]),
                                  uf=np.full_like(probes, uf[index]), probe_hz=probes,
                                  s11_real=s11.real, s11_imag=s11.imag, s21_real=s21.real,
                                  s21_imag=s21.imag, power=abs(s21)**2)))

    length_sweep = []
    # Span the electrically short comparison and a bare quarter-wave line at the old peak.
    delays = np.unique(np.r_[np.linspace(0, 1/(4*peak), 151), study["cpw_fixed"].delay_s])
    for delay in delays:
        line = replace(ideal, delay_s=delay)
        line_l = line.line_ohm * delay
        coil = replace(ideal, series_h=line_l)
        length_sweep.append(dict(delay_s=delay, line_l_h=line_l, line_c_f=delay/line.line_ohm,
                                 cpw_peak_hz=line.fundamental_hz(0),
                                 coil_peak_hz=coil.fundamental_hz(0),
                                 cpw_at_low_qubit_hz=line.fundamental_hz(uf[-1]),
                                 coil_at_low_qubit_hz=coil.fundamental_hz(uf[-1])))

    for name, rows in (("cases", metrics), ("tracking", trajectories), ("junction_regime", regimes),
                       ("spectra", spectra), ("length_sweep", length_sweep)):
        write_csv(out / (name + ".csv"), rows)
    figures(out, trajectories, spectra, length_sweep, regimes)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Destination for this comparison")
    run(parser.parse_args().out)
