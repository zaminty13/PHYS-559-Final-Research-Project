"""Check the transmon spectrum, compare LC tracking with Yan, then add the CPW."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from filters.common import (
    CANDIDATE_BAND_HZ, MIN_READOUT_POWER, MISMATCH_HZ, READOUT_BAND_HZ, READOUT_HZ, Z0,
)
from filters.cpw import designs, junction_regime, reference_design
from filters.reporting import column_rows, write_csv
from filters.yan import adapted_design, build_network as lines
from models.transmon import calibrate
from .plotting import cpw_figures, lc_figures
from .tracking import HIGH, LOW, Study, attenuation, rms_error, trials

READOUT_LOW, READOUT_HIGH = READOUT_BAND_HZ


def transmon_study(out):
    """Check the quartic estimate and the charge cutoff."""
    q=calibrate()
    edge=q.inverse(LOW)
    records=[]
    for u in np.unique(np.r_[np.linspace(0,.499,301),edge]):
        a,b,c,s=q.spectrum(float(u))
        f=b-a
        ej_hz = q.josephson(u)[0]
        approximate = q.approximate(u)
        records.append(dict(uq=u,ej_over_h_hz=ej_hz,ej_ec=ej_hz/q.ec,
                            e0_over_h_hz=a,e1_over_h_hz=b,e2_over_h_hz=c,f01_hz=f,
                            f12_hz=c-b,alpha_hz=(c-b)-f,slope_hz_per_u=s,
                            approx_hz=approximate,approx_minus_exact_hz=approximate-f,
                            in_candidate_branch=bool(u<=edge)))
    write_csv(out/'transmon/spectrum.csv',records)
    ref=replace(q,cutoff=32)
    conv=[]
    grid=np.linspace(0,edge,101)
    baseline = np.array([ref.spectrum(float(x))[:3] for x in grid])
    reference_f01 = np.diff(baseline, axis=1)[:, 0]
    reference_alpha = np.diff(baseline, n=2, axis=1)
    for n in (4,6,8,10,12,16,24):
        case=replace(q,cutoff=n)
        e=np.array([case.spectrum(float(x))[:3] for x in grid])
        conv.append(dict(n_cut=n,reference_cut=32,max_level_error_hz=np.max(abs(e-baseline)),
                         max_f01_error_hz=np.max(abs(np.diff(e, axis=1)[:, 0] - reference_f01)),
                         max_alpha_error_hz=np.max(abs(np.diff(e, n=2, axis=1) - reference_alpha))))
    write_csv(out/'transmon/convergence.csv',conv)
    approx_ej = (HIGH + q.ec)**2 / (8*q.ec)
    write_csv(out/'transmon/calibration.csv',[dict(ec_over_h_hz=q.ec,ej_numerical_hz=q.ej_sum,
              ej_quartic_hz=approx_ej,numerical_peak_quartic_calibration_hz=replace(q,ej_sum=approx_ej).frequency(0.),
              quartic_peak_numerical_calibration_hz=q.approximate(0.),uq_low_frequency=edge)])
    return records


def lc_study(out):
    """Compare the LC and Yan two-ports at fixed biases."""
    records=transmon_study(out)
    summaries,curves,convergence=[],[],[]
    for case in trials():
        study=Study(case)
        coarse,_=study.summarize(257)
        fine,data=study.summarize(1025)
        summaries.append(fine)
        check=dict(case=case.label)
        for key in ('max_abs_error_hz','rms_error_hz','coverage_10mhz','actual_db','imposed_db','additional_db','readout_min'):
            check[key+'_fine_minus_coarse']=0. if coarse[key]==fine[key] else fine[key]-coarse[key]
        convergence.append(check)
        curves.extend(column_rows(data, case=case.label))
    write_csv(out/'tracking/cases.csv',summaries)
    write_csv(out/'tracking/paired_points.csv',curves)
    write_csv(out/'tracking/refinement.csv',convergence)
    design=adapted_design()
    band = np.linspace(*CANDIDATE_BAND_HZ, 1001)
    guard = np.linspace(*READOUT_BAND_HZ, 401)
    benchmark=[]
    for label,evaluate in [('Yan modes',design.build_network),
                           ('Yan lines',lambda f:lines(f,READOUT_HZ,600e6))]:
        rejection=-20*np.log10(abs(evaluate(band).s[:,1,0]))
        floor=min(abs(evaluate(guard).s[:,1,0])**2)
        benchmark.extend(dict(model=label,fq_hz=f,actual_db=a,readout_min=floor) for f,a in zip(band,rejection))
    write_csv(out/'performance/yan.csv',benchmark)
    lc_figures(out, records, summaries, curves, benchmark)


def paired(branch, uq, uf, fq):
    """Keep each bias fixed while probing that circuit."""
    fn = np.array([branch.fundamental_hz(u) for u in uf])
    transmission = np.abs(branch.scattering(fq, uf)[1])**2
    readout_min, _ = branch.band_power(READOUT_LOW, READOUT_HIGH, uf)
    _, imposed = branch.band_power(fn - MISMATCH_HZ, fn + MISMATCH_HZ, uf)
    _, additional = branch.band_power(fq - MISMATCH_HZ, fq + MISMATCH_HZ, uf)
    return dict(uq=uq, uf=uf, fq_hz=fq, notch_hz=fn, delta_hz=fn-fq,
                lj_h=branch.junction_h(uf), actual_power=transmission,
                readout_7ghz_power=np.abs(branch.scattering(READOUT_HZ, uf)[1])**2,
                min_readout_power=readout_min, imposed_worst_power=imposed,
                additional_worst_power=additional)


def summary(data):
    """Weight RMS by qubit frequency. Extrema use sampled biases."""
    fq, delta = data["fq_hz"], data["delta_hz"]
    max_index = np.argmax(np.abs(delta))
    return dict(
        min_notch_hz=min(data["notch_hz"]), max_notch_hz=max(data["notch_hz"]),
        max_abs_error_hz=abs(delta[max_index]), fq_at_max_error_hz=fq[max_index],
        rms_error_hz=rms_error(fq, delta),
        worst_actual_db=attenuation(max(data["actual_power"])),
        fq_at_worst_actual_hz=fq[np.argmax(data["actual_power"])],
        min_readout_power=min(data["min_readout_power"]),
        fq_at_worst_readout_hz=fq[np.argmin(data["min_readout_power"])],
        worst_imposed_db=attenuation(max(data["imposed_worst_power"])),
        worst_additional_db=attenuation(max(data["additional_worst_power"])),
    )


def cpw_study(out):
    ideal, actuator, peak = reference_design()
    qubit = calibrate(peak=HIGH)
    uq = np.linspace(0, qubit.inverse(LOW), 1025)
    uf = actuator.filter_flux(uq)
    fq = np.array([qubit.frequency(u) for u in uq])
    study = designs(ideal, peak, uf[-1])

    metrics, trajectories, regimes, spectra = [], [], [], []
    for label, branch in study.items():
        data = paired(branch, uq, uf, fq)
        trajectories.extend(column_rows(data, case=label))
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
        gain = abs(branch.junction_current_per_volt(READOUT_HZ, uf))
        for bias, flux, qubit_hz, lj, amps_per_volt in zip(uq, uf, fq, data["lj_h"], gain, strict=True):
            regime = junction_regime(lj, probe_hz=READOUT_HIGH, parallel_f=branch.parallel_f or None)
            # Convert rms incident voltage to peak junction current.
            peak_amps = 0.1 * regime["effective_critical_current_a"]
            regimes.append(dict(case=label, uq=bias, uf=flux, fq_hz=qubit_hz, lj_h=lj,
                                probe_hz=READOUT_HIGH, drive_hz=READOUT_HZ, gain_a_per_v=amps_per_volt,
                                incident_w_at_0p1_ic_peak=(peak_amps/amps_per_volt)**2/(2*Z0),
                                **regime))
        for index in (0, len(fq)-1):
            # The grid can miss the exact zero and the qubit frequency.
            probes = np.unique(np.r_[np.linspace(3.3e9, 7.6e9, 861), fq[index], data["notch_hz"][index]])
            s11, s21 = branch.scattering(probes, uf[index])
            spectrum = dict(fq_hz=np.full_like(probes, fq[index]),
                            uf=np.full_like(probes, uf[index]), probe_hz=probes,
                            s11_real=s11.real, s11_imag=s11.imag, s21_real=s21.real,
                            s21_imag=s21.imag, power=abs(s21)**2)
            spectra.extend(column_rows(spectrum, case=label))

    length_sweep = []
    # Sweep out to a quarter wavelength at the original peak.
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
    cpw_figures(out, trajectories, spectra, length_sweep, regimes)


def run(out):
    out = Path(out)
    lc_study(out / "shared_control")
    cpw_study(out / "squid_terminated_cpw")
