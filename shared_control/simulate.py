"""Reproduce Milestone 4A–4C from the repository root with the existing environment."""
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
from filters.reporting import RESULTS,write_csv
from filters.benchmarks import CANDIDATE_BAND_HZ, READOUT_BAND_HZ
from filters.broadband_bandpass.coupled_mode import adapted_design
from filters.broadband_bandpass.transmission_line import build_network as lines
from models.transmon import calibrate
from .tracking import Study,trials
from .plotting import figures


def rows(columns):
    """Transpose equal-length numerical columns for the project's CSV writer."""
    return [dict(zip(columns,row)) for row in zip(*columns.values(),strict=True)]


def transmon_study(out):
    """Export absolute energies, quartic errors, calibration and finite-basis convergence."""
    q=calibrate()
    edge=q.inverse(4.5e9)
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
    baseline=np.array([ref.spectrum(float(x))[:3] for x in grid])
    for n in (4,6,8,10,12,16,24):
        case=replace(q,cutoff=n)
        e=np.array([case.spectrum(float(x))[:3] for x in grid])
        conv.append(dict(n_cut=n,reference_cut=32,max_level_error_hz=np.max(abs(e-baseline)),
                         max_f01_error_hz=np.max(abs(np.diff(e,axis=1)[:,0]-np.diff(baseline,axis=1)[:,0])),
                         max_alpha_error_hz=np.max(abs(np.diff(e,n=2,axis=1)-np.diff(baseline,n=2,axis=1)))))
    write_csv(out/'transmon/convergence.csv',conv)
    approx_ej=(5.5e9+q.ec)**2/(8*q.ec)
    write_csv(out/'transmon/calibration.csv',[dict(ec_over_h_hz=q.ec,ej_numerical_hz=q.ej_sum,
              ej_quartic_hz=approx_ej,numerical_peak_quartic_calibration_hz=replace(q,ej_sum=approx_ej).frequency(0.),
              quartic_peak_numerical_calibration_hz=q.approximate(0.),uq_low_frequency=edge)])
    return records


def run(out):
    """Evaluate the documented trials on two grids and produce comparable bare-port benchmarks."""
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
        curves.extend(dict(case=case.label,**r) for r in rows(data))
    write_csv(out/'tracking/cases.csv',summaries)
    write_csv(out/'tracking/paired_points.csv',curves)
    write_csv(out/'tracking/refinement.csv',convergence)
    design=adapted_design()
    band = np.linspace(*CANDIDATE_BAND_HZ, 1001)
    guard = np.linspace(*READOUT_BAND_HZ, 401)
    benchmark=[]
    for label,evaluate in [('Yan modes',design.build_network),
                           ('Yan lines',lambda f:lines(f,7e9,600e6))]:
        rejection=-20*np.log10(abs(evaluate(band).s[:,1,0]))
        floor=min(abs(evaluate(guard).s[:,1,0])**2)
        benchmark.extend(dict(model=label,fq_hz=f,actual_db=a,readout_min=floor) for f,a in zip(band,rejection))
    write_csv(out/'performance/yan.csv',benchmark)
    figures(out,records,summaries,curves,benchmark)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=RESULTS/'shared_control')
    run(parser.parse_args().out)
