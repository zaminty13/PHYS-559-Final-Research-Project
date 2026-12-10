"""Check the one-current trajectory, interval measures and port observables."""
import hashlib,json
from pathlib import Path
import numpy as np
import pytest
from filters.fixed_notch.model import build_network
from filters.tunable_notch.squid import PHI0,notch_frequency
from filters.common import inductance
from shared_control.actuator import FluxMap,physical_fluxes
from shared_control.performance import metrics,notch,attenuation
from shared_control.tracking import Trial,Study,trials


def test_eliminating_one_physical_current():
    """Signed mutuals and both offsets produce the same flux pair after current elimination."""
    current=np.array([-.2,0,.3])*1e-3
    params=(2e-12,-1.6e-12,.12*PHI0,-.03*PHI0)
    q,f=physical_fluxes(current,*params)
    m=FluxMap.from_physical(*params)
    assert m.ratio==pytest.approx(-.8)
    assert m.offset==pytest.approx(.066)
    np.testing.assert_allclose(f/PHI0,m.filter_flux(q/PHI0))
    np.testing.assert_allclose(np.diff(q),params[0]*np.diff(current),atol=0)
    with pytest.raises(ValueError): FluxMap.from_physical(0,1)


def test_original_and_redesigned_notch_limits():
    """Recover the original curve and check the asymmetric generalization by current addition."""
    u=np.linspace(0,.45,31)
    np.testing.assert_allclose(notch(u,5e9),notch_frequency(u),rtol=3e-16)
    # Equal junctions have the strongest tuning at fixed total current.
    assert np.all(notch(u[1:],5.5e9,.2)>notch(u[1:],5.5e9))
    with pytest.raises(ValueError): notch(.46,5e9)


def test_single_bias_port_performance_vs_wired_network():
    """Compare actual, readout, imposed and additional probes with explicit circuit connections."""
    c=150e-15
    for fn,fq in [(4.5e9,4.508e9),(5.5e9,5.495e9),(7e9,7.01e9)]:
        calculated=metrics(fq,fn,c)
        band=np.linspace(6.9e9,7.1e9,201)
        def measured(f):
            """Keep the component values fixed for all probe frequencies."""
            return abs(build_network(np.asarray(f),inductance(fn,c),c).s[:,1,0])**2
        assert float(calculated['actual_power'][0])==pytest.approx(measured([fq])[0],abs=1e-12)
        assert calculated['readout_min_power'][0]==pytest.approx(min(measured(band)),abs=2e-12)
        assert calculated['readout7_power'][0]==pytest.approx(measured([7e9])[0],abs=2e-12)
        for column,center in [('imposed_power',fn),('additional_power',fq)]:
            assert calculated[column][0]==pytest.approx(max(measured([center-1e7,center+1e7])),abs=2e-12)


def test_frequency_weighted_statistics_and_thresholds():
    """Compare refined coverage and integrated RMS with a uniform-qubit-frequency quadrature."""
    study=Study(Trial('equal',1e-12,5.5e9))
    row,_=study.summarize(257)
    # Invert on a uniform frequency grid instead of weighting a flux grid.
    f=np.linspace(4.5e9,5.5e9,501)
    us=np.array([study.q.inverse(x) for x in f])
    errors=5.5e9*np.sqrt(np.cos(np.pi*us))-f
    assert row['rms_error_hz']==pytest.approx(np.sqrt(np.trapezoid(errors**2,f)/1e9),abs=500)
    for tol in [1,5,10,20,50]:
        assert abs(np.mean(abs(errors)<=tol*1e6)-row[f'coverage_{tol}mhz'])<=.003
    assert row['max_abs_error_hz']==pytest.approx(max(abs(errors)),abs=.01)


def test_partial_and_unreachable_branches():
    """A clipped trajectory or independently unreachable target cannot pass the full-band screen."""
    cases=[Trial('clipped',150e-15,5.5e9,3.),Trial('ind',150e-15,5e9,independent=True)]
    for case in cases:
        row,_=Study(case).summarize(65)
        assert not row['full_qubit_band'] and not row['both']
        assert row['coverage_50mhz']<1
    with pytest.raises(ValueError): Study(Trial('outside',1e-12,5e9,0.,.5))


def test_slope_matching_and_refined_extrema():
    """Test the local anchor and compare worst performance with a separate dense scan."""
    study=Study(next(c for c in trials() if c.label=='E-local5'))
    u=study.q.inverse(5e9)
    assert abs(study.scalar(u,'delta_hz'))<.01
    assert abs(study.scalar(u,'slope_difference_hz_per_u'))<1
    row,_=study.summarize(65)
    fine=study.points(np.linspace(*study.bounds,3001))
    assert row['max_abs_error_hz']==pytest.approx(max(fine['abs_error_hz']),abs=2)
    assert row['actual_db']==pytest.approx(float(attenuation(max(fine['actual_power']))),abs=2e-5)
    assert row['max_abs_error_hz']>1e5


def test_independent_reference_and_analytical_design_bound():
    """Isolate the ideal matched zero and check finite rejection at the worst low-side probe."""
    row,_=Study(Trial('ind',150e-15,5.5e9,independent=True)).summarize(65)
    assert row['max_abs_error_hz']==0 and np.isposinf(row['actual_db'])
    assert row['imposed_db']==pytest.approx(27.55009737,abs=1e-7)
    assert row['additional_db']==row['imposed_db']
    assert row['readout_min']==pytest.approx(.9257074083,abs=1e-10)


def test_archive_of_earlier_results():
    """Validate every pre-4A result against its hash taken before implementation."""
    root=Path(__file__).resolve().parents[1]
    manifest=json.loads((root/'docs/milestone_4abc_baseline.json').read_text())
    saved={k:v for k,v in manifest.items() if k.startswith('results/')}
    assert len(saved)==68
    for name,(_,digest) in saved.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
