"""Independent charge, phase and asymptotic checks on the tunable transmon."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.special import mathieu_a,mathieu_b
from models.transmon import Transmon,calibrate


def test_quartic_sweep_preserves_scalar_values_and_half_flux_cusp():
    fluxes = np.array([[-.5, -.26, 0.], [.26, .5, 1.]])
    for q in (Transmon(), Transmon(d=.15)):
        ej, derivative = q.josephson(fluxes)
        for index, flux in np.ndenumerate(fluxes):
            np.testing.assert_equal((ej[index], derivative[index]), q.josephson(flux))
            assert q.approximate(fluxes)[index] == q.approximate(flux)
        assert np.isnan(derivative[0, 0]) == (q.d == 0)


def test_charge_limit_and_hermiticity():
    """With the junction quenched the integer charge parabolas give the full spectrum."""
    q=Transmon(ng=.19)
    d,o=q.bands(.5)
    np.testing.assert_array_equal(o,0)
    np.testing.assert_allclose(sorted(d)[:3],q.spectrum(.5)[:3],atol=.001,rtol=0)
    d,o=q.bands(.15)
    mat=np.diag(d)+np.diag(o,1)+np.diag(o,-1)
    np.testing.assert_array_equal(mat,mat.T.conj())
    assert np.count_nonzero(mat[0])==2
    np.testing.assert_allclose(np.linalg.eigvalsh(mat)[:3],q.spectrum(.15)[:3],rtol=0,atol=.001)


@pytest.mark.parametrize('flux',[0.,.26,.43,.49])
def test_mathieu_phase_spectrum(flux):
    """Periodic phase eigenfunctions at ng=0 supply independent even/odd characteristic values."""
    q=calibrate()
    z=-q.josephson(flux)[0]/(2*q.ec)
    reference=q.ec*np.sort([mathieu_a(0,z),mathieu_a(2,z),mathieu_b(2,z)])
    observed=np.array(q.spectrum(flux)[:3])
    np.testing.assert_allclose(observed,reference,rtol=0,atol=.002)
    assert np.all(np.diff(observed)>0)
    assert q.frequency(flux)==pytest.approx(np.diff(reference)[0],abs=.002)
    assert np.diff(observed,n=2)[0]==pytest.approx(np.diff(reference,n=2)[0],abs=.004)


def test_charge_cutoff_refinement():
    """Increase the charge window at fractional offset charge and test stability of gaps."""
    q=Transmon(ng=.31,d=.15)
    for u in [0,.16,.27,.45]:
        ref=replace(q,cutoff=26).frequency(u)
        assert abs(q.frequency(u)-ref)<.002
        assert abs(replace(q,cutoff=4).frequency(u)-ref)>1e3


@pytest.mark.parametrize('d',[0.,.15,-.3])
def test_phasors_periodicity_and_sensitivity(d):
    """Compare SQUID magnitude with a complex sum and eigenvector slopes with central differences."""
    q=Transmon(d=d,ng=.21)
    for u in [.01,.13,.26,.42]:
        phasor=((1+d)*np.exp(1j*np.pi*u)+(1-d)*np.exp(-1j*np.pi*u))/2
        assert q.josephson(u)[0]==pytest.approx(abs(phasor)*q.ej_sum,rel=2e-15)
        for v in [u+1,-u]:
            assert q.frequency(v)==pytest.approx(q.frequency(u),abs=.002)
        step=1e-5
        fd=(q.frequency(u+step)-q.frequency(u-step))/(2*step)
        assert fd==pytest.approx(q.spectrum(u)[3],rel=2e-7,abs=3)
    assert replace(q,ng=q.ng+1).frequency(.2)==pytest.approx(q.frequency(.2),abs=.002)


def test_calibration_inverse_and_charging_correction():
    """Separate the numerical peak calibration from the rounded oscillator design."""
    q=calibrate()
    assert abs(q.frequency(0.)-5.5e9)<.001
    guessed=replace(q,ej_sum=(5.5e9+q.ec)**2/(8*q.ec))
    assert guessed.frequency(0.)<5.49e9
    u=q.inverse(4.5e9)
    assert q.frequency(u)==pytest.approx(4.5e9,abs=.002)
    assert q.inverse(6e9) is None
    assert q.inverse(1e7) is None
    errors=[abs(q.approximate(x)-q.frequency(x)) for x in (0,u,.499)]
    assert 12e6<errors[0]<errors[1]<16e6 and errors[2]>900e6
    higher=replace(q,ej_sum=q.ej_sum*4,cutoff=24)
    assert abs(higher.approximate(0)-higher.frequency(0))<errors[0]


@pytest.mark.parametrize('kwargs',[dict(ec=-1),dict(d=1.1),dict(ng=np.nan),dict(cutoff=1)])
def test_invalid_parameters(kwargs):
    """Reject inputs with undefined energy, charge basis or imbalance."""
    with pytest.raises(ValueError):
        Transmon(**kwargs)
