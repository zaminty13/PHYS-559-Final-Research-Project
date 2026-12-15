"""Charge and phase spectra, dispersive shifts and independent diagonalization."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import mathieu_a, mathieu_b

from connected_system.circuit import Circuit
from models.transmon import Transmon, calibrate, State, charge_chi_hz, chi_hz, dressed_chi_hz, state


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
    """Check the ng=0 spectrum against even and odd Mathieu solutions."""
    q=calibrate()
    z=-q.josephson(flux)[0]/(2*q.ec)
    reference=q.ec*np.sort([mathieu_a(0,z),mathieu_a(2,z),mathieu_b(2,z)])
    observed=np.array(q.spectrum(flux)[:3])
    np.testing.assert_allclose(observed,reference,rtol=0,atol=.002)
    assert np.all(np.diff(observed)>0)
    assert q.frequency(flux)==pytest.approx(np.diff(reference)[0],abs=.002)
    assert np.diff(observed,n=2)[0]==pytest.approx(np.diff(reference,n=2)[0],abs=.004)


def test_charge_cutoff_refinement():
    """Check the charge cutoff away from integer ng."""
    q=Transmon(ng=.31,d=.15)
    for u in [0,.16,.27,.45]:
        ref=replace(q,cutoff=26).frequency(u)
        assert abs(q.frequency(u)-ref)<.002
        assert abs(replace(q,cutoff=4).frequency(u)-ref)>1e3


@pytest.mark.parametrize('d',[0.,.15,-.3])
def test_phasors_periodicity_and_sensitivity(d):
    """Check the phasor sum and compare slopes with finite differences."""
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
    with pytest.raises(ValueError):
        Transmon(**kwargs)


def test_charge_basis_against_existing_spectrum_and_larger_cutoff():
    q = calibrate(d=.15, ng=.2)
    u = np.array([[0., .1], [.2, .3]])
    s = state(q, u)
    ref = state(replace(q, cutoff=24, ng=q.ng + 1), u)
    for idx in np.ndindex(u.shape):
        e0, e1, e2, _ = q.spectrum(u[idx])
        np.testing.assert_allclose(s.levels_hz[idx][:3], [0, e1-e0, e2-e0], atol=.002)
    np.testing.assert_allclose(s.n01, ref.n01, rtol=1e-12)
    np.testing.assert_allclose(s.charge, s.charge.swapaxes(-2, -1), atol=1e-12)
    assert np.all(s.alpha_hz < 0)


def test_reference_coupling_and_ordinary_frequency_conventions():
    q = calibrate()
    u = q.inverse(5e9)
    n = state(q, u).n01
    np.testing.assert_allclose(Circuit.from_targets(n).g_hz(n, np.array([7e9, 7e9/4])), [100e6, 50e6])
    assert chi_hz(5_000_000_000, -250_000_000, 7_000_000_000, 100_000_000) == pytest.approx(-1e7 / 18)
    assert np.isnan(chi_hz(7e9, -250e6, 7e9, 1e8))
    assert chi_hz(5e9, 0., 7e9, 1e8) == 0.


def test_multilevel_matches_direct_transition_sum_and_weak_dressing():
    # Independent g/e shifts for a weakly anharmonic ladder with n12=sqrt(2)*n01.
    fq, fr, alpha, g = 5e9, 7e9, -250e6, 5e6
    n = np.diag([1., np.sqrt(2)], 1)
    s = State(np.array([0, fq, 2*fq + alpha]), n + n.T)
    inverse = lambda t: 1/(t - fr) + 1/(t + fr)
    expected = g**2 * (inverse(fq) - inverse(fq + alpha))
    assert charge_chi_hz(s, fr, g) == pytest.approx(expected)
    assert dressed_chi_hz(s, fr, g) == pytest.approx(expected, rel=0.0001)
    assert np.isnan(charge_chi_hz(s, fq, g))
    assert charge_chi_hz(s, fq, 0) == dressed_chi_hz(s, fq, 0) == 0.


def test_readout_dressing_basis_convergence_across_operating_band():
    q = calibrate()
    u = [q.inverse(f) for f in [4.5e9, 5e9, 5.5e9]]
    nref = state(q, u[1]).n01
    dressed = []
    for levels, photons in [(5, 4), (9, 6), (11, 7)]:
        s = state(q, u, levels)
        g = Circuit.from_targets(nref).g_hz(s.n01)
        dressed.append(dressed_chi_hz(s, 7e9, g, photons=photons))
        np.testing.assert_allclose(dressed[-1], charge_chi_hz(s, 7e9, g), rtol=.017)
    np.testing.assert_allclose(dressed[0], dressed[2], atol=150., rtol=0.)
    np.testing.assert_allclose(dressed[1], dressed[2], atol=.1, rtol=0.)
    assert np.all(np.diff(dressed[2]) < 0.)
