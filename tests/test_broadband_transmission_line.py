"""Independent circuit and narrowband checks of the published line realization."""

import numpy as np
import pytest

from filters.broadband_bandpass.coupled_mode import FilterDesign
from filters.broadband_bandpass.transmission_line import build_network, electrical_lengths


def test_nominal_electrical_lengths_follow_paper_equations():
    """Check every stub and resonator length against Eqs. (7)–(10)."""
    phi, theta = electrical_lengths()
    factor = np.pi * 500e6 / (2 * 5.7e9)
    x = np.array([np.sqrt(factor/.765), factor/np.sqrt(1.414),
                  factor/np.sqrt(3.414), factor/np.sqrt(1.414), np.sqrt(factor/.765)])
    np.testing.assert_allclose(phi, np.arctan(x/(1-x*x)), rtol=2e-15)
    np.testing.assert_allclose(theta, np.pi-np.arctan(x[:-1])-np.arctan(x[1:]), rtol=2e-15)
    np.testing.assert_allclose(phi, [.47765685,.11691653,.07485022,.11691653,.47765685], atol=5e-9)


def test_connected_scikit_rf_circuit_matches_independent_abcd_cascade():
    """Verify the shunt-short connections using ordinary transmission-line matrices."""
    frequency = np.array([4.5, 5.0, 5.5, 5.7, 6.0, 7.0, 11.4])*1e9
    phi, theta = electrical_lengths()
    expected = []
    for f in frequency:
        total = np.eye(2, dtype=complex)
        for index, angle in enumerate(phi):
            admittance = -1j/(50*np.tan(angle*f/5.7e9))
            total = total @ np.array([[1, 0], [admittance, 1]])
            if index < len(theta):
                t = theta[index]*f/5.7e9
                total = total @ np.array([[np.cos(t), 50j*np.sin(t)],
                                          [1j*np.sin(t)/50, np.cos(t)]])
        a, b, c, d = total.ravel()
        denominator = a + b/50 + c*50 + d
        expected.append([[(a+b/50-c*50-d)/denominator, 2/denominator],
                         [2/denominator, (-a+b/50-c*50+d)/denominator]])
    np.testing.assert_allclose(build_network(frequency).s, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("order,loss", [(2,0),(4,0),(6,0),(6,20)])
def test_line_network_is_lossless_reciprocal_and_has_published_center_response(order, loss):
    """Check the distributed circuit without treating its wideband shape as a mode chain."""
    frequency = np.unique(np.r_[np.linspace(1e9, 20e9, 1001), 6e9])
    network = build_network(frequency, center_hz=6e9, bandwidth_hz=600e6,
                            order=order, insertion_loss_db=loss)
    s = network.s
    np.testing.assert_allclose(s[:,1,0], s[:,0,1], atol=1e-10)
    np.testing.assert_allclose(np.swapaxes(s.conj(),1,2)@s,
                               np.broadcast_to(np.eye(2), s.shape), atol=1e-10)
    assert np.max(np.linalg.svd(s, compute_uv=False)) <= 1+1e-10
    center = build_network([6e9], center_hz=6e9, bandwidth_hz=600e6,
                           order=order, insertion_loss_db=loss).s[0,1,0]
    cm = FilterDesign(order,6e9,600e6,loss).scattering([6e9])[0,1,0]
    assert abs(center)**2 == pytest.approx(abs(cm)**2, abs=1e-11)


def test_complex_mode_and_line_responses_converge_in_narrowband_limit():
    """Align Fourier and port phases before checking the genuine narrowband mapping.

    For this symmetric N=4 realization, the end-stub phase is alpha=atan(Z0J1).
    Conjugation changes the mode model's exp(-iwt) to the RF convention. The
    diagonal port phases below follow the inverter signs and end corrections;
    they are calculated from the design, never fitted to the simulated curves.
    """
    errors = []
    for bandwidth in (500e6,50e6,5e6,.5e6):
        frequency = 5.7e9 + np.linspace(-1,1,401)*bandwidth
        cm = FilterDesign(4,5.7e9,bandwidth).scattering(frequency)
        tl = build_network(frequency, bandwidth_hz=bandwidth).s
        alpha = np.arctan(np.sqrt(np.pi*bandwidth/(2*5.7e9*.765)))
        phases = np.diag([1j*np.exp(-1j*alpha), -1j*np.exp(-1j*alpha)])
        errors.append(np.max(abs(tl - phases @ cm.conj() @ phases)))
    assert np.all(np.diff(errors) < 0)
    assert errors[0] > .1  # A finite 500 MHz design is not exactly the RWA model.
    assert errors[-1] < 2.2e-4
    assert np.all(np.array(errors[1:])/errors[:-1] < .11)


def test_line_response_does_not_depend_on_frequency_grid_center():
    """Make sure electrical length is referenced to f0, not the middle of a sweep."""
    probes = np.array([4.5e9,5.7e9,7e9])
    together = build_network(probes).s
    separately = np.concatenate([build_network([f]).s for f in probes])
    np.testing.assert_allclose(together, separately, atol=1e-14)


def test_line_model_rejects_singular_dc_and_unsupported_stub_branch():
    """Reject settings that the supported electrical-length model cannot represent."""
    with pytest.raises(ValueError):
        build_network([0])
    with pytest.raises(ValueError):
        electrical_lengths(center_hz=1e9, bandwidth_hz=2e9)
