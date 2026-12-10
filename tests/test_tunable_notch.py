"""Checks of the SQUID tuning law and the connected tunable-notch response."""

import numpy as np
import pytest

from filters.common import C, Z0, inductance
from filters.fixed_notch.model import NOTCH_HZ, analytical, half_power_edges
from filters.tunable_notch.model import (
    NOTCH_TOL_HZ, build_network, mismatch_attenuation, network_features,
)
from filters.tunable_notch.squid import (
    IC0, MISMATCH_HZ, PHI0, REACHABILITY_TOL_HZ, READOUT_HZ, U_MAX,
    effective_critical_current, flux_for_target, notch_frequency, squid_inductance,
)


S_ATOL = 2e-12  # Preserve the original absolute complex S and power tolerances.


def test_tuning_laws_over_the_allowed_branch():
    """Check that increasing flux raises the inductance and lowers the notch."""
    flux = np.linspace(0, U_MAX, 101)
    expected_current = 2 * IC0 * np.cos(np.pi * flux)
    np.testing.assert_allclose(effective_critical_current(flux), expected_current, rtol=1e-14, atol=0)
    coil = squid_inductance(flux)
    freq = notch_frequency(flux)
    np.testing.assert_allclose(coil, PHI0 / (2 * np.pi * expected_current), rtol=1e-14, atol=0)
    np.testing.assert_allclose(freq, 1 / (2 * np.pi * np.sqrt(coil * C)), rtol=1e-14, atol=0)
    np.testing.assert_allclose(freq, NOTCH_HZ * np.sqrt(np.cos(np.pi * flux)), rtol=1e-14, atol=0)
    assert np.all(np.diff(coil) > 0)
    assert np.all(np.diff(freq) < 0)


def test_inverse_and_reachability():
    """Recover known biases and reject targets outside the selected tuning range."""
    assert U_MAX == 0.45
    assert flux_for_target(5e9) == 0
    assert flux_for_target(4.5e9) == pytest.approx(0.1995, rel=0, abs=5e-5)
    for flux in (0.03, 0.2, 0.4, U_MAX):
        target = NOTCH_HZ * np.sqrt(np.cos(np.pi * flux))
        assert flux_for_target(target) == pytest.approx(flux, abs=2e-14, rel=0)
    assert flux_for_target(5.5e9) is None
    assert flux_for_target(notch_frequency(U_MAX) - 1) is None


def test_reachability_tolerance_at_endpoints():
    """Allow sub-millihertz endpoint roundoff while rejecting larger excursions."""
    assert REACHABILITY_TOL_HZ == 1e-3
    minimum_hz = notch_frequency(U_MAX)
    for endpoint_hz, endpoint_flux, outward in ((minimum_hz, U_MAX, -1), (NOTCH_HZ, 0, 1)):
        nearby_hz = endpoint_hz + outward * REACHABILITY_TOL_HZ / 2
        beyond_hz = endpoint_hz + outward * REACHABILITY_TOL_HZ * 2
        assert flux_for_target(nearby_hz) == endpoint_flux
        assert flux_for_target(beyond_hz) is None


def test_invalid_target_frequencies():
    """Reject nonfinite targets explicitly and report finite unreachable targets."""
    for target in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            flux_for_target(target)
    for target in (-1e9, 0, 1e9, 5.5e9):
        assert flux_for_target(target) is None


@pytest.mark.parametrize("model", [effective_critical_current, squid_inductance, notch_frequency])
def test_excluded_flux_raises(model):
    """Reject excluded, singular, and nonfinite fluxes without clipping inductance."""
    for invalid in (-0.01, np.nextafter(U_MAX, 0.5), 0.5, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            model(invalid)
    with pytest.raises(ValueError):
        model([0.0, 0.2, 0.49])


@pytest.mark.parametrize("flux", [0.13, U_MAX])
def test_complex_scattering_and_power_at_bias(flux):
    """Check all four S-parameters and power conservation for any incident waves."""
    coil = squid_inductance(flux)
    freq = np.unique(np.r_[np.linspace(1e9, 9e9, 401), notch_frequency(flux), READOUT_HZ])
    s = build_network(freq, flux).s
    s11, s21 = analytical(freq, coil)
    for reflection in (s[:, 0, 0], s[:, 1, 1]):
        np.testing.assert_allclose(reflection, s11, atol=S_ATOL, rtol=0)
    for transmission in (s[:, 1, 0], s[:, 0, 1]):
        np.testing.assert_allclose(transmission, s21, atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], atol=S_ATOL, rtol=0)
    # For a unit incident wave at either port, the outgoing powers sum to one.
    np.testing.assert_allclose(np.sum(abs(s) ** 2, axis=1), 1, atol=S_ATOL, rtol=0)
    assert np.max(np.linalg.svd(s, compute_uv=False)) <= 1 + S_ATOL
    # Unitarity also checks coherent excitation from both ports at once.
    adjoint = np.swapaxes(s.conj(), 1, 2)
    identity = np.broadcast_to(np.eye(2), s.shape)
    np.testing.assert_allclose(adjoint @ s, identity, atol=S_ATOL, rtol=0)


@pytest.mark.parametrize("flux", [0.13, U_MAX])
def test_network_approaches_resonance_from_both_sides(flux):
    """Approach the ideal reflecting short from frequencies above and below it."""
    center_hz = notch_frequency(flux)
    ideal_limit = -np.eye(2)
    offsets_hz = np.array([-1e6, -1e4, -100, 0, 100, 1e4, 1e6])
    response = build_network(center_hz + offsets_hz, flux).s
    np.testing.assert_allclose(response[3], ideal_limit, atol=S_ATOL, rtol=0)
    error = np.max(abs(response - ideal_limit), axis=(1, 2))
    for side in (error[:3], error[4:][::-1]):
        assert np.all(side[1:] < side[:-1] / 50)
        assert side[-1] < 1e-6


@pytest.mark.parametrize("flux", [0.0, 0.2, U_MAX])
def test_network_notch_and_crossing_convergence(flux):
    """Refine both half-power crossings and compare their width with the exact law."""
    coil = squid_inductance(flux)
    exact_edges = half_power_edges(coil)
    exact_width = Z0 / (4 * np.pi * coil)
    if flux == 0:
        assert exact_width / 1e9 == pytest.approx(3.927, abs=0.0005, rel=0)
    errors = []
    for points in (129, 513, 8193):
        notch, low, high = network_features(coil, points=points)
        assert abs(notch - notch_frequency(flux)) <= NOTCH_TOL_HZ
        assert low < notch < high
        errors.append(np.abs(np.array([low, high]) - exact_edges))
    assert np.all(np.diff(errors, axis=0) < 0)
    # The final diagnostic grid is ~1 MHz apart. Interpolation resolves edges to 1 kHz.
    assert np.max(errors[-1]) < 1e3
    assert abs(high - low - exact_width) < 1e3


@pytest.mark.parametrize("flux", [0.13, U_MAX])
def test_notch_search_refinement(flux):
    """Check that a tighter network-only search approaches the predicted notch."""
    coil = squid_inductance(flux)
    expected_hz = notch_frequency(flux)
    errors = []
    for tolerance_hz in (1e5, 1e3, NOTCH_TOL_HZ):
        measured_hz, _, _ = network_features(coil, notch_tol_hz=tolerance_hz)
        error_hz = abs(measured_hz - expected_hz)
        assert error_hz <= tolerance_hz
        errors.append(error_hz)
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] <= 1.0


@pytest.mark.parametrize("target", [4.5e9, 4.75e9, 5e9])
def test_ten_mhz_mismatch_holds_flux_fixed(target):
    """Evaluate both mismatch signs with the inductance set at the target frequency."""
    assert MISMATCH_HZ == 10e6
    coil = squid_inductance(flux_for_target(target))
    attenuation = mismatch_attenuation(coil, target)
    # Use one inductance at both probes. Their small asymmetry checks the offset signs.
    probes = np.array([target - 10e6, target + 10e6])
    _, s21 = analytical(probes, inductance(target))
    np.testing.assert_allclose(attenuation, -20 * np.log10(abs(s21)), atol=1e-8, rtol=0)
