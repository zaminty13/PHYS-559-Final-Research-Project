"""Check both LC topologies, SQUID tuning, and the held vs retuned data."""
import numpy as np
import pytest
from scipy.constants import e, h

from comparisons.lc import operating_point, target_sweep
from filters.common import C, MISMATCH_HZ, PHI0, READOUT_HZ, Z0, inductance
from filters.lc import (
    BANDPASS_HZ, BANDPASS_L, FIXED_L, IC0, NOTCH_HZ, NOTCH_TOL_HZ,
    REACHABILITY_TOL_HZ, U_MAX, effective_critical_current, flux_for_target,
    mismatch_attenuation, network_features, notch_frequency, series_analytical,
    series_edges, series_network, shunt_analytical, shunt_edges, shunt_network,
    squid_inductance, tunable_network,
)


S_ATOL = 2e-12  # Absolute error works at a transmission zero.


@pytest.fixture(params=[
    (shunt_network, shunt_analytical, shunt_edges, FIXED_L, NOTCH_HZ),
    (series_network, series_analytical, series_edges, BANDPASS_L, BANDPASS_HZ),
], ids=["notch", "bandpass"])
def model(request):
    return request.param


def test_design_and_off_resonance_checkpoints(model):
    build, _, _, coil, center = model
    assert Z0 == 50.0 and C == 1e-12
    if build is shunt_network:
        probe, coil_nh, expected_db = 7e9, 1.0132, -3.640
        assert center == 5e9
    else:
        probe, coil_nh, expected_db = 5e9, .5169, -.104
        assert center == 7e9
    assert 1 / (2*np.pi*np.sqrt(coil*C)) == pytest.approx(center, rel=3e-15)
    assert coil*1e9 == pytest.approx(coil_nh, abs=5e-5, rel=0)
    s21 = build([probe]).s[0, 1, 0]
    assert 20*np.log10(abs(s21)) == pytest.approx(expected_db, abs=5e-4, rel=0)


def test_complex_response_and_power(model):
    build, formula, _, _, _ = model
    freq = np.linspace(3e9, 9e9, 301)
    network = build(freq)
    s = network.s
    s11, s21 = formula(freq)
    np.testing.assert_array_equal(network.f, freq)
    np.testing.assert_allclose(network.z0, Z0, atol=0, rtol=0)
    np.testing.assert_allclose(s[:, 0, 0], s11, atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(s[:, 1, 1], s11, atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(s[:, 1, 0], s21, atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], atol=S_ATOL, rtol=0)
    outgoing = abs(s[:, 0, 0]) ** 2 + abs(s[:, 1, 0]) ** 2
    np.testing.assert_allclose(outgoing, 1, atol=S_ATOL, rtol=0)
    assert np.max(np.linalg.svd(s, compute_uv=False)) <= 1 + S_ATOL


def test_abcd_against_branch_impedance(model):
    """The ABCD off-diagonal is either Z or 1/Z."""
    build, _, _, coil, _ = model
    freq = np.array([3e9, 4.5e9, 6e9, 7.5e9, 9e9])
    omega = 2 * np.pi * freq
    z = 1j * omega * coil + 1 / (1j * omega * C)
    expected = np.tile(np.eye(2, dtype=complex), (len(freq), 1, 1))
    if build is shunt_network:
        expected[:, 1, 0] = 1/z
    else:
        expected[:, 0, 1] = z
    np.testing.assert_allclose(build(freq).a, expected, atol=2e-12, rtol=2e-12)


def test_resonance_and_two_sided_limit(model):
    build, formula, _, _, center = model
    expected = [-1, 0] if build is shunt_network else [0, 1]
    offsets_hz = np.array([-100e6, -10e6, -1e6, 0, 1e6, 10e6, 100e6])
    s = build(center + offsets_hz).s[:, :, 0]
    np.testing.assert_allclose(s[3], expected, atol=S_ATOL, rtol=0)
    s11, s21 = formula([center])
    np.testing.assert_array_equal([s11[0], s21[0]], expected)
    error = np.max(np.abs(s - expected), axis=1)
    for side in (error[:3], error[4:][::-1]):
        assert np.all(side[1:] < side[:-1] / 5)
        assert side[-1] < 1e-3


def test_half_power_interval_and_grid_convergence(model):
    build, _, edges, _, _ = model
    low, high = edges()
    probes = [low / 2, low, np.sqrt(low * high), high, high * 2]
    power = abs(build(probes).s[:, 1, 0]) ** 2
    np.testing.assert_allclose(power[[1, 3]], 0.5, atol=S_ATOL, rtol=0)
    if build is shunt_network:
        assert power[2] < .5 < min(power[0], power[4])
    else:
        assert max(power[0], power[4]) < .5 < power[2]
    errors = []
    for points in (49, 193, 769):
        freq = np.linspace(0.5e9, 40e9, points)
        delta = abs(build(freq).s[:, 1, 0]) ** 2 - 0.5
        left = np.flatnonzero(np.diff(np.signbit(delta)))
        assert left.size == 2
        slope = np.diff(delta)[left] / np.diff(freq)[left]
        estimates = freq[left] - delta[left] / slope
        errors.append(abs(estimates - [low, high]))
    assert np.all(np.diff(errors, axis=0) < 0)
    assert np.max(errors[-1]) < 2e5  # 0.20 MHz after linear interpolation.


def test_lumped_models_validate_physical_inputs_at_both_entry_points(model):
    build, formula, _, _, _ = model
    for calculate in (formula, build):
        for frequency, kwargs in [(0, {}), (5e9, {"z0": 0}), (5e9, {"inductance_h": -1e-9}),
                                  (5e9, {"capacitance": float("nan")})]:
            with pytest.raises(ValueError, match="positive"):
                calculate(frequency, **kwargs)


def test_zero_flux_reference():
    assert PHI0 == pytest.approx(h / (2 * e), rel=1e-14, abs=0)
    assert IC0 * 1e9 == pytest.approx(162.4, abs=0.05, rel=0)  # nA per junction
    baseline_l = inductance(NOTCH_HZ)
    np.testing.assert_allclose([FIXED_L, squid_inductance(0)], baseline_l, rtol=2e-15, atol=0)
    assert effective_critical_current(0) == pytest.approx(2 * IC0, rel=2e-15, abs=0)
    assert notch_frequency(0) == pytest.approx(5e9, rel=2e-15, abs=0)
    freq = np.linspace(3e9, 9e9, 601)
    baseline = shunt_network(freq, baseline_l)
    at_zero = tunable_network(freq, 0)
    np.testing.assert_allclose(at_zero.s, baseline.s, atol=S_ATOL, rtol=0)


def test_tuning_laws_over_the_allowed_branch():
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
    assert U_MAX == 0.45
    assert flux_for_target(5e9) == 0
    assert flux_for_target(4.5e9) == pytest.approx(0.1995, rel=0, abs=5e-5)
    for flux in (0.03, 0.2, 0.4, U_MAX):
        target = NOTCH_HZ * np.sqrt(np.cos(np.pi * flux))
        assert flux_for_target(target) == pytest.approx(flux, abs=2e-14, rel=0)
    assert flux_for_target(5.5e9) is None
    assert flux_for_target(notch_frequency(U_MAX) - 1) is None


def test_reachability_tolerance_at_endpoints():
    """Allow sub-millihertz roundoff at the endpoints."""
    assert REACHABILITY_TOL_HZ == 1e-3
    minimum_hz = notch_frequency(U_MAX)
    for endpoint_hz, endpoint_flux, outward in ((minimum_hz, U_MAX, -1), (NOTCH_HZ, 0, 1)):
        nearby_hz = endpoint_hz + outward * REACHABILITY_TOL_HZ / 2
        beyond_hz = endpoint_hz + outward * REACHABILITY_TOL_HZ * 2
        assert flux_for_target(nearby_hz) == endpoint_flux
        assert flux_for_target(beyond_hz) is None


def test_invalid_target_frequencies():
    for target in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            flux_for_target(target)
    for target in (-1e9, 0, 1e9, 5.5e9):
        assert flux_for_target(target) is None


@pytest.mark.parametrize("model", [effective_critical_current, squid_inductance, notch_frequency])
def test_excluded_flux_raises(model):
    for invalid in (-0.01, np.nextafter(U_MAX, 0.5), 0.5, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            model(invalid)
    with pytest.raises(ValueError):
        model([0.0, 0.2, 0.49])


@pytest.mark.parametrize("flux", [0.13, U_MAX])
def test_complex_scattering_and_power_at_bias(flux):
    coil = squid_inductance(flux)
    freq = np.unique(np.r_[np.linspace(1e9, 9e9, 401), notch_frequency(flux), READOUT_HZ])
    s = tunable_network(freq, flux).s
    s11, s21 = shunt_analytical(freq, coil)
    for reflection in (s[:, 0, 0], s[:, 1, 1]):
        np.testing.assert_allclose(reflection, s11, atol=S_ATOL, rtol=0)
    for transmission in (s[:, 1, 0], s[:, 0, 1]):
        np.testing.assert_allclose(transmission, s21, atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(np.sum(abs(s) ** 2, axis=1), 1, atol=S_ATOL, rtol=0)
    assert np.max(np.linalg.svd(s, compute_uv=False)) <= 1 + S_ATOL
    # Unitarity also checks coherent excitation from both ports at once.
    adjoint = np.swapaxes(s.conj(), 1, 2)
    identity = np.broadcast_to(np.eye(2), s.shape)
    np.testing.assert_allclose(adjoint @ s, identity, atol=S_ATOL, rtol=0)


@pytest.mark.parametrize("flux", [0.13, U_MAX])
def test_network_approaches_resonance_from_both_sides(flux):
    center_hz = notch_frequency(flux)
    ideal_limit = -np.eye(2)
    offsets_hz = np.array([-1e6, -1e4, -100, 0, 100, 1e4, 1e6])
    response = tunable_network(center_hz + offsets_hz, flux).s
    np.testing.assert_allclose(response[3], ideal_limit, atol=S_ATOL, rtol=0)
    error = np.max(abs(response - ideal_limit), axis=(1, 2))
    for side in (error[:3], error[4:][::-1]):
        assert np.all(side[1:] < side[:-1] / 50)
        assert side[-1] < 1e-6


@pytest.mark.parametrize("flux", [0.0, 0.2, U_MAX])
def test_network_notch_and_crossing_convergence(flux):
    coil = squid_inductance(flux)
    exact_edges = shunt_edges(coil)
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
    assert MISMATCH_HZ == 10e6
    coil = squid_inductance(flux_for_target(target))
    attenuation = mismatch_attenuation(coil, target)
    # The small asymmetry checks the offset signs.
    probes = np.array([target - 10e6, target + 10e6])
    _, s21 = shunt_analytical(probes, inductance(target))
    np.testing.assert_allclose(attenuation, -20 * np.log10(abs(s21)), atol=1e-8, rtol=0)


def test_reported_target_sweep_keeps_unreachable_results_undefined():
    tuned, reference, unreachable = target_sweep([4.5e9, 5e9, 5.5e9])
    assert tuned["reachable"] and reference["reachable"]
    assert tuned["required_flux_phi0"] == pytest.approx(0.1994670477)
    assert reference["required_flux_phi0"] == 0
    assert tuned["retuned_ideal_attenuation_db"] == np.inf
    assert tuned["retuned_network_abs_s21"] < S_ATOL
    np.testing.assert_allclose(
        [tuned["minus_10mhz_attenuation_db"], tuned["plus_10mhz_attenuation_db"]],
        [44.02080315, 44.04010442], atol=1e-8, rtol=0,
    )
    assert not unreachable["reachable"]
    for field in ("required_flux_phi0", "retuned_notch_hz", "target_minus_notch_hz",
                  "retuned_ideal_attenuation_db", "retuned_network_abs_s21",
                  "minus_10mhz_attenuation_db", "plus_10mhz_attenuation_db"):
        assert unreachable[field] is None
    assert np.isfinite(unreachable["fixed_attenuation_db"])
    assert unreachable["zero_flux_attenuation_db"] == pytest.approx(unreachable["fixed_attenuation_db"])


def test_target_sweep_records_endpoint_tolerance_detuning():
    nearby_hz = NOTCH_HZ + REACHABILITY_TOL_HZ / 2
    beyond_hz = NOTCH_HZ + 2 * REACHABILITY_TOL_HZ
    nearby, beyond = target_sweep([nearby_hz, beyond_hz])
    assert nearby["reachable"]
    assert nearby["required_flux_phi0"] == 0
    assert nearby["retuned_notch_hz"] == NOTCH_HZ
    assert nearby["target_minus_notch_hz"] == nearby_hz - NOTCH_HZ
    assert 0 < nearby["target_minus_notch_hz"] < REACHABILITY_TOL_HZ
    assert np.isfinite(nearby["retuned_ideal_attenuation_db"])
    _, s21 = shunt_analytical([nearby_hz], FIXED_L)
    assert nearby["retuned_ideal_attenuation_db"] == pytest.approx(-20 * np.log10(abs(s21[0])))
    assert not beyond["reachable"]
    for field in ("required_flux_phi0", "retuned_notch_hz", "target_minus_notch_hz",
                  "retuned_ideal_attenuation_db", "retuned_network_abs_s21"):
        assert beyond[field] is None


@pytest.mark.parametrize("flux", [None, 0.2])
def test_reported_operating_point_distinguishes_ideal_and_numerical_values(flux):
    row = operating_point(flux)
    assert row["ideal_center_abs_s21"] == 0
    assert row["ideal_center_attenuation_db"] == np.inf
    assert 0 <= row["network_abs_s21_at_analytical_center"] < S_ATOL
    if flux is None:
        assert row["filter_type"] == "fixed"
        assert row["inside_flux_interval"] is None
        assert row["normalized_flux_phi0"] is None
        assert row["applied_flux_wb"] is None
    else:
        assert row["filter_type"] == "squid"
        assert row["inside_flux_interval"] is True
        assert row["normalized_flux_phi0"] == flux
        assert row["applied_flux_wb"] == pytest.approx(flux * PHI0, abs=0, rel=1e-14)
