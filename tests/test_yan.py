"""Yan coupled modes and ideal lines. Allow Table I rounding in the Butterworth check."""

from functools import partial

import numpy as np
import pytest

from comparisons.yan import HELD_FLUX, designs, network_rows, retuned_data
from filters.common import CANDIDATE_BAND_HZ, MIN_READOUT_POWER, READOUT_BAND_HZ, evaluate_requirement
from filters.lc import (
    notch_frequency, series_analytical, series_network,
    shunt_analytical, shunt_network, squid_inductance, tunable_network,
)
from filters.yan import (
    FilterDesign, adapted_design, paper_fourth_order, paper_sixth_order,
    build_network, electrical_lengths,
)


S_ATOL = 5e-12


def test_paper_table_contains_products_not_individual_coefficients():
    expected = {
        0: {
            1: [2.000, 2.000],
            2: [1.414, 2.000, 1.414],
            3: [1.000, 2.000, 2.000, 1.000],
            4: [0.765, 1.414, 3.414, 1.414, 0.765],
            5: [0.618, 1.000, 3.236, 3.236, 1.000, 0.618],
            6: [0.518, 0.732, 2.732, 3.732, 2.732, 0.732, 0.518],
        },
        20: {
            1: [399.0, 1.003],
            2: [563.6, 1.003, 0.708],
            3: [597.5, 2.003, 0.668, 0.500],
            4: [607.6, 2.417, 1.709, 0.415, 0.383],
            5: [615.2, 2.621, 2.344, 1.237, 0.277, 0.309],
            6: [618.3, 2.734, 2.734, 1.868, 0.911, 0.196, 0.259],
        },
    }
    for loss, rows in expected.items():
        for order, products in rows.items():
            actual = FilterDesign(order, 6e9, 600e6, loss).products
            np.testing.assert_array_equal(actual, products)


@pytest.mark.parametrize("loss", [0, 20])
def test_couplings_and_external_rates_use_angular_bandwidth(loss):
    """Check the indices in Eqs. (1)–(3)."""
    design = paper_sixth_order(loss)
    products = (
        np.array([0.518, 0.732, 2.732, 3.732, 2.732, 0.732, 0.518])
        if loss == 0
        else np.array([618.3, 2.734, 2.734, 1.868, 0.911, 0.196, 0.259])
    )
    bandwidth_rad_s = 2 * np.pi * 600e6
    np.testing.assert_allclose(
        design.couplings_rad_s,
        bandwidth_rad_s / (2 * np.sqrt(products[1:-1])),
        rtol=2e-15,
    )
    assert design.kappa_input_rad_s == pytest.approx(bandwidth_rad_s / products[0])
    assert design.kappa_output_rad_s == pytest.approx(bandwidth_rad_s / products[-1])
    if loss == 0:
        assert design.kappa_input_rad_s == design.kappa_output_rad_s
    else:
        assert design.kappa_output_rad_s / design.kappa_input_rad_s > 2000


def test_matrix_has_nearest_neighbor_coupling_and_external_damping_only():
    design = paper_fourth_order()
    omega0 = 2 * np.pi * 5.7e9
    couplings = 2 * np.pi * 500e6 / (2 * np.sqrt([1.414, 3.414, 1.414]))
    expected_h = np.diag(np.full(4, omega0))
    for j, coupling in enumerate(couplings):
        expected_h[j, j + 1] = expected_h[j + 1, j] = coupling
    expected_damping = np.array([2 * np.pi * 500e6 / .765, 0, 0, 2 * np.pi * 500e6 / .765])
    np.testing.assert_allclose(design.hamiltonian_rad_s, expected_h, rtol=2e-15)
    np.testing.assert_allclose(design.damping_rad_s, expected_damping, rtol=2e-15)
    frequencies = np.array([5.4e9, 5.7e9, 6.0e9])
    expected = (
        2 * np.pi * frequencies[:, None, None] * np.eye(4)
        - expected_h
        + .5j * np.diag(expected_damping)
    )
    np.testing.assert_allclose(design.inverse_green(frequencies), expected, atol=2e-5, rtol=2e-14)
    poles = np.linalg.eigvals(expected_h - .5j * np.diag(expected_damping))
    assert np.all(poles.imag < 0), "Every mode must decay through the external ports."


@pytest.mark.parametrize("order", [1, 2, 4, 6])
@pytest.mark.parametrize("loss", [0, 20])
def test_scattering_is_reciprocal_passive_and_lossless(order, loss):
    design = FilterDesign(order, 6e9, 600e6, loss)
    frequencies = np.linspace(3e9, 9e9, 317)
    s = design.scattering(frequencies)
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], atol=S_ATOL, rtol=0)
    gram = np.einsum("fji,fjk->fik", s.conj(), s)
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(2), gram.shape), atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(np.sum(abs(s) ** 2, axis=1), 1, atol=S_ATOL, rtol=0)
    assert np.max(np.linalg.svd(s, compute_uv=False)) <= 1 + S_ATOL


@pytest.mark.parametrize("loss", [0, 20])
def test_one_stage_matches_the_exact_two_port_lorentzian(loss):
    """Both ports damp the same oscillator for N = 1."""
    design = FilterDesign(1, 6e9, 600e6, loss)
    products = [2.0, 2.0] if loss == 0 else [399.0, 1.003]
    k_in, k_out = 2 * np.pi * 600e6 / np.array(products)
    assert design.damping_rad_s[0] == pytest.approx(k_in + k_out)
    assert design.couplings_rad_s.size == 0
    frequencies = 6e9 + np.array([-1e9, -300e6, 0, 300e6, 1e9])
    delta = 2 * np.pi * (frequencies - 6e9)
    denominator = delta + .5j * (k_in + k_out)
    expected = np.zeros((frequencies.size, 2, 2), dtype=complex)
    expected[:, 0, 0] = 1 - 1j * k_in / denominator
    expected[:, 1, 1] = 1 - 1j * k_out / denominator
    expected[:, 0, 1] = expected[:, 1, 0] = -1j * np.sqrt(k_in * k_out) / denominator
    np.testing.assert_allclose(design.scattering(frequencies), expected, atol=S_ATOL, rtol=0)
    expected_ldos = (k_in + k_out) / (2 * np.pi * (delta**2 + ((k_in + k_out) / 2)**2))
    np.testing.assert_allclose(design.ldos(frequencies)[:, 0], expected_ldos, rtol=3e-14)
    low, high = design.half_power_edges()
    assert high - low == pytest.approx((k_in + k_out) / (2 * np.pi), rel=1e-9)


@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize("loss", [0, 20])
def test_transmission_matches_an_independent_determinant_recurrence(order, loss):
    """Use tridiagonal cofactors to avoid inverting the matrix."""
    design = FilterDesign(order, 6e9, 600e6, loss)
    frequencies = np.array([4.5e9, 5.7e9, 6e9, 6.17e9, 6.3e9, 7.5e9])
    # Work in units of the angular bandwidth to keep the determinants modest.
    products = design.products
    coupling = 1 / (2 * np.sqrt(products[1:-1]))
    damping = np.zeros(order)
    damping[0], damping[-1] = 1 / products[0], 1 / products[-1]
    delta = (frequencies - 6e9) / 600e6
    previous = np.ones(frequencies.size, dtype=complex)
    current = delta + .5j * damping[0]
    for j in range(1, order):
        previous, current = current, (delta + .5j * damping[j]) * current - coupling[j - 1]**2 * previous
    expected = -1j * np.sqrt(damping[0] * damping[-1]) * np.prod(coupling) / current
    np.testing.assert_allclose(design.scattering(frequencies)[:, 1, 0], expected, atol=S_ATOL, rtol=0)


@pytest.mark.parametrize("loss", [0, 20])
def test_paper_curves_match_butterworth_shape_with_printed_rounding(loss):
    normalized_detuning = np.linspace(-2, 2, 2001)
    frequencies = 6e9 + 300e6 * normalized_detuning
    for order in range(1, 7):
        power = abs(FilterDesign(order, 6e9, 600e6, loss).scattering(frequencies)[:, 1, 0])**2
        expected = 10**(-loss / 10) / (1 + normalized_detuning**(2 * order))
        # Table I has only three or four significant digits, especially at 20 dB.
        np.testing.assert_allclose(power, expected, rtol=.005, atol=1e-15)


def test_asymmetric_insertion_loss_is_reflection_not_absorption():
    symmetric = paper_sixth_order(0)
    asymmetric = paper_sixth_order(20)
    sym = symmetric.scattering([6e9])[0]
    asym = asymmetric.scattering([6e9])[0]
    assert abs(sym[1, 0])**2 == pytest.approx(1, abs=1e-6)
    assert 20 * np.log10(abs(asym[1, 0])) == pytest.approx(-20, abs=.01)
    assert abs(asym[0, 0])**2 == pytest.approx(.99, abs=2e-5)
    assert abs(asym[0, 0])**2 + abs(asym[1, 0])**2 == pytest.approx(1, abs=S_ATOL)


@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize("loss", [0, 20])
def test_bandwidth_uses_half_peak_power_including_asymmetric_filters(order, loss):
    design = FilterDesign(order, 6e9, 600e6, loss)
    low, high = design.half_power_edges()
    peak_frequency, peak_power = design.peak_transmission()
    assert low < peak_frequency < high
    assert (low + high) / 2 == pytest.approx(6e9, abs=1)
    assert high - low == pytest.approx(600e6, rel=.005)
    power_at_edges = abs(design.scattering([low, high])[:, 1, 0])**2
    np.testing.assert_allclose(power_at_edges, peak_power / 2, atol=1e-10, rtol=0)
    if loss == 20:
        assert peak_power < .011 < .5


@pytest.mark.parametrize("loss", [0, 20])
def test_grid_refinement_converges_to_numerical_bandwidth(loss):
    design = paper_sixth_order(loss)
    expected = np.array(design.half_power_edges())
    _, peak = design.peak_transmission()
    errors = []
    for points in (51, 201, 801):
        frequencies = np.linspace(6e9 - 1.347 * 600e6, 6e9 + 1.347 * 600e6, points)
        delta = abs(design.scattering(frequencies)[:, 1, 0])**2 - peak / 2
        crossings = np.flatnonzero(np.diff(np.signbit(delta)))
        assert crossings.size == 2
        slope = np.diff(delta)[crossings] / np.diff(frequencies)[crossings]
        estimates = frequencies[crossings] - delta[crossings] / slope
        errors.append(np.max(abs(estimates - expected)))
    assert errors[2] < errors[1] < errors[0]
    assert errors[-1] < 3e4


@pytest.mark.parametrize("loss", [0, 20])
def test_more_stages_improve_rejection_at_fixed_detuning(loss):
    attenuation = []
    for order in (2, 4, 6):
        s21 = FilterDesign(order, 6e9, 600e6, loss).scattering([5e9])[0, 1, 0]
        attenuation.append(-20 * np.log10(abs(s21)))
    assert np.all(np.diff(attenuation) > 20)


@pytest.mark.parametrize("loss", [0, 20])
def test_ldos_matches_positive_spectral_identity_and_hz_conversion(loss):
    design = paper_sixth_order(loss)
    frequencies = np.linspace(4e9, 8e9, 201)
    green = design.retarded_green(frequencies)
    radiation = green @ design.port_coupling_rad_sqrt
    expected = np.sum(abs(radiation)**2, axis=2) / (2 * np.pi)
    density = design.ldos(frequencies)
    np.testing.assert_allclose(density, expected, rtol=2e-13, atol=1e-25)
    assert np.all(density >= 0)
    np.testing.assert_allclose(design.ldos(frequencies, per_hz=True), 2 * np.pi * density, rtol=2e-15)
    if loss == 0:
        np.testing.assert_allclose(density, density[:, ::-1], rtol=2e-13, atol=1e-25)
        # The end-to-end transmission cannot describe this stage dependence.
        at_qubit = design.ldos([5e9])[0]
        assert at_qubit[2] < at_qubit[1] < at_qubit[0]


def test_frequency_scaling_and_network_wrapper_preserve_complex_response():
    base = paper_fourth_order()
    factor = 7 / 5.7
    scaled = FilterDesign(4, base.center_hz * factor, base.bandwidth_hz * factor)
    frequencies = np.linspace(4.5e9, 8e9, 101)
    np.testing.assert_allclose(scaled.scattering(frequencies * factor), base.scattering(frequencies), atol=2e-13, rtol=0)
    network = base.build_network(frequencies)
    np.testing.assert_array_equal(network.f, frequencies)
    np.testing.assert_allclose(network.z0, 50, atol=0, rtol=0)
    np.testing.assert_allclose(network.s, base.scattering(frequencies), atol=0, rtol=0)
    np.testing.assert_allclose(base.scattering(5.7e9), base.scattering([5.7e9]), atol=0, rtol=0)


def test_named_designs_keep_paper_parameters_separate_from_the_adaptation():
    six = paper_sixth_order()
    four = paper_fourth_order()
    adapted = adapted_design()
    assert (six.order, six.center_hz, six.bandwidth_hz, six.insertion_loss_db) == (6, 6e9, 600e6, 0)
    assert (four.order, four.center_hz, four.bandwidth_hz, four.insertion_loss_db) == (4, 5.7e9, 500e6, 0)
    assert (adapted.order, adapted.center_hz, adapted.bandwidth_hz, adapted.z0) == (4, 7e9, 600e6, 50)


@pytest.mark.parametrize("kwargs", [
    {"order": 0}, {"order": 7}, {"order": 2.5},
    {"center_hz": 0}, {"center_hz": np.nan},
    {"bandwidth_hz": -1}, {"bandwidth_hz": np.inf},
    {"insertion_loss_db": 10}, {"z0": 0}, {"z0": np.nan},
])
def test_unsupported_or_nonphysical_designs_are_rejected(kwargs):
    parameters = dict(order=4, center_hz=6e9, bandwidth_hz=600e6)
    parameters.update(kwargs)
    with pytest.raises((ValueError, TypeError)):
        FilterDesign(**parameters)


@pytest.mark.parametrize("frequencies", [[-1], [np.nan], [np.inf], [[6e9, 7e9]]])
def test_invalid_frequency_inputs_are_rejected(frequencies):
    with pytest.raises(ValueError):
        paper_fourth_order().scattering(frequencies)


def test_nominal_electrical_lengths_follow_paper_equations():
    """Eqs. (7)–(10)."""
    phi, theta = electrical_lengths()
    factor = np.pi * 500e6 / (2 * 5.7e9)
    x = np.array([np.sqrt(factor/.765), factor/np.sqrt(1.414),
                  factor/np.sqrt(3.414), factor/np.sqrt(1.414), np.sqrt(factor/.765)])
    np.testing.assert_allclose(phi, np.arctan(x/(1-x*x)), rtol=2e-15)
    np.testing.assert_allclose(theta, np.pi-np.arctan(x[:-1])-np.arctan(x[1:]), rtol=2e-15)
    np.testing.assert_allclose(phi, [.47765685,.11691653,.07485022,.11691653,.47765685], atol=5e-9)


def test_connected_scikit_rf_circuit_matches_independent_abcd_cascade():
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
    """Conjugate for the RF convention. For symmetric N=4, the inverter
    signs and end-stub phase atan(Z0J1) fix both port phases without a fit."""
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
    """Electrical lengths are defined at f0 even on a shifted grid."""
    probes = np.array([4.5e9,5.7e9,7e9])
    together = build_network(probes).s
    separately = np.concatenate([build_network([f]).s for f in probes])
    np.testing.assert_allclose(together, separately, atol=1e-14)


def test_line_model_rejects_singular_dc_and_unsupported_stub_branch():
    with pytest.raises(ValueError):
        build_network([0])
    with pytest.raises(ValueError):
        electrical_lengths(center_hz=1e9, bandwidth_hz=2e9)


def test_readout_requirement_checks_the_whole_band():
    """Check a narrow passband that works at 7 GHz but fails at the edges."""
    narrow = evaluate_requirement(adapted_design(6, 180e6).build_network)
    chosen = evaluate_requirement(adapted_design().build_network)
    asymmetric = evaluate_requirement(FilterDesign(4, 7e9, 600e6, 20).build_network)
    assert narrow["readout_7ghz_power"] > MIN_READOUT_POWER
    assert narrow["min_readout_band_power"] < 0.3
    assert not narrow["meets_readout_requirement"]
    assert chosen["min_readout_band_power"] > MIN_READOUT_POWER
    assert chosen["meets_readout_requirement"]
    assert asymmetric["readout_7ghz_power"] < 0.011
    assert not asymmetric["meets_readout_requirement"]
    for result in (narrow, chosen, asymmetric):
        assert result["readout_requirement_power"] == MIN_READOUT_POWER
        assert (result["readout_band_low_hz"], result["readout_band_high_hz"]) == READOUT_BAND_HZ
        assert (result["candidate_band_low_hz"], result["candidate_band_high_hz"]) == CANDIDATE_BAND_HZ


@pytest.mark.parametrize("order", [2, 4, 6])
def test_broadband_worst_case_metrics_converge_with_sampling(order):
    design = adapted_design(order)
    result = evaluate_requirement(design.build_network)
    guard = np.linspace(*READOUT_BAND_HZ, 4001)
    candidate = np.linspace(*CANDIDATE_BAND_HZ, 10001)
    guard_power = abs(design.scattering(guard)[:, 1, 0]) ** 2
    rejection = -20 * np.log10(abs(design.scattering(candidate)[:, 1, 0]))
    assert result["min_readout_band_power"] == pytest.approx(np.min(guard_power), abs=1e-10)
    assert result["worst_candidate_attenuation_db"] == pytest.approx(np.min(rejection), abs=1e-10)
    assert result["worst_candidate_frequency_hz"] == CANDIDATE_BAND_HZ[1]
    # Include both endpoints.
    edge_power = abs(design.scattering(READOUT_BAND_HZ)[:, 1, 0]) ** 2
    assert result["min_readout_band_power"] == pytest.approx(np.min(edge_power), abs=1e-10)


@pytest.mark.parametrize("kind,flux", [("fixed", None), ("simple", None),
                                       ("squid", HELD_FLUX), ("squid", 0.45)])
def test_earlier_filter_metrics_match_dense_analytical_response(kind, flux):
    if kind == "fixed":
        evaluate, analytical = shunt_network, shunt_analytical
    elif kind == "simple":
        evaluate, analytical = series_network, series_analytical
    else:
        evaluate = partial(tunable_network, u=flux)
        analytical = partial(shunt_analytical, inductance_h=squid_inductance(flux))
    result = evaluate_requirement(evaluate)
    guard = np.linspace(*READOUT_BAND_HZ, 4001)
    candidate = np.linspace(*CANDIDATE_BAND_HZ, 10001)
    guard_power = abs(analytical(guard)[1]) ** 2
    with np.errstate(divide="ignore"):
        rejection = -20 * np.log10(abs(analytical(candidate)[1]))
    assert result["min_readout_band_power"] == pytest.approx(np.min(guard_power), abs=2e-12)
    assert result["worst_candidate_attenuation_db"] == pytest.approx(np.min(rejection), abs=2e-12)


def test_held_flux_is_one_bias_across_the_candidate_interval():
    selected = {label: (evaluate, metadata) for label, evaluate, metadata in designs()}
    evaluate, metadata = selected["SQUID held at 4.75 GHz"]
    assert metadata["held_flux_phi0"] == HELD_FLUX
    assert notch_frequency(HELD_FLUX) == pytest.approx(4.75e9, abs=1e-5)
    probes = np.array([4.5e9, 4.75e9, 5e9, 5.5e9])
    scattering = evaluate(probes).s
    np.testing.assert_allclose(scattering, tunable_network(probes, HELD_FLUX).s,
                               rtol=0, atol=2e-12)
    assert abs(scattering[1, 1, 0]) < 2e-12
    assert np.all(abs(scattering[[0, 2, 3], 1, 0]) > 0.01)
    fixed_s = selected["Fixed 5 GHz notch"][0](probes).s
    zero_s = selected["SQUID held at zero flux"][0](probes).s
    np.testing.assert_allclose(zero_s, fixed_s, rtol=0, atol=2e-12)


def test_retuned_rows_preserve_missing_targets_and_use_the_same_readout_rule():
    rows, complex_rows = retuned_data([4.5e9, 5e9, 5.5e9])
    assert [row["reachable"] for row in rows] == [True, True, False]
    for row in rows[:2]:
        assert np.isinf(row["retuned_ideal_attenuation_db"])
        assert row["retuned_network_abs_s21"] < 2e-12
        assert row["retuned_readout_7ghz_power"] < MIN_READOUT_POWER
        assert not row["retuned_meets_readout_requirement"]
        exact = evaluate_requirement(partial(tunable_network, u=row["required_flux_phi0"]))
        assert row["retuned_min_readout_band_power"] == exact["min_readout_band_power"]
    for name in ("required_flux_phi0", "retuned_ideal_attenuation_db", "retuned_network_abs_s21",
                 "minus_10mhz_attenuation_db", "plus_10mhz_attenuation_db",
                 "retuned_readout_7ghz_power", "retuned_min_readout_band_power",
                 "retuned_meets_readout_requirement"):
        assert rows[-1][name] is None
    assert len(complex_rows) == 8
    assert {row["target_hz"] for row in complex_rows} == {4.5e9, 5e9}
    for row in rows:
        target = row["target_hz"]
        expected_held = -20*np.log10(abs(tunable_network([target], HELD_FLUX).s[0, 1, 0]))
        assert row["held_4p75ghz_attenuation_db"] == pytest.approx(expected_held)
        assert np.isfinite(row["broadband_minus_10mhz_attenuation_db"])
        assert np.isfinite(row["broadband_plus_10mhz_attenuation_db"])


def test_exported_complex_coefficients_reconstruct_the_reported_powers():
    frequencies = [4.5e9, 7e9, 7.1e9]
    scattering = adapted_design().scattering(frequencies)
    rows = network_rows(frequencies, scattering, "adapted", center_hz=7e9)
    for expected, row in zip(scattering, rows):
        reconstructed = np.empty((2, 2), dtype=complex)
        for output in range(2):
            for input_ in range(2):
                name = f"s{output+1}{input_+1}"
                reconstructed[output, input_] = row[f"{name}_real"] + 1j*row[f"{name}_imag"]
        np.testing.assert_array_equal(reconstructed, expected)
        assert row["transmitted_power"] == abs(reconstructed[1, 0]) ** 2
        assert row["reflected_power"] == abs(reconstructed[0, 0]) ** 2
        assert abs(row["power_balance_residual"]) < 2e-12
        assert row["s21_db"] == pytest.approx(10*np.log10(row["transmitted_power"]))


def test_export_rejects_mismatched_frequency_and_response_lengths():
    with pytest.raises(ValueError, match="complete 2-by-2"):
        network_rows([6.9e9, 7e9], adapted_design().scattering([7e9]), "incomplete")


def test_bandwidth_metadata_distinguishes_nominal_and_measured_widths():
    metadata = {label: info for label, _, info in designs()}
    broadband = metadata["Broadband N4 symmetric"]
    asymmetric = metadata["Broadband N4 asymmetric"]
    baseline = metadata["Simple series-LC bandpass"]
    assert broadband["bandwidth_definition"] == "nominal coupled-mode design bandwidth"
    assert broadband["bandwidth_hz"] == 600e6
    assert broadband["measured_half_power_bandwidth_hz"] != broadband["bandwidth_hz"]
    assert asymmetric["half_power_reference"] == "half of actual passband peak power"
    assert baseline["bandwidth_definition"] == "measured absolute half-power width"
    assert baseline["measured_half_power_bandwidth_hz"] == baseline["bandwidth_hz"]
    assert broadband["complex_phase_convention"] != baseline["complex_phase_convention"]
