"""Independent checks of the Yan et al. coupled-mode broadband filter.

The printed Table I products are rounded. We keep those numbers in the
reproduction and allow that rounding when comparing with an ideal Butterworth
envelope; physical conservation tests still use floating-point tolerances.
"""

import numpy as np
import pytest

from filters.broadband_bandpass.coupled_mode import (
    FilterDesign,
    adapted_design,
    paper_fourth_order,
    paper_sixth_order,
)


S_ATOL = 5e-12


def test_paper_table_contains_products_not_individual_coefficients():
    """Make sure every row uses the adjacent g products printed in Table I."""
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
    """Check Eqs. (1)-(3), their indices, and the conversion from Hz to rad/s."""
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
    """Check the rotating-wave matrix against the paper's chain topology."""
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
    """Check complex reciprocity and conservation for either incident port."""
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
    """Check the soluble one-stage limit, including both ports on that stage."""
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
    """Validate transmission with tridiagonal cofactors instead of a matrix inverse."""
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
    """Compare all supported orders with the independent maximally flat envelope."""
    normalized_detuning = np.linspace(-2, 2, 2001)
    frequencies = 6e9 + 300e6 * normalized_detuning
    for order in range(1, 7):
        power = abs(FilterDesign(order, 6e9, 600e6, loss).scattering(frequencies)[:, 1, 0])**2
        expected = 10**(-loss / 10) / (1 + normalized_detuning**(2 * order))
        # Table I has only three or four significant digits, especially at 20 dB.
        np.testing.assert_allclose(power, expected, rtol=.005, atol=1e-15)


def test_asymmetric_insertion_loss_is_reflection_not_absorption():
    """Confirm the 20 dB design reflects almost all of its incident power."""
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
    """Use peak-relative half power so the 20 dB passband has a meaningful width."""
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
    """Show that sampled half-power crossings approach the root-solved edges."""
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
    """Hold the design bandwidth fixed while checking the stopband order trend."""
    attenuation = []
    for order in (2, 4, 6):
        s21 = FilterDesign(order, 6e9, 600e6, loss).scattering([5e9])[0, 1, 0]
        attenuation.append(-20 * np.log10(abs(s21)))
    assert np.all(np.diff(attenuation) > 20)


@pytest.mark.parametrize("loss", [0, 20])
def test_ldos_matches_positive_spectral_identity_and_hz_conversion(loss):
    """Check stage response against the positive radiation spectral density."""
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
    """Keep dimensionless behavior unchanged when all frequencies scale together."""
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
    """Protect the published presets when the research comparison uses 7 GHz."""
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
    """Catch unsupported table rows and nonphysical units before building a filter."""
    parameters = dict(order=4, center_hz=6e9, bandwidth_hz=600e6)
    parameters.update(kwargs)
    with pytest.raises((ValueError, TypeError)):
        FilterDesign(**parameters)


@pytest.mark.parametrize("frequencies", [[-1], [np.nan], [np.inf], [[6e9, 7e9]]])
def test_invalid_frequency_inputs_are_rejected(frequencies):
    """Reject bad frequency arrays instead of returning misleading S-parameters."""
    with pytest.raises(ValueError):
        paper_fourth_order().scattering(frequencies)
