"""Independent checks of the fixed series-LC shunt notch."""

import numpy as np
import pytest

from filters.common import C, Z0, inductance
from filters.fixed_notch.model import NOTCH_HZ, analytical, build_network, half_power_edges


S_ATOL = 2e-12  # Absolute error also works at a true transmission zero.
L_H = inductance(NOTCH_HZ)


def test_design_and_off_resonance_checkpoints():
    """Check the 5 GHz design and its rounded transmission checkpoint at 7 GHz."""
    assert Z0 == 50.0 and C == 1e-12
    assert NOTCH_HZ == 5e9
    assert 1 / (2 * np.pi * np.sqrt(L_H * C)) == pytest.approx(NOTCH_HZ, rel=3e-15)
    s21 = build_network([7e9], L_H).s[0, 1, 0]
    # Half the last displayed digit for each rounded reference in the brief.
    assert L_H * 1e9 == pytest.approx(1.0132, abs=5e-5, rel=0)
    assert 20 * np.log10(abs(s21)) == pytest.approx(-3.640, abs=5e-4, rel=0)


def test_complex_response_and_power():
    """Compare complex S-parameters and check reciprocity, power, and passivity."""
    freq = np.linspace(3e9, 9e9, 301)
    network = build_network(freq, L_H)
    s = network.s
    s11, s21 = analytical(freq, L_H)
    np.testing.assert_array_equal(network.f, freq)
    np.testing.assert_allclose(network.z0, Z0, atol=0, rtol=0)
    np.testing.assert_allclose(s[:, 0, 0], s11, atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(s[:, 1, 1], s11, atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(s[:, 1, 0], s21, atol=S_ATOL, rtol=0)
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], atol=S_ATOL, rtol=0)
    outgoing = abs(s[:, 0, 0]) ** 2 + abs(s[:, 1, 0]) ** 2
    np.testing.assert_allclose(outgoing, 1, atol=S_ATOL, rtol=0)
    assert np.max(np.linalg.svd(s, compute_uv=False)) <= 1 + S_ATOL


def test_abcd_against_branch_impedance():
    """Check the shunt-admittance ABCD matrix where the branch impedance is finite."""
    freq = np.array([3e9, 4.5e9, 6e9, 7.5e9, 9e9])
    omega = 2 * np.pi * freq
    z = 1j * omega * L_H + 1 / (1j * omega * C)
    expected = np.tile(np.eye(2, dtype=complex), (len(freq), 1, 1))
    expected[:, 1, 0] = 1 / z
    np.testing.assert_allclose(build_network(freq, L_H).a, expected, atol=2e-12, rtol=2e-12)


def test_resonance_and_two_sided_limit():
    """Approach total reflection from both sides of the ideal notch frequency."""
    expected = [-1, 0]  # [S11, S21]
    offsets_hz = np.array([-100e6, -10e6, -1e6, 0, 1e6, 10e6, 100e6])
    s = build_network(NOTCH_HZ + offsets_hz, L_H).s[:, :, 0]
    np.testing.assert_allclose(s[3], expected, atol=S_ATOL, rtol=0)
    s11, s21 = analytical(np.array([NOTCH_HZ]), L_H)
    np.testing.assert_array_equal([s11[0], s21[0]], expected)
    error = np.max(np.abs(s - expected), axis=1)
    for side in (error[:3], error[4:][::-1]):
        assert np.all(side[1:] < side[:-1] / 5)
        assert side[-1] < 1e-3


def test_half_power_interval_and_grid_convergence():
    """Resolve the rejection interval and refine its two half-power crossings."""
    low, high = half_power_edges(L_H)
    probes = [low / 2, low, np.sqrt(low * high), high, high * 2]
    power = abs(build_network(probes, L_H).s[:, 1, 0]) ** 2
    np.testing.assert_allclose(power[[1, 3]], 0.5, atol=S_ATOL, rtol=0)
    assert power[2] < 0.5 < min(power[0], power[4])
    errors = []
    for points in (49, 193, 769):
        freq = np.linspace(0.5e9, 40e9, points)
        delta = abs(build_network(freq, L_H).s[:, 1, 0]) ** 2 - 0.5
        left = np.flatnonzero(np.diff(np.signbit(delta)))
        assert left.size == 2
        slope = np.diff(delta)[left] / np.diff(freq)[left]
        estimates = freq[left] - delta[left] / slope
        errors.append(abs(estimates - [low, high]))
    assert np.all(np.diff(errors, axis=0) < 0)
    assert np.max(errors[-1]) < 2e5  # 0.20 MHz after linear interpolation.
