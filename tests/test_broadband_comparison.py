"""Check that the stronger reference is compared under the same operating rules."""

from functools import partial

import numpy as np
import pytest

from comparisons.broadband_comparison import (
    CANDIDATE_BAND_HZ, HELD_FLUX, MIN_READOUT_POWER, READOUT_BAND_HZ,
    designs, evaluate_requirement, retuned_data,
)
from filters.bandpass import model as simple
from filters.broadband_bandpass.coupled_mode import FilterDesign, adapted_design
from filters.broadband_bandpass.plotting import network_rows
from filters.fixed_notch import model as fixed
from filters.tunable_notch import model as tunable
from filters.tunable_notch.squid import notch_frequency, squid_inductance


def test_readout_requirement_checks_the_whole_band():
    """Reject a narrow filter that transmits at 7 GHz but fails near the band edges."""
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
    """Resolve the same worst readout and candidate values on a much finer grid."""
    design = adapted_design(order)
    result = evaluate_requirement(design.build_network)
    guard = np.linspace(*READOUT_BAND_HZ, 4001)
    candidate = np.linspace(*CANDIDATE_BAND_HZ, 10001)
    guard_power = abs(design.scattering(guard)[:, 1, 0]) ** 2
    rejection = -20 * np.log10(abs(design.scattering(candidate)[:, 1, 0]))
    assert result["min_readout_band_power"] == pytest.approx(np.min(guard_power), abs=1e-10)
    assert result["worst_candidate_attenuation_db"] == pytest.approx(np.min(rejection), abs=1e-10)
    assert result["worst_candidate_frequency_hz"] == CANDIDATE_BAND_HZ[1]
    # The finite passband edges are included explicitly, not just nearby samples.
    edge_power = abs(design.scattering(READOUT_BAND_HZ)[:, 1, 0]) ** 2
    assert result["min_readout_band_power"] == pytest.approx(np.min(edge_power), abs=1e-10)


@pytest.mark.parametrize("kind,flux", [("fixed", None), ("simple", None),
                                       ("squid", HELD_FLUX), ("squid", 0.45)])
def test_earlier_filter_metrics_match_dense_analytical_response(kind, flux):
    """Check the comparison's sampled circuit metrics against the earlier analytical models."""
    if kind == "fixed":
        evaluate, analytical = fixed.build_network, fixed.analytical
    elif kind == "simple":
        evaluate, analytical = simple.build_network, simple.analytical
    else:
        evaluate = partial(tunable.build_network, u=flux)
        analytical = partial(fixed.analytical, inductance_h=squid_inductance(flux))
    result = evaluate_requirement(evaluate)
    guard = np.linspace(*READOUT_BAND_HZ, 4001)
    candidate = np.linspace(*CANDIDATE_BAND_HZ, 10001)
    guard_power = abs(analytical(guard)[1]) ** 2
    with np.errstate(divide="ignore"):
        rejection = -20 * np.log10(abs(analytical(candidate)[1]))
    assert result["min_readout_band_power"] == pytest.approx(np.min(guard_power), abs=2e-12)
    assert result["worst_candidate_attenuation_db"] == pytest.approx(np.min(rejection), abs=2e-12)


def test_held_flux_is_one_bias_across_the_candidate_interval():
    """Keep the held 4.75 GHz notch fixed instead of quietly retuning each probe."""
    selected = {label: (evaluate, metadata) for label, evaluate, metadata in designs()}
    evaluate, metadata = selected["SQUID held at 4.75 GHz"]
    assert metadata["held_flux_phi0"] == HELD_FLUX
    assert notch_frequency(HELD_FLUX) == pytest.approx(4.75e9, abs=1e-5)
    probes = np.array([4.5e9, 4.75e9, 5e9, 5.5e9])
    scattering = evaluate(probes).s
    np.testing.assert_allclose(scattering, tunable.build_network(probes, HELD_FLUX).s,
                               rtol=0, atol=2e-12)
    assert abs(scattering[1, 1, 0]) < 2e-12
    assert np.all(abs(scattering[[0, 2, 3], 1, 0]) > 0.01)
    fixed_s = selected["Fixed 5 GHz notch"][0](probes).s
    zero_s = selected["SQUID held at zero flux"][0](probes).s
    np.testing.assert_allclose(zero_s, fixed_s, rtol=0, atol=2e-12)


def test_retuned_rows_preserve_missing_targets_and_use_the_same_readout_rule():
    """Keep impossible tuning results blank and test reachable biases over the full readout band."""
    rows, complex_rows = retuned_data([4.5e9, 5e9, 5.5e9])
    assert [row["reachable"] for row in rows] == [True, True, False]
    for row in rows[:2]:
        assert np.isinf(row["retuned_ideal_attenuation_db"])
        assert row["retuned_network_abs_s21"] < 2e-12
        assert row["retuned_readout_7ghz_power"] < MIN_READOUT_POWER
        assert not row["retuned_meets_readout_requirement"]
        exact = evaluate_requirement(partial(tunable.build_network, u=row["required_flux_phi0"]))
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
        expected_held = -20*np.log10(abs(tunable.build_network([target], HELD_FLUX).s[0, 1, 0]))
        assert row["held_4p75ghz_attenuation_db"] == pytest.approx(expected_held)
        assert np.isfinite(row["broadband_minus_10mhz_attenuation_db"])
        assert np.isfinite(row["broadband_plus_10mhz_attenuation_db"])


def test_exported_complex_coefficients_reconstruct_the_reported_powers():
    """Make sure the CSV values tell the same story as the original complex response."""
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
    """Avoid silently dropping the end of a trace when writing its numerical data."""
    with pytest.raises(ValueError, match="complete 2-by-2"):
        network_rows([6.9e9, 7e9], adapted_design().scattering([7e9]), "incomplete")


def test_bandwidth_metadata_distinguishes_nominal_and_measured_widths():
    """Identify each width's definition, including the asymmetric peak-relative case."""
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
