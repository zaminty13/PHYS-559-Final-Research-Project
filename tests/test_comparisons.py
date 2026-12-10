"""Checks of reference equivalence and the saved fixed-versus-tunable comparisons."""

import numpy as np
import pytest
from scipy.constants import e, h

from comparisons.fixed_vs_tunable import target_sweep
from filters.bandpass import model as bandpass
from filters.fixed_notch import model as notch
from filters.common import inductance
from filters.fixed_notch.model import NOTCH_HZ, analytical, build_network as build_fixed_network
from filters.tunable_notch.model import build_network as build_tunable_network
from filters.tunable_notch.simulate import operating_point
from filters.tunable_notch.squid import (
    FIXED_L, IC0, PHI0, REACHABILITY_TOL_HZ,
    effective_critical_current, notch_frequency, squid_inductance,
)


S_ATOL = 2e-12  # Preserve the original absolute complex S and power tolerances.


@pytest.mark.parametrize("model", [notch, bandpass])
def test_lumped_models_validate_physical_inputs_at_both_entry_points(model):
    for calculate in (model.analytical, model.build_network):
        for frequency, kwargs in [(0, {}), (5e9, {"z0": 0}), (5e9, {"inductance_h": -1e-9}),
                                  (5e9, {"capacitance": float("nan")})]:
            with pytest.raises(ValueError, match="positive"):
                calculate(frequency, **kwargs)


def test_zero_flux_reference():
    """Check the per-junction current and the complete zero-flux reference response."""
    assert PHI0 == pytest.approx(h / (2 * e), rel=1e-14, abs=0)
    assert IC0 * 1e9 == pytest.approx(162.4, abs=0.05, rel=0)  # nA per junction
    baseline_l = inductance(NOTCH_HZ)
    np.testing.assert_allclose([FIXED_L, squid_inductance(0)], baseline_l, rtol=2e-15, atol=0)
    assert effective_critical_current(0) == pytest.approx(2 * IC0, rel=2e-15, abs=0)
    assert notch_frequency(0) == pytest.approx(5e9, rel=2e-15, abs=0)
    freq = np.linspace(3e9, 9e9, 601)
    baseline = build_fixed_network(freq, baseline_l)
    at_zero = build_tunable_network(freq, 0)
    np.testing.assert_allclose(at_zero.s, baseline.s, atol=S_ATOL, rtol=0)


def test_reported_target_sweep_keeps_unreachable_results_undefined():
    """Keep ideal infinities and unreachable entries explicit in saved target rows."""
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
    """Record the small detuning when endpoint tolerance accepts a nearby target."""
    nearby_hz = NOTCH_HZ + REACHABILITY_TOL_HZ / 2
    beyond_hz = NOTCH_HZ + 2 * REACHABILITY_TOL_HZ
    nearby, beyond = target_sweep([nearby_hz, beyond_hz])
    assert nearby["reachable"]
    assert nearby["required_flux_phi0"] == 0
    assert nearby["retuned_notch_hz"] == NOTCH_HZ
    assert nearby["target_minus_notch_hz"] == nearby_hz - NOTCH_HZ
    assert 0 < nearby["target_minus_notch_hz"] < REACHABILITY_TOL_HZ
    assert np.isfinite(nearby["retuned_ideal_attenuation_db"])
    _, s21 = analytical([nearby_hz], FIXED_L)
    assert nearby["retuned_ideal_attenuation_db"] == pytest.approx(-20 * np.log10(abs(s21[0])))
    assert not beyond["reachable"]
    for field in ("required_flux_phi0", "retuned_notch_hz", "target_minus_notch_hz",
                  "retuned_ideal_attenuation_db", "retuned_network_abs_s21"):
        assert beyond[field] is None


@pytest.mark.parametrize("flux", [None, 0.2])
def test_reported_operating_point_distinguishes_ideal_and_numerical_values(flux):
    """Keep the ideal zero, residual transmission, and applicable flux fields distinct."""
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
