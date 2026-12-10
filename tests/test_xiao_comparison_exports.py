"""Check the scientific meaning and reproducibility of the Xiao study's exports."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from comparisons import xiao_tunable_comparison as comparison
from filters.xiao_tunable import simulate
from filters.xiao_tunable import ReadoutParameters


ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    """Read saved columns as text so blank inapplicable fields remain distinguishable."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    """Run both entry points in isolation, leaving every repository result untouched."""
    destination = tmp_path_factory.mktemp("xiao_exports")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(simulate, "PAPER", destination / "xiao_tunable" / "paper_reproduction")
        patch.setattr(simulate, "SWEEPS", destination / "xiao_tunable" / "parameter_sweeps")
        patch.setattr(comparison, "OUTPUT", destination / "comparisons" / "xiao_vs_existing")
        simulate.main()
        comparison.main()
    return destination


def test_mixed_sweep_keeps_both_poles_and_labels_only_the_resolved_readout():
    parameters = replace(ReadoutParameters(), coupling_rad_s=2*np.pi*50e6)
    mixed, detuned = simulate.linewidth_rows([parameters.readout_hz, 7e9], parameters)
    assert mixed["readout_like_pole_linewidth_hz"] is None
    assert mixed["relative_s10_minus_pole"] is None
    for mode in (0, 1):
        assert mixed[f"mode_{mode}_linewidth_hz"] == pytest.approx(75e6)
        assert mixed[f"mode_{mode}_readout_participation"] == pytest.approx(.5)
    assert detuned["readout_like_pole_linewidth_hz"] > 0
    assert np.isfinite(detuned["relative_s10_minus_pole"])


def test_linewidth_comparison_requires_a_nonzero_radiative_reference():
    parameters = replace(ReadoutParameters(), coupling_rad_s=0)
    for intrinsic_hz in (0., 1e6):
        case = replace(parameters, readout_decay_rad_s=2*np.pi*intrinsic_hz)
        row, = simulate.linewidth_rows([7e9], case)
        assert row["s10_induced_linewidth_hz"] == 0
        assert row["readout_like_pole_linewidth_hz"] == pytest.approx(intrinsic_hz)
        assert row["relative_s10_minus_pole"] is None


def test_case_b_preserves_detuning_physics_and_marks_unreachable_branch():
    """Moving only fr shifts both target frequencies but preserves the same damping problem."""
    _, points = comparison.adapted_case_rows()
    a, b = points[:3], points[3:]
    for original, adapted in zip(a[:2], b[:2]):
        assert adapted["filter_hz"] - original["filter_hz"] == pytest.approx(550e6)
        assert adapted["detuning_hz"] == original["detuning_hz"]
        assert adapted["s10_induced_linewidth_hz"] == pytest.approx(1.4e6)
        assert adapted["readout_like_pole_linewidth_hz"] == original["readout_like_pole_linewidth_hz"]
    assert [row["within_reported_filter_span"] for row in b[:2]] == [True, False]
    assert b[0]["s6_flux_phi0"] is not None
    assert b[1]["s6_flux_phi0"] is None
    assert b[2]["detuning_hz"] == 0
    assert b[2]["s10_induced_linewidth_hz"] > 50 * a[2]["s10_induced_linewidth_hz"]


def test_comparison_keeps_linewidth_out_of_the_two_port_screen():
    """The Xiao model must not receive a fabricated transmission score or pass/fail result."""
    context = comparison.existing_context_rows()
    assert len(context) == 5
    xiao = context[-1]
    assert xiao["screen_applicable"] is False
    for name in ("min_readout_band_power", "worst_candidate_attenuation_db", "passes_90_percent"):
        assert xiao[name] is None
    assert all(row["screen_applicable"] for row in context[:-1])
    _, points = comparison.adapted_case_rows()
    assert all(row["two_port_screen_applicable"] is False for row in points)
    assert all(row["two_port_transmitted_power"] is None for row in points)


def test_independent_control_coordinates_do_not_assert_shared_tracking():
    """Check the old symmetric law independently and distinguish the new midpoint circuit."""
    flux = np.array([0, .2, .45])
    rows = comparison.control_comparison_rows(flux)
    expected_old = 5e9 * np.sqrt(np.cos(np.pi * flux))
    np.testing.assert_allclose([r["squid_notch_hz"] for r in rows], expected_old, rtol=2e-15)
    assert rows[-1]["xiao_frequency_over_zero_flux"] > .85
    assert rows[-1]["squid_frequency_over_zero_flux"] < .4
    assert all(row["common_control_line_demonstrated"] is False for row in rows)
    assert all(row["demonstrated_shared_control_tracking"] is False
               for row in comparison.architecture_rows())


def test_exported_complex_response_obeys_independent_two_by_two_inverse(regenerated):
    """Reconstruct the analytical inverse from CSV coefficients, including units and phase."""
    rows = read_rows(regenerated / "xiao_tunable/paper_reproduction/frequency_response.csv")
    assert len(rows) == 24003
    maxima = {}
    for row in rows:
        f, ff, fr = (float(row[key]) for key in ("probe_hz", "filter_hz", "readout_hz"))
        a, d = -2j*np.pi*(f-fr), 2*np.pi*150e6/2 - 2j*np.pi*(f-ff)
        b = 2j*np.pi*20e6
        expected = np.array([[d, -b], [-b, a]])/(a*d-b*b)
        actual = np.array([[complex(float(row[f"chi_{i}{j}_real_s"]),
                                    float(row[f"chi_{i}{j}_imag_s"]))
                            for j in range(2)] for i in range(2)])
        np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=1e-20)
        assert float(row["abs_chi_rr_squared_s2"]) == pytest.approx(abs(actual[0, 0])**2, rel=1e-14)
        normalized = float(row["normalized_abs_chi_rr_squared"])
        assert 0 <= normalized <= 1
        maxima[row["setting"]] = max(maxima.get(row["setting"], 0), normalized)
    assert len(maxima) == 3 and all(value == 1 for value in maxima.values())


def test_exported_linewidths_obey_hz_formula_and_decay_trace(regenerated):
    """Verify that saved linewidth columns have neither a lost 2pi nor amplitude-decay factors."""
    rows = read_rows(regenerated / "xiao_tunable/paper_reproduction/linewidth_frequency.csv")
    for row in rows:
        detuning = float(row["filter_hz"]) - float(row["readout_hz"])
        expected_hz = (20e6)**2*150e6/(detuning**2+(75e6)**2)
        assert float(row["s10_induced_linewidth_hz"]) == pytest.approx(expected_hz, rel=3e-15)
        total = sum(float(row[f"mode_{m}_linewidth_hz"]) for m in range(2))
        assert total == pytest.approx(150e6, rel=3e-14)
        assert all(float(row[f"mode_{m}_linewidth_hz"]) > 0 for m in range(2))


def test_exported_flux_curve_satisfies_the_published_boundary(regenerated):
    """Test the actual frequency/inductance columns against S6 rather than a plot image."""
    rows = read_rows(regenerated / "xiao_tunable/paper_reproduction/flux_tuning.csv")
    line_inductance = np.sqrt(464e-9/203e-12)/(2*9.3e9)
    for row in rows:
        r = float(row["exact_s6_frequency_hz"])/9.3e9
        ratio = float(row["squid_inductance_h"])/line_inductance
        assert abs(1/np.tan(np.pi*r/2) - np.pi*ratio*r/2) < 2e-12
    assert float(rows[0]["exact_s6_frequency_hz"]) == float(rows[-1]["exact_s6_frequency_hz"])


def test_coupling_sweep_keeps_detuning_fixed_and_has_quadratic_s10_scaling(regenerated):
    """Changing g at a fixed detuning must give the explicit g-squared dependence of S10."""
    rows = read_rows(regenerated / "xiao_tunable/parameter_sweeps/coupling_sensitivity.csv")
    grouped = {}
    for row in rows:
        detuning = float(row["detuning_hz"])
        ratio = float(row["s10_induced_linewidth_hz"])/float(row["coupling_rad_s"])**2
        grouped.setdefault(detuning, []).append(ratio)
        assert float(row["readout_hz"]) == 6.45e9
        assert float(row["filter_decay_rad_s"])/(2*np.pi) == pytest.approx(150e6)
    assert set(grouped) == {0, 200e6, 550e6}
    for values in grouped.values():
        assert len(values) == 101
        np.testing.assert_allclose(values, values[0], rtol=4e-15)


def test_saved_csvs_reproduce_and_inapplicable_values_stay_blank(regenerated):
    """Ensure both documented commands reproduce every delivered numerical artifact."""
    csv_paths = sorted(regenerated.rglob("*.csv"))
    assert len(csv_paths) == 10
    assert len(list(regenerated.rglob("*.png"))) == 8
    for path in csv_paths:
        delivered = ROOT / "results" / path.relative_to(regenerated)
        assert delivered.read_bytes() == path.read_bytes(), str(delivered)
    rows = read_rows(regenerated / "comparisons/xiao_vs_existing/existing_two_port_context.csv")
    assert rows[-1]["passes_90_percent"] == ""
    assert rows[-1]["min_readout_band_power"] == ""
    points = read_rows(regenerated / "comparisons/xiao_vs_existing/case_operating_points.csv")
    assert points[4]["within_reported_filter_span"] == "False"
    assert points[4]["s6_flux_phi0"] == ""
