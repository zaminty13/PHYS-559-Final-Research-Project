"""Midpoint SQUID, tuning and linear readout response in Xiao et al."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import h, e
from scipy.optimize import brentq

from comparisons import xiao as comparison
from filters.common import PHI0
from filters.xiao import (
    FilterParameters, ReadoutParameters, REPORTED_FILTER_RANGE_HZ,
    DISPERSIVE_SPLITTING_RAD_S,
    effective_critical_current, squid_inductance, boundary_ratio, filter_frequency,
    flux_sensitivity, flux_for_frequency, effective_linewidth, linewidth_target_frequencies,
    closed_matrix, normal_modes, readout_pole_linewidth, susceptibility,
    capacitive_coupling, output_decay,
)


def test_published_parameter_transcription_and_unit_conversion():
    """Use Tables S1–S2 and the approximate coupling in Sec. III."""
    p, r = FilterParameters(), ReadoutParameters()
    assert p.bare_frequency_hz == 9.3e9
    assert (p.junction_1_current_a, p.junction_2_current_a) == (.085e-6,.315e-6)
    assert (p.input_capacitance_f,p.output_capacitance_f) == (15.7e-15,106.5e-15)
    assert (p.inductance_per_m,p.capacitance_per_m) == (464e-9,203e-12)
    assert p.anharmonicity_magnitude_rad_s/(2*np.pi) == pytest.approx(4.47e6)
    assert r.readout_hz == 6.45e9
    assert r.coupling_rad_s/(2*np.pi) == pytest.approx(20e6)
    assert r.filter_decay_rad_s/(2*np.pi) == pytest.approx(150e6)
    assert DISPERSIVE_SPLITTING_RAD_S/(2*np.pi) == pytest.approx(1.4e6)
    assert REPORTED_FILTER_RANGE_HZ == (6.02e9,7.06e9)
    assert PHI0 == h/(2*e)


def test_line_inference_and_common_length_unit_invariance():
    p = FilterParameters()
    assert p.line_impedance_ohm == pytest.approx(47.809144373, rel=2e-10)
    assert p.length_m == pytest.approx(.005539620918, rel=2e-10)
    assert p.total_line_inductance_h == pytest.approx(p.length_m*p.inductance_per_m)
    scaled = replace(p, inductance_per_m=p.inductance_per_m*100,
                     capacitance_per_m=p.capacitance_per_m*100)
    assert scaled.length_m == pytest.approx(p.length_m/100)
    np.testing.assert_allclose(filter_frequency([0,.2,.5],scaled),filter_frequency([0,.2,.5],p),rtol=1e-14)


def test_asymmetric_squid_equilibrium_curvature_and_endpoints():
    """Check S9 with two current phasors."""
    p = FilterParameters()
    flux = np.linspace(-1,1,101)
    phasor = p.junction_1_current_a*np.exp(1j*np.pi*flux)+p.junction_2_current_a*np.exp(-1j*np.pi*flux)
    np.testing.assert_allclose(effective_critical_current(flux),abs(phasor),rtol=2e-15)
    np.testing.assert_allclose(squid_inductance([0,.5]),PHI0/(2*np.pi*np.array([.4e-6,.23e-6])),rtol=2e-15)
    assert np.all(squid_inductance(flux)>0)


@pytest.mark.parametrize("function", [effective_critical_current,squid_inductance,filter_frequency])
def test_flux_periodicity_and_even_symmetry(function):
    u = np.linspace(-.49,.49,53)
    np.testing.assert_allclose(function(u),function(u+1),rtol=3e-14)
    np.testing.assert_allclose(function(u),function(-u),rtol=3e-14)


def test_tuning_matches_independent_open_line_abcd_boundary():
    p = FilterParameters()
    for u in [0,.13,.31,.5]:
        ls = float(squid_inductance(u))
        def open_boundary(f):
            """Open output, unit voltage. Read off the input current."""
            theta=np.pi*f/(2*p.bare_frequency_hz)
            line=np.array([[np.cos(theta),1j*p.line_impedance_ohm*np.sin(theta)],
                           [1j*np.sin(theta)/p.line_impedance_ohm,np.cos(theta)]])
            series=np.array([[1,2j*np.pi*f*ls],[0,1]])
            return (line@series@line)[1,0].imag
        root=brentq(open_boundary,.1*p.bare_frequency_hz,p.bare_frequency_hz,xtol=1e-4)
        assert float(filter_frequency(u)) == pytest.approx(root,abs=.002)


def test_bare_limit_and_asymptotic_approximation():
    assert boundary_ratio(0) == 1
    ratios=np.array([1e-2,1e-3,1e-4])
    exact=boundary_ratio(ratios)
    error=abs(exact-1/(1+ratios))
    assert np.all(np.diff(error)<0)
    assert error[-1]<1e-11
    assert boundary_ratio(1e4)<.01


def test_exact_and_approximate_tuning_preserve_documented_discrepancy():
    """Keep the discrepancy between S6 and the measured endpoints."""
    exact=filter_frequency([.5,0])
    approx=filter_frequency([.5,0],approximation=True)
    np.testing.assert_allclose(exact,[6.182449511e9,7.123473926e9],atol=1)
    np.testing.assert_allclose(approx,[5.974231793e9,7.044951995e9],atol=1)
    assert np.all(exact>approx)
    assert exact[0]-REPORTED_FILTER_RANGE_HZ[0]>160e6
    assert exact[1]-REPORTED_FILTER_RANGE_HZ[1]>60e6


def test_root_accuracy_improves_with_tolerance():
    ratio=.456789
    residuals=[]
    for tol in [1e-3,1e-6,1e-13]:
        r=boundary_ratio(ratio,xtol=tol)
        residuals.append(abs(1/np.tan(np.pi*r/2)-np.pi*ratio*r/2))
    assert residuals[-1]<1e-12
    assert residuals[-1]<residuals[0]


def test_implicit_flux_derivative_matches_converging_finite_difference():
    u=.2345
    errors=[]
    expected=flux_sensitivity(u)
    for step in [1e-3,1e-4,1e-5]:
        estimate=(filter_frequency(u+step)-filter_frequency(u-step))/(2*step)
        errors.append(abs(estimate-expected))
    assert errors[2]<errors[1]<errors[0]
    assert errors[-1]/abs(expected)<2e-8
    np.testing.assert_allclose(flux_sensitivity([0,.5,1]),0,atol=1e-5)


def test_inverse_flux_uses_the_selected_monotonic_branch():
    for u in [0,.1,.3,.5]:
        f=float(filter_frequency(u))
        assert flux_for_frequency(f)==pytest.approx(u,abs=2e-12)
    assert flux_for_frequency(4.5e9) is None
    assert flux_for_frequency(8e9) is None


def test_symmetric_inverse_does_not_evaluate_the_singular_half_flux_endpoint():
    p=FilterParameters(junction_1_current_a=.2e-6,junction_2_current_a=.2e-6)
    for u in [0,.2,.45]:
        assert flux_for_frequency(float(filter_frequency(u,p)),p)==pytest.approx(u,abs=2e-12)


def test_published_linewidth_formula_and_readout_targets():
    """Check both S10 branches in Hz."""
    f=np.array([6.02e9,6.45e9,7e9,7.06e9])
    expected=20e6**2*150e6/((f-6.45e9)**2+(75e6)**2)
    np.testing.assert_allclose(effective_linewidth(f)/(2*np.pi),expected,rtol=2e-15)
    assert expected[1]==pytest.approx(10.6666666667e6)
    targets=linewidth_target_frequencies(DISPERSIVE_SPLITTING_RAD_S)
    np.testing.assert_allclose(targets,[6.257043676e9,6.642956324e9],atol=1)
    np.testing.assert_allclose(effective_linewidth(targets),DISPERSIVE_SPLITTING_RAD_S,rtol=2e-14)
    assert linewidth_target_frequencies(2*np.pi*20e6).size==0


def test_linewidth_zero_coupling_and_far_detuning_limits():
    """S10 falls as the inverse squared detuning."""
    p=ReadoutParameters()
    assert effective_linewidth(7e9,replace(p,coupling_rad_s=0))==0
    a=effective_linewidth(p.readout_hz+10e9)
    b=effective_linewidth(p.readout_hz+20e9)
    assert a/b==pytest.approx(4,rel=5e-5)


def test_linewidth_targets_exclude_nonpositive_physical_frequencies():
    """A small target can put the lower root below zero."""
    targets=linewidth_target_frequencies(2*np.pi)
    assert len(targets)==1 and targets[0]>0
    assert effective_linewidth(targets[0])==pytest.approx(2*np.pi,rel=1e-14)


def test_two_mode_matrix_hermiticity_and_closed_normal_modes():
    p=ReadoutParameters()
    matrix=closed_matrix([6.2e9,6.45e9,7e9])
    np.testing.assert_array_equal(matrix,np.swapaxes(matrix.conj(),-1,-2))
    delta=2*np.pi*(np.array([6.2e9,6.45e9,7e9])-p.readout_hz)
    expected=np.stack([delta/2-np.sqrt((delta/2)**2+p.coupling_rad_s**2),
                       delta/2+np.sqrt((delta/2)**2+p.coupling_rad_s**2)],axis=-1)
    np.testing.assert_allclose(np.linalg.eigvalsh(matrix),expected,atol=1e-6)


def test_open_poles_are_stable_and_obey_trace_and_characteristic_equation():
    p=ReadoutParameters()
    frequencies=np.linspace(6.02e9,7.06e9,1001)
    poles,weights=normal_modes(frequencies)
    delta=2*np.pi*(frequencies-p.readout_hz)
    assert np.all(poles.imag<0)
    assert np.all((weights>=0)&(weights<=1))
    np.testing.assert_allclose(poles.sum(axis=-1),delta-1j*p.filter_decay_rad_s/2,atol=2e-6)
    residual=poles*(poles-delta[:,None]+1j*p.filter_decay_rad_s/2)-p.coupling_rad_s**2
    assert np.max(abs(residual))/p.filter_decay_rad_s**2<1e-13


def test_exact_pole_linewidth_and_weak_coupling_convergence():
    p=ReadoutParameters()
    exact=p.filter_decay_rad_s/2-2*np.sqrt(p.filter_decay_rad_s**2/16-p.coupling_rad_s**2)
    assert readout_pole_linewidth(p.readout_hz)==pytest.approx(exact,rel=3e-15)
    assert exact/(2*np.pi)==pytest.approx(11.5571123e6,abs=1)
    errors=[]
    for g in [20e6,5e6,1e6]:
        case=replace(p,coupling_rad_s=2*np.pi*g)
        a=effective_linewidth(case.readout_hz,case)
        b=readout_pole_linewidth(case.readout_hz,case)
        errors.append(abs(a/b-1))
    assert errors[2]<errors[1]<errors[0]
    assert errors[2]<.0002


def test_uncoupled_poles_and_equal_mixing_are_handled_explicitly():
    p=replace(ReadoutParameters(),coupling_rad_s=0)
    assert readout_pole_linewidth(7e9,p)==0
    p=replace(p,coupling_rad_s=2*np.pi*80e6)
    with pytest.raises(ValueError,match="equally mixed"):
        readout_pole_linewidth(p.readout_hz,p)


def test_exceptional_point_does_not_acquire_a_spurious_readout_identity():
    p=ReadoutParameters(coupling_rad_s=2*np.pi*37.5e6)
    with pytest.raises(ValueError,match="equally mixed"):
        readout_pole_linewidth(p.readout_hz,p)


def test_susceptibility_matches_scalar_elimination_and_passive_identity():
    p=ReadoutParameters()
    probes=p.readout_hz+np.linspace(-40e6,40e6,401)
    ff=6.65e9
    response=susceptibility(probes,ff)
    rr=1/(-2j*np.pi*(probes-p.readout_hz)+p.coupling_rad_s**2/
          (p.filter_decay_rad_s/2-2j*np.pi*(probes-ff)))
    np.testing.assert_allclose(response[:,0,0],rr,rtol=1e-13,atol=1e-20)
    dagger=np.swapaxes(response.conj(),-1,-2)
    k=np.diag([0,p.filter_decay_rad_s])
    np.testing.assert_allclose(response+dagger,dagger@k@response,rtol=1e-11,atol=1e-19)


def test_susceptibility_uncoupled_damped_readout_is_a_lorentzian():
    p=replace(ReadoutParameters(),coupling_rad_s=0,readout_decay_rad_s=2*np.pi*1e6)
    f=np.array([p.readout_hz-.5e6,p.readout_hz,p.readout_hz+.5e6])
    response=susceptibility(f,7e9,p)[:,0,0]
    np.testing.assert_allclose(response,1/(p.readout_decay_rad_s/2-2j*np.pi*(f-p.readout_hz)),rtol=1e-15)
    np.testing.assert_allclose(abs(response[[0,2]])**2,abs(response[1])**2/2,rtol=1e-15)


def test_capacitance_helpers_require_explicit_physical_inputs():
    """The capacitances in this check of Eqs. S11 and S12 are synthetic."""
    g=capacitive_coupling(2e-15,1e-12,2e-12,6e9,7e9)
    assert g==pytest.approx(np.pi*2e-15*np.sqrt(6e9*7e9/(1e-12*2e-12)))
    assert output_decay(100e-15,1e-12,7e9,50)==pytest.approx((2*np.pi*7e9)**2*50*1e-26/1e-12)
    assert capacitive_coupling(0,1e-12,2e-12,6e9,7e9)==0


@pytest.mark.parametrize("invalid", [np.nan,np.inf,-np.inf])
def test_invalid_control_and_frequency_values_are_rejected(invalid):
    with pytest.raises(ValueError): filter_frequency(invalid)
    with pytest.raises(ValueError): effective_linewidth(invalid)
    with pytest.raises(ValueError): ReadoutParameters(readout_hz=invalid)


def test_bare_line_limit_for_sub_resolution_positive_inductance():
    ratios = np.array([0., 1e-30, 1e-20, 1e-9])
    frequencies = boundary_ratio(ratios)
    np.testing.assert_array_equal(frequencies[:3], np.ones(3))
    assert frequencies[-1] < 1
    assert frequencies[-1] == pytest.approx(1 - ratios[-1], rel=0, abs=2e-14)


def test_invalid_physical_parameters_and_singular_symmetric_bias():
    with pytest.raises(ValueError): FilterParameters(junction_1_current_a=-1)
    with pytest.raises(ValueError): ReadoutParameters(filter_decay_rad_s=0)
    with pytest.raises(ValueError): boundary_ratio(-1)
    symmetric=replace(FilterParameters(),junction_1_current_a=.2e-6,junction_2_current_a=.2e-6)
    with pytest.raises(ValueError): squid_inductance(.5,symmetric)


def read_rows(path):
    """Keep blank fields distinct from numerical zero."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    """Rebuild into a temporary directory."""
    destination = tmp_path_factory.mktemp("xiao_exports")
    comparison.run(destination)
    return destination


def test_mixed_sweep_keeps_both_poles_and_labels_only_the_resolved_readout():
    parameters = replace(ReadoutParameters(), coupling_rad_s=2*np.pi*50e6)
    mixed, detuned = comparison.linewidth_rows([parameters.readout_hz, 7e9], parameters)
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
        row, = comparison.linewidth_rows([7e9], case)
        assert row["s10_induced_linewidth_hz"] == 0
        assert row["readout_like_pole_linewidth_hz"] == pytest.approx(intrinsic_hz)
        assert row["relative_s10_minus_pole"] is None


def test_case_b_preserves_detuning_physics_and_marks_unreachable_branch():
    """Changing fr alone shifts both targets by the same amount."""
    _, points = comparison.adapted_case_rows(comparison.linewidth_rows(comparison.FILTER_GRID_HZ))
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
    context = comparison.existing_context_rows()
    assert len(context) == 5
    xiao = context[-1]
    assert xiao["screen_applicable"] is False
    for name in ("min_readout_band_power", "worst_candidate_attenuation_db", "passes_90_percent"):
        assert xiao[name] is None
    assert all(row["screen_applicable"] for row in context[:-1])
    _, points = comparison.adapted_case_rows(comparison.linewidth_rows(comparison.FILTER_GRID_HZ))
    assert all(row["two_port_screen_applicable"] is False for row in points)
    assert all(row["two_port_transmitted_power"] is None for row in points)


def test_independent_control_coordinates_do_not_assert_shared_tracking():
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
    """Check phase and units of the CSV against the analytical inverse."""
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
    rows = read_rows(regenerated / "xiao_tunable/paper_reproduction/linewidth_frequency.csv")
    for row in rows:
        detuning = float(row["filter_hz"]) - float(row["readout_hz"])
        expected_hz = (20e6)**2*150e6/(detuning**2+(75e6)**2)
        assert float(row["s10_induced_linewidth_hz"]) == pytest.approx(expected_hz, rel=3e-15)
        total = sum(float(row[f"mode_{m}_linewidth_hz"]) for m in range(2))
        assert total == pytest.approx(150e6, rel=3e-14)
        assert all(float(row[f"mode_{m}_linewidth_hz"]) > 0 for m in range(2))


def test_exported_flux_curve_satisfies_the_published_boundary(regenerated):
    """Check S6 directly."""
    rows = read_rows(regenerated / "xiao_tunable/paper_reproduction/flux_tuning.csv")
    line_inductance = np.sqrt(464e-9/203e-12)/(2*9.3e9)
    for row in rows:
        r = float(row["exact_s6_frequency_hz"])/9.3e9
        ratio = float(row["squid_inductance_h"])/line_inductance
        assert abs(1/np.tan(np.pi*r/2) - np.pi*ratio*r/2) < 2e-12
    assert float(rows[0]["exact_s6_frequency_hz"]) == float(rows[-1]["exact_s6_frequency_hz"])


def test_coupling_sweep_keeps_detuning_fixed_and_has_quadratic_s10_scaling(regenerated):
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
    csv_paths = sorted(regenerated.rglob("*.csv"))
    assert len(csv_paths) == 10
    assert len(list(regenerated.rglob("*.png"))) == 8
    for path in csv_paths:
        delivered = Path(__file__).resolve().parents[1] / "results" / path.relative_to(regenerated)
        assert delivered.read_bytes() == path.read_bytes(), str(delivered)
    rows = read_rows(regenerated / "comparisons/xiao_vs_existing/existing_two_port_context.csv")
    assert rows[-1]["passes_90_percent"] == ""
    assert rows[-1]["min_readout_band_power"] == ""
    points = read_rows(regenerated / "comparisons/xiao_vs_existing/case_operating_points.csv")
    assert points[4]["within_reported_filter_span"] == "False"
    assert points[4]["s6_flux_phi0"] == ""
