"""Independent checks of the bounded static Xiao model and its approximations."""

from dataclasses import replace
import numpy as np
import pytest
from scipy.constants import h, e
from scipy.optimize import brentq

from filters.xiao_tunable.parameters import (
    FilterParameters, ReadoutParameters, PHI0, REPORTED_FILTER_RANGE_HZ,
    DISPERSIVE_SPLITTING_RAD_S,
)
from filters.xiao_tunable.model import (
    effective_critical_current, squid_inductance, boundary_ratio, filter_frequency,
    flux_sensitivity, flux_for_frequency, effective_linewidth, linewidth_target_frequencies,
    closed_matrix, normal_modes, readout_pole_linewidth, susceptibility,
    capacitive_coupling, output_decay,
)


def test_published_parameter_transcription_and_unit_conversion():
    """Check Table S1/S2 and the approximate coupling quoted in supplement III."""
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
    """Separate the table's length-unit ambiguity from its electrical mode prediction."""
    p = FilterParameters()
    assert p.line_impedance_ohm == pytest.approx(47.809144373, rel=2e-10)
    assert p.length_m == pytest.approx(.005539620918, rel=2e-10)
    assert p.total_line_inductance_h == pytest.approx(p.length_m*p.inductance_per_m)
    scaled = replace(p, inductance_per_m=p.inductance_per_m*100,
                     capacitance_per_m=p.capacitance_per_m*100)
    assert scaled.length_m == pytest.approx(p.length_m/100)
    np.testing.assert_allclose(filter_frequency([0,.2,.5],scaled),filter_frequency([0,.2,.5],p),rtol=1e-14)


def test_asymmetric_squid_equilibrium_curvature_and_endpoints():
    """Compare S9 with the magnitude of the two Josephson-current phasors."""
    p = FilterParameters()
    flux = np.linspace(-1,1,101)
    phasor = p.junction_1_current_a*np.exp(1j*np.pi*flux)+p.junction_2_current_a*np.exp(-1j*np.pi*flux)
    np.testing.assert_allclose(effective_critical_current(flux),abs(phasor),rtol=2e-15)
    np.testing.assert_allclose(squid_inductance([0,.5]),PHI0/(2*np.pi*np.array([.4e-6,.23e-6])),rtol=2e-15)
    assert np.all(squid_inductance(flux)>0)


@pytest.mark.parametrize("function", [effective_critical_current,squid_inductance,filter_frequency])
def test_flux_periodicity_and_even_symmetry(function):
    """Check the periodic, even response without imposing the old notch's flux cutoff."""
    u = np.linspace(-.49,.49,53)
    np.testing.assert_allclose(function(u),function(u+1),rtol=3e-14)
    np.testing.assert_allclose(function(u),function(-u),rtol=3e-14)


def test_tuning_matches_independent_open_line_abcd_boundary():
    """Find open-open resonance from a separate line/series-inductor ABCD cascade."""
    p = FilterParameters()
    for u in [0,.13,.31,.5]:
        ls = float(squid_inductance(u))
        def open_boundary(f):
            """Read the current induced at an open input by an open output voltage."""
            theta=np.pi*f/(2*p.bare_frequency_hz)
            line=np.array([[np.cos(theta),1j*p.line_impedance_ohm*np.sin(theta)],
                           [1j*np.sin(theta)/p.line_impedance_ohm,np.cos(theta)]])
            series=np.array([[1,2j*np.pi*f*ls],[0,1]])
            return (line@series@line)[1,0].imag
        root=brentq(open_boundary,.1*p.bare_frequency_hz,p.bare_frequency_hz,xtol=1e-4)
        assert float(filter_frequency(u)) == pytest.approx(root,abs=.002)


def test_bare_limit_and_asymptotic_approximation():
    """Recover the bare resonator and the first-order small-inductance expansion."""
    assert boundary_ratio(0) == 1
    ratios=np.array([1e-2,1e-3,1e-4])
    exact=boundary_ratio(ratios)
    error=abs(exact-1/(1+ratios))
    assert np.all(np.diff(error)<0)
    assert error[-1]<1e-11
    assert boundary_ratio(1e4)<.01


def test_exact_and_approximate_tuning_preserve_documented_discrepancy():
    """Keep the printed-parameter prediction distinct from measured endpoint bounds."""
    exact=filter_frequency([.5,0])
    approx=filter_frequency([.5,0],approximation=True)
    np.testing.assert_allclose(exact,[6.182449511e9,7.123473926e9],atol=1)
    np.testing.assert_allclose(approx,[5.974231793e9,7.044951995e9],atol=1)
    assert np.all(exact>approx)
    assert exact[0]-REPORTED_FILTER_RANGE_HZ[0]>160e6
    assert exact[1]-REPORTED_FILTER_RANGE_HZ[1]>60e6


def test_root_accuracy_improves_with_tolerance():
    """Check the root residual rather than claiming a plotting grid sets frequency precision."""
    ratio=.456789
    residuals=[]
    for tol in [1e-3,1e-6,1e-13]:
        r=boundary_ratio(ratio,xtol=tol)
        residuals.append(abs(1/np.tan(np.pi*r/2)-np.pi*ratio*r/2))
    assert residuals[-1]<1e-12
    assert residuals[-1]<residuals[0]


def test_implicit_flux_derivative_matches_converging_finite_difference():
    """Independently check the control sensitivity and its sweet-spot zeros."""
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
    """Return reachable biases without pretending the full curve is one-to-one."""
    for u in [0,.1,.3,.5]:
        f=float(filter_frequency(u))
        assert flux_for_frequency(f)==pytest.approx(u,abs=2e-12)
    assert flux_for_frequency(4.5e9) is None
    assert flux_for_frequency(8e9) is None


def test_symmetric_inverse_does_not_evaluate_the_singular_half_flux_endpoint():
    """Allow reachable symmetric test cases while preserving the forward singularity guard."""
    p=FilterParameters(junction_1_current_a=.2e-6,junction_2_current_a=.2e-6)
    for u in [0,.2,.45]:
        assert flux_for_frequency(float(filter_frequency(u,p)),p)==pytest.approx(u,abs=2e-12)


def test_published_linewidth_formula_and_readout_targets():
    """Check S10 independently in ordinary-frequency units and solve both branches."""
    f=np.array([6.02e9,6.45e9,7e9,7.06e9])
    expected=20e6**2*150e6/((f-6.45e9)**2+(75e6)**2)
    np.testing.assert_allclose(effective_linewidth(f)/(2*np.pi),expected,rtol=2e-15)
    assert expected[1]==pytest.approx(10.6666666667e6)
    targets=linewidth_target_frequencies(DISPERSIVE_SPLITTING_RAD_S)
    np.testing.assert_allclose(targets,[6.257043676e9,6.642956324e9],atol=1)
    np.testing.assert_allclose(effective_linewidth(targets),DISPERSIVE_SPLITTING_RAD_S,rtol=2e-14)
    assert linewidth_target_frequencies(2*np.pi*20e6).size==0


def test_linewidth_zero_coupling_and_far_detuning_limits():
    """Check zero coupling and the inverse-square detuning dependence of S10."""
    p=ReadoutParameters()
    assert effective_linewidth(7e9,replace(p,coupling_rad_s=0))==0
    a=effective_linewidth(p.readout_hz+10e9)
    b=effective_linewidth(p.readout_hz+20e9)
    assert a/b==pytest.approx(4,rel=5e-5)


def test_linewidth_targets_exclude_nonpositive_physical_frequencies():
    """A very low target can put the lower algebraic branch below zero frequency."""
    targets=linewidth_target_frequencies(2*np.pi)
    assert len(targets)==1 and targets[0]>0
    assert effective_linewidth(targets[0])==pytest.approx(2*np.pi,rel=1e-14)


def test_two_mode_matrix_hermiticity_and_closed_normal_modes():
    """Compare the closed-system eigenfrequencies with the quadratic formula."""
    p=ReadoutParameters()
    matrix=closed_matrix([6.2e9,6.45e9,7e9])
    np.testing.assert_array_equal(matrix,np.swapaxes(matrix.conj(),-1,-2))
    delta=2*np.pi*(np.array([6.2e9,6.45e9,7e9])-p.readout_hz)
    expected=np.stack([delta/2-np.sqrt((delta/2)**2+p.coupling_rad_s**2),
                       delta/2+np.sqrt((delta/2)**2+p.coupling_rad_s**2)],axis=-1)
    np.testing.assert_allclose(np.linalg.eigvalsh(matrix),expected,atol=1e-6)


def test_open_poles_are_stable_and_obey_trace_and_characteristic_equation():
    """Verify damping signs, energy/amplitude factors, and both complex roots."""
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
    """Keep the full pole result distinct from its weak-coupling S10 approximation."""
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
    """Recover the undamped readout mode and avoid assigning identity at equal mixing."""
    p=replace(ReadoutParameters(),coupling_rad_s=0)
    assert readout_pole_linewidth(7e9,p)==0
    p=replace(p,coupling_rad_s=2*np.pi*80e6)
    with pytest.raises(ValueError,match="equally mixed"):
        readout_pole_linewidth(p.readout_hz,p)


def test_exceptional_point_does_not_acquire_a_spurious_readout_identity():
    """Reject resonant coalescing poles despite small numerical participation errors."""
    p=ReadoutParameters(coupling_rad_s=2*np.pi*37.5e6)
    with pytest.raises(ValueError,match="equally mixed"):
        readout_pole_linewidth(p.readout_hz,p)


def test_susceptibility_matches_scalar_elimination_and_passive_identity():
    """Check the complex response without mislabeling it as two-port transmission."""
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
    """Use an explicitly supplied intrinsic linewidth to check the zero-coupling response."""
    p=replace(ReadoutParameters(),coupling_rad_s=0,readout_decay_rad_s=2*np.pi*1e6)
    f=np.array([p.readout_hz-.5e6,p.readout_hz,p.readout_hz+.5e6])
    response=susceptibility(f,7e9,p)[:,0,0]
    np.testing.assert_allclose(response,1/(p.readout_decay_rad_s/2-2j*np.pi*(f-p.readout_hz)),rtol=1e-15)
    np.testing.assert_allclose(abs(response[[0,2]])**2,abs(response[1])**2/2,rtol=1e-15)


def test_capacitance_helpers_require_explicit_physical_inputs():
    """Verify S11 and S12 using synthetic test values, not invented device defaults."""
    g=capacitive_coupling(2e-15,1e-12,2e-12,6e9,7e9)
    assert g==pytest.approx(np.pi*2e-15*np.sqrt(6e9*7e9/(1e-12*2e-12)))
    assert output_decay(100e-15,1e-12,7e9,50)==pytest.approx((2*np.pi*7e9)**2*50*1e-26/1e-12)
    assert capacitive_coupling(0,1e-12,2e-12,6e9,7e9)==0


@pytest.mark.parametrize("invalid", [np.nan,np.inf,-np.inf])
def test_invalid_control_and_frequency_values_are_rejected(invalid):
    """Reject nonfinite sweep points instead of exporting plausible-looking NaNs."""
    with pytest.raises(ValueError): filter_frequency(invalid)
    with pytest.raises(ValueError): effective_linewidth(invalid)
    with pytest.raises(ValueError): ReadoutParameters(readout_hz=invalid)


def test_bare_line_limit_for_sub_resolution_positive_inductance():
    """Positive series inductance approaches the bare mode continuously from below."""
    ratios = np.array([0., 1e-30, 1e-20, 1e-9])
    frequencies = boundary_ratio(ratios)
    np.testing.assert_array_equal(frequencies[:3], np.ones(3))
    assert frequencies[-1] < 1
    assert frequencies[-1] == pytest.approx(1 - ratios[-1], rel=0, abs=2e-14)


def test_invalid_physical_parameters_and_singular_symmetric_bias():
    """Reject negative circuit values and zero restoring curvature at half flux."""
    with pytest.raises(ValueError): FilterParameters(junction_1_current_a=-1)
    with pytest.raises(ValueError): ReadoutParameters(filter_decay_rad_s=0)
    with pytest.raises(ValueError): boundary_ratio(-1)
    symmetric=replace(FilterParameters(),junction_1_current_a=.2e-6,junction_2_current_a=.2e-6)
    with pytest.raises(ValueError): squid_inductance(.5,symmetric)
