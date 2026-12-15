"""Check bath impedances, mode poles and where the power goes."""
import numpy as np
import pytest
from scipy.constants import e, h, hbar
from scipy.linalg import eig

from connected_system.circuit import (
    Circuit, bath_impedance, inverse_lj, notch_frequency, terminated_bath, TAU,
)
from connected_system.loss import _budget, _limits, _shunt, contact_load
from connected_system.nonlinear import branch_participation, peak_phase_per_vrms
from connected_system.redesign import candidates
from filters.cpw import Branch, PHI_REDUCED
from filters.yan import build_network, electrical_lengths
from models.transmon import state, calibrate


def passive_poles(c, fq, resistance=50.):
    """Direct quadratic nodal eigenproblem det(s² C+s G+K)=0 in three physical nodes."""
    cap = np.array([[c.cq_f, -c.cg_f, 0], [-c.cg_f, c.cr_f, -c.ce_f],
                    [0, -c.ce_f, c.ce_f]]) / c.cr_f
    scale = 2*np.pi*c.fr_hz
    inverse_l = np.diag([(2*np.pi*fq)**2*c.cq_f, 1/c.lr_h, 0]) / (scale**2*c.cr_f)
    conductance = np.diag([0, c.gint_s, 1/resistance]) / (scale*c.cr_f)
    zero, identity = np.zeros((3, 3)), np.eye(3)
    poles = eig(np.block([[zero, identity], [-inverse_l, -conductance]]),
                np.block([[identity, zero], [zero, cap]]), right=False)
    physical = poles[poles.imag > 1e-8]
    return np.sort_complex((physical.imag + 1j*physical.real)*c.fr_hz)


def test_targets_and_external_capacitance_bookkeeping():
    c = Circuit.from_targets(1.13)
    assert c.g_hz(1.13) == pytest.approx(100e6)
    assert c.fr_hz == pytest.approx(7e9)
    assert e**2/(2*h*c.cq_f) == pytest.approx(250e6)
    loaded = c.with_external_cap(c.ce_f*1.5)
    assert loaded.cr_f - loaded.ce_f == pytest.approx(c.cr_f - c.ce_f)
    assert loaded.lr_h == c.lr_h and loaded.fr_hz < c.fr_hz


def test_no_filter_poles_against_full_physical_circuit():
    c = Circuit.from_targets(1.13, kappa_int_hz=.1e6)
    for fq in (4.5e9, 5e9, 5.5e9):
        exact = passive_poles(c, fq)
        assert len(exact) == 2
        for j, readout in enumerate([False, True]):
            pole = c.pole(fq, readout=readout)
            assert pole.real == pytest.approx(exact[j].real, abs=.003, rel=0)
            assert pole.imag == pytest.approx(exact[j].imag, abs=.001, rel=0)
        ro = c.readout(fq)
        assert ro["valid"] and .95 < ro["participation"] < 1.01
        assert ro["kappa_ext_hz"] + ro["kappa_int_hz"] == pytest.approx(ro["kappa_hz"])
        assert ro["kappa_hz"] == pytest.approx(-2*exact[1].imag, rel=5e-5)
        assert ro["fr_hz"] == pytest.approx(exact[1].real, rel=1e-6)


def test_zero_coupling_external_and_internal_loss_channels():
    for c in [Circuit.from_targets(1., g_hz=0), Circuit.from_targets(1., kappa_ext_hz=0)]:
        result = c.decay(5e9, 1.)
        assert result["gamma_ext_s"] == 0 and np.isinf(result["t1_s"])
    c = Circuit.from_targets(1., kappa_ext_hz=0, kappa_int_hz=.1e6)
    assert c.decay(5e9,1.)["gamma_int_s"] > 0
    ro = c.readout(5e9)
    assert ro["valid"] and ro["kappa_ext_hz"] == 0 and ro["kappa_int_hz"] > 0
    with pytest.raises(ValueError):
        c.decay(5e9, 1., -50.)


def test_flat_environment_dispersive_limit_and_scaling():
    # |g|, kappa << |Delta| << fr: the capacitor-coupled bath is locally flat.
    # Across the research band's much larger detunings, this last limit is lost.
    c = Circuit.from_targets(1., g_hz=5e4, kappa_ext_hz=5e4)
    ratio = []
    for detuning in (80e6, 40e6, 20e6):
        result = c.decay(c.fr_hz-detuning, 1.)
        ratio.append(result["gamma_ext_s"]/result["gamma_flat_s"])
    assert ratio[0] < ratio[1] < ratio[2] < 1
    assert ratio[-1] == pytest.approx(1, rel=.012)
    a = c.decay(5e9, 1.)
    b = Circuit.from_targets(1., g_hz=5e4, kappa_ext_hz=1e5).decay(5e9,1.)
    assert b["gamma_ext_s"]/a["gamma_ext_s"] == pytest.approx(2, rel=.001)
    assert c.decay(4.5e9,1.)["gamma_ext_s"] < a["gamma_ext_s"]


def test_energy_dissipation_and_weak_loading_at_qubit_pole():
    fq = 5e9
    c = Circuit.from_targets(1.12, g_hz=5e6, kappa_int_hz=.1e6)
    harmonic_n01 = np.sqrt(h*fq*c.cq_f/(8*e**2))
    result = c.decay(fq, harmonic_n01)
    pole = passive_poles(c, fq)[0]
    assert result["gamma_ext_s"] == pytest.approx(result["gamma_harmonic_s"])
    assert result["gamma_ext_s"] + result["gamma_int_s"] == pytest.approx(-4*np.pi*pole.imag, rel=.002)
    assert result["delta_q_hz"] == pytest.approx(pole.real-fq, rel=.001)
    assert result["y_env_s"].real/c.cq_f == pytest.approx(-4*np.pi*pole.imag, rel=.002)


@pytest.mark.parametrize("fq", [4.5e9, 5e9, 5.5e9])
def test_internal_loss_against_quantized_two_node_circuit(fq):
    """Short the output tee. Quantize the exact inverse C and use current-noise Fermi's rule."""

    q = calibrate()
    c = Circuit.from_targets(state(q, q.inverse(5e9)).n01, kappa_int_hz=.1e6)
    s = state(q, q.inverse(fq), levels=11)
    n = s.charge
    # Qr is the real Fock quadrature, with conjugate flux proportional to i(a†−a).
    a = np.diag(np.sqrt(np.arange(1, 7)), 1)
    x = a + a.T
    v = c.cg_f**2/(c.cq_f*c.cr_f)
    H = np.diag((s.levels_hz[:, None] + c.fr_hz*np.arange(7)).ravel())
    H += v/(1-v)*(np.kron(4*q.ec*(n@n), np.eye(7)) +
                  np.kron(np.eye(len(n)), c.fr_hz/4*(x@x)))
    H += c.g_hz(s.n01)/((1-v)*s.n01)*np.kron(n, x)
    energies, vectors = np.linalg.eigh(H)
    ground, excited = np.argmax(abs(vectors[[0, 7]])**2, axis=1)
    transition = energies[excited] - energies[ground]
    flux_zpf = np.sqrt(hbar/(4*np.pi*c.cr_f*c.fr_hz))
    flux_01 = flux_zpf*(vectors[:, ground] @ np.kron(np.eye(len(n)), a-a.T) @ vectors[:, excited])
    rate = 2*c.gint_s*(2*np.pi*transition)*abs(flux_01)**2/hbar
    linear = c.qubit_mode(fq, s.n01, bath=lambda f: 0.)
    assert rate == pytest.approx(linear["gamma_int_s"], rel=2.1e-4)
    # The single-transition susceptibility omits a small anharmonic vacuum shift.
    assert 0 < linear["fq_loaded_hz"] - transition < 110e3


@pytest.mark.parametrize("kind,delay", [("lc", 0.), ("cpw", 3.8e-12)])
def test_shunt_driving_point_matches_two_port(kind, delay):
    f = np.linspace(4.2e9, 7.4e9, 161)
    params = dict(coupling_f=132e-15, parallel_f=28e-15, delay_s=delay,
                  line_ohm=41., series_h=90e-12)
    peak_lj = inverse_lj(kind, 5.5e9, **params)
    b = Branch(lj0_h=peak_lj, **params)
    for flux in [0., .2, .31]:
        z = bath_impedance(kind, f, b.junction_h(flux), **params)
        s11, s21 = b.scattering(f, flux)
        np.testing.assert_allclose(z, 50 * (1 + s11) / (1 - s11), atol=1e-12)
        np.testing.assert_allclose(z.real, 50 * abs(s21 / (1 - s11))**2, atol=1e-12)
        assert np.all(z.real >= 0)


def test_adapted_yan_driving_point_matches_matched_scattering():
    f = np.linspace(4.3e9, 7.6e9, 125)
    network = build_network(f, center_hz=7e9, bandwidth_hz=600e6)
    s11, s21 = network.s[:, 0, 0], network.s[:, 1, 0]
    z = bath_impedance("yan", f)
    np.testing.assert_allclose(z, 50 * (1 + s11) / (1 - s11), atol=2e-10)
    np.testing.assert_allclose(z.real, 50 * abs(s21 / (1 - s11))**2, rtol=3e-12)
    # Locally analytic exp(+iwt) response, Cauchy-Riemann derivative.
    d = 200.
    dz_real = (bath_impedance("yan", f+d) - bath_impedance("yan", f-d)) / (2*d)
    dz_imag = (bath_impedance("yan", f+1j*d) - bath_impedance("yan", f-1j*d)) / (2j*d)
    np.testing.assert_allclose(dz_real, dz_imag, atol=1e-15, rtol=2e-7)


def test_complex_lc_load_open_and_first_short():
    lj, cp, cs = 4e-9, 50e-15, 150e-15
    w = 2*np.pi*(7e9+1j*8e6)
    branch = 1/(1/(1j*w*lj) + 1j*w*cp) + 1/(1j*w*cs)
    np.testing.assert_allclose(bath_impedance("lc", w/(2*np.pi), lj, parallel_f=cp),
                               1/(1/50 + 1/branch), atol=1e-13)
    plasma = 1/(2*np.pi*np.sqrt(lj*cp))
    np.testing.assert_allclose(bath_impedance("lc", plasma, lj, parallel_f=cp), 50., atol=1e-12)
    target = notch_frequency("lc", lj, parallel_f=cp)
    assert abs(bath_impedance("lc", target, lj, parallel_f=cp)) < 1e-12
    np.testing.assert_array_equal(bath_impedance("none", [target, plasma]), [50., 50.])


def test_vectorized_fundamental_inverse_with_finite_cp_and_coil():
    f = np.linspace(4.5e9, 5.5e9, 31)
    params = dict(parallel_f=40e-15, line_ohm=70., series_h=250e-12, delay_s=5e-12)
    lj = inverse_lj("cpw", f, **params)
    np.testing.assert_allclose(notch_frequency("cpw", lj, **params), f, atol=3e-5, rtol=0)
    assert np.max(abs(bath_impedance("cpw", f, lj, **params))) < 5e-13
    with pytest.raises(ValueError, match="unreachable"):
        inverse_lj("cpw", f, delay_s=60e-12)


def test_branch_magnetic_participation_and_connected_drive():
    geo = dict(coupling_f=120e-15, series_h=200e-12, delay_s=2e-12, line_ohm=70., parallel_f=40e-15)
    lj = np.array([3., 7.])*1e-9
    fn = notch_frequency("cpw", lj, **geo)
    p = branch_participation(fn, lj, geo)
    assert np.all((p > 0) & (p < 1))
    eps = 1e-5
    upper = notch_frequency("cpw", lj*np.exp(eps), **geo)
    lower = notch_frequency("cpw", lj*np.exp(-eps), **geo)
    np.testing.assert_allclose(p, -np.log(upper/lower)/eps, rtol=2e-9)
    lump = dict(geo, delay_s=0, series_h=0)
    np.testing.assert_allclose(branch_participation(notch_frequency("lc", lj, **lump), lj, lump), 1.)
    fr, ce = 7.02e9, 11.5e-15
    b = Branch(lj0_h=lj[0], **geo)
    s11, s21 = b.scattering(fr, 0)
    z = 50*(1+s11)/(1-s11)
    tee_per_readout = z/(z+1/(1j*2*np.pi*fr*ce))
    ij_per_vr = b.junction_current_per_volt(fr, 0)*tee_per_readout/s21
    np.testing.assert_allclose(peak_phase_per_vrms(fr, lj[0], geo, ce),
                               np.sqrt(2.)*abs(ij_per_vr)*lj[0]/PHI_REDUCED)


def test_dielectric_and_ohmic_power_equal_at_reference_only():
    c = Circuit.from_targets(1.12)
    ohmic = _shunt(c, c, 5e3, "constant_G")
    dielectric = _shunt(c, c, 5e3, "dielectric")
    f = np.array([4.5e9, 5.5e9, 7e9])
    np.testing.assert_allclose(ohmic.internal_conductance(f), 5e3*TAU*c.cr_f)
    np.testing.assert_allclose(dielectric.internal_conductance(f)/ohmic.gint_s, f/7e9)
    for device in (ohmic, dielectric):
        mode = device.qubit_mode(f[:2], 1.12)
        w = TAU*mode["fq_loaded_hz"]
        g_line = (w*c.ce_f)**2*50/(1+(w*c.ce_f*50)**2)
        np.testing.assert_allclose(mode["gamma_int_s"]/mode["gamma_ext_s"],
                                   device.internal_conductance(w/TAU)/g_line, rtol=2e-14)
    with pytest.raises(ValueError):
        _shunt(c, c, -1., "constant_G")


@pytest.mark.parametrize("kind", ["cpw", "yan"])
def test_contact_partition_against_complex_impedance_and_poles(kind):
    q = calibrate()
    s = state(q, [0., q.inverse(5e9), q.inverse(4.5e9)])
    c = Circuit.from_targets(s.n01[1], kappa_int_hz=5e3)
    geometry = (dict(parallel_f=100e-15, series_h=.1e-9, line_ohm=35.,
                     delay_s=10e-12, coupling_f=600e-15) if kind=="cpw" else {})
    lj = inverse_lj("cpw", s.fq_hz+5e6, **geometry)
    for resistance in (0., .0001, .01, .1):
        def bath(f):
            return contact_load(kind, f, lj, resistance, geometry=geometry)[0]
        z, line, ground = contact_load(kind, s.fq_hz, lj, resistance, geometry=geometry)
        assert np.all(line >= 0) and np.all(ground >= 0)
        # Complex arguments take the direct voltage/current path, without
        # reconstructing the real part from individually dissipated powers.
        np.testing.assert_allclose(bath(s.fq_hz+0j).real, line+ground, rtol=2e-9, atol=1e-16)
        if not resistance:
            np.testing.assert_allclose(z, bath_impedance(kind, s.fq_hz, lj, **geometry),
                                       atol=1e-12, rtol=1e-12)
            assert np.all(ground == 0)
        rates = _budget(c, s, kind, lj, resistance, geometry=geometry)
        pole = c.pole(s.fq_hz, bath, readout=False, n01=s.n01)
        np.testing.assert_allclose(sum(rates), -4*np.pi*pole.imag, rtol=1e-7)


def test_yan_deep_stopband_vs_forward_abcd_transfer():
    """Calculate the far-end power from the chain current for a 1 V rms termination."""
    stubs, lines = electrical_lengths(7e9, 600e6)
    for f in [4.5e9, 5e9, 5.5e9]:
        for resistance in (0., 1e-3):
            chain = np.eye(2)
            for i, angle in enumerate(stubs*f/7e9):
                t = 1j*np.tan(angle)
                y = (1+resistance*t/50)/(resistance+50*t)
                chain = chain @ [[1, 0], [y, 1]]
                if i < len(lines):
                    theta = lines[i]*f/7e9
                    c, s = np.cos(theta), 1j*np.sin(theta)
                    chain = chain @ [[c, 50*s], [s/50, c]]
            current = (chain @ [1., 1/50])[1]
            _, line, _ = contact_load("yan", f, None, resistance)
            assert line == pytest.approx(1/(50*abs(current)**2), rel=2e-13, abs=0.)


def test_internal_threshold_recomputed_on_other_side_of_boundary():
    q = calibrate()
    uq = np.linspace(0., q.inverse(4.5e9), 65)
    s = state(q, uq)
    c = Circuit.from_targets(state(q, q.inverse(5e9)).n01)
    lj = inverse_lj("cpw", 5.499635e9)/np.cos(np.pi*1.02418*uq)
    row, = _limits(c, c, s, "cpw", lj, "constant_G", [.01])
    limit = row["max_internal_width_hz"]
    assert 5000 < limit < 5500
    for factor in (.999, 1.001):
        device = _shunt(c, c, limit*factor, "constant_G")
        result = device.qubit_mode(s.fq_hz, s.n01, terminated_bath("cpw", lj))
        rate = np.max(result["gamma_ext_s"] + result["gamma_int_s"])
        assert (rate > 100) == (factor > 1)


def test_redesign_lifetime_budget_over_bias_and_mesh_refinement():
    """Check the small-signal series equivalent before any pump or cell disorder."""
    q = calibrate()
    designs = candidates()
    base = Circuit.from_targets(state(q, q.inverse(5e9)).n01)
    uq = np.linspace(0., q.inverse(4.5e9), 2049)
    s = state(q, uq)
    for width in (0., 5e3, 1e4):
        outputs = []
        for name in ("single", "array"):
            d = designs[name]
            c = _shunt(d.circuit, base, width, "constant_G")
            rates = _budget(c, s, "cpw", d.inductance(uq), 0., geometry=d.geometry)
            outputs.append(sum(rates))
        np.testing.assert_allclose(*outputs, rtol=1e-13)
        fine = 1/np.max(outputs[0])
        assert 1/np.max(outputs[0][::8]) == pytest.approx(fine, rel=1e-4)
        assert (fine >= .01) == (width <= 5e3)
