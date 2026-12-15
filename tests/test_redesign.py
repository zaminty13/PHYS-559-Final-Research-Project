"""Geometry, array loading, vacuum shifts and driven filter response."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.constants import h, hbar, e
from scipy.integrate import quad
from scipy.linalg import eigvalsh

from connected_system.circuit import branch_terms, terminated_bath
from connected_system.fabrication import driven_corners
from connected_system.nonlinear import (
    cell_variance, driven_rates, filter_pole, junction_port, projected_cosine,
    vacuum_variance,
)
from connected_system.redesign import (
    candidates, chain_load, control_windows, higher_zero, internal_mode_hz, local_scales,
    pareto,
)
from connected_system.resonances import three_photon_gap
from connected_system.study import evaluate
from filters.cpw import PHI_REDUCED
from models.transmon import state, calibrate, charge_chi_hz


@pytest.fixture(scope="module")
def designs():
    return candidates()


def test_matched_designs_preserve_shunts_and_band(designs):
    q = calibrate()
    uq = np.linspace(0., q.inverse(4.5e9),1025)
    u5 = q.inverse(5e9)
    s = state(q,uq)
    s5 = state(q,u5)
    ref = designs["single"].circuit
    for d in designs.values():
        c = d.circuit
        assert (c.cr_f-c.ce_f)==pytest.approx(ref.cr_f-ref.ce_f,abs=1e-25)
        anchor = evaluate(c,"cpw",s5,d.inductance(u5),geometry=d.geometry)
        assert anchor["kappa_ext_hz"] == pytest.approx(5.01152e6,abs=10)
        y = evaluate(c,"cpw",s,d.inductance(uq),geometry=d.geometry)
        assert min(y["t1_s"]) > .01 and np.all(y["readout_ok"])
        assert np.min(y["gamma_ext_s"]) >= 0
        if d is designs["single_800"]:
            assert min(y["t1_s"]) == pytest.approx(.19667,rel=1e-3)
        elif d is not designs["original_40fF"]:
            assert min(y["t1_s"]) == pytest.approx(.251755,rel=1e-4)
        with pytest.raises(ValueError):
            d.inductance(.49)


def test_series_cosine_and_modal_capacitance(designs):
    single = designs["single"]
    d = replace(single,geometry=dict(single.geometry,delay_s=0.))
    cap = d.geometry["coupling_f"]+d.geometry["parallel_f"]
    for n in (1,2,4,8,16):
        mode = local_scales(replace(d,count=n),.2)
        # A clamped lumped circuit has exactly one bright charge coordinate.
        assert mode["modal_cell_cap_f"] == pytest.approx(n*n*cap,abs=1e-22)
        assert mode["kerr_hz"] == pytest.approx(-e**2/(2*h*cap*n*n))
        omega = 2*np.pi*mode["notch_hz"]
        zpf = np.sqrt(hbar/(2*cap*omega))/PHI_REDUCED
        assert n*mode["phase_zpf_rad"] == pytest.approx(zpf)
        # Fit the summed cell cosines to order six in total phase.
        x = np.linspace(-.12,.12,81)
        energy = n*mode["cell_ej_hz"]*(2*np.sin(x/(2*n))**2)
        model = np.polynomial.polynomial.polyfit(x,energy,6)
        assert 12*model[4]*zpf**4 == pytest.approx(mode["kerr_hz"],rel=1e-6)


@pytest.mark.parametrize("n",[2,4,8,16])
def test_internal_modes_and_array_loading(designs,n):
    d = replace(designs["single"],count=n)
    lj = d.inductance(.23)
    cp = d.geometry["parallel_f"]
    cap = 5e-15
    incidence = np.diff(np.eye(n+1),axis=0)[:,1:-1]
    laplacian = incidence.T@incidence
    omega2 = eigvalsh(n*laplacian/lj, n*cp*laplacian+cap*np.eye(n-1))
    assert np.sqrt(omega2[0])/(2*np.pi) == pytest.approx(internal_mode_hz(n,lj,cp,cap))
    f = np.linspace(4.e9,19e9,321)
    np.testing.assert_allclose(chain_load(d,lj,0.)(f),
                               terminated_bath("cpw",lj,**d.geometry)(f),atol=1e-11)
    actual = chain_load(d,lj,cap)(f)
    assert np.all(actual.real >= 0)
    # Solve KCL on all islands independently for 1 A at the end of the chain.
    edges = np.diff(np.eye(n+1),axis=0)[:,1:]
    w = 2*np.pi*f[:,None,None]
    adm = (1j*w*n*cp+n/(1j*w*lj))*(edges.T@edges)+1j*w*cap*np.diag([1]*(n-1)+[0])
    z = np.linalg.inv(adm)[:,-1,-1]
    g = d.geometry
    tangent = np.tan(2*np.pi*f*g["delay_s"])
    z0 = g["line_ohm"]
    branch = z0*(z+1j*z0*tangent)/(z0+1j*z*tangent)+1/(2j*np.pi*f*g["coupling_f"])
    np.testing.assert_allclose(actual,1/(1/50+1/branch),atol=2e-10)


def test_higher_short_and_first_root_order(designs):
    for d in designs.values():
        lj = d.inductance(.24)
        f2 = higher_zero(lj,d.geometry)
        assert abs(branch_terms(f2,lj,**d.geometry)[0])<1e-10
        x = branch_terms(np.linspace(1e9,1.01*f2,2001),lj,**d.geometry)[0]
        assert np.count_nonzero(np.diff(np.sign(x)))==2


def test_both_control_limits_against_direct_lifetime(designs):
    q = calibrate()
    u = np.linspace(0,q.inverse(4.5e9),65)
    s = state(q,u)
    d = designs["single"]
    for variable in ("ratio","offset"):
        row = next(r for r in control_windows(d,s,u,variable) if r["target_s"]==.01)
        x = np.array([row["low"]-1e-6,row["low"],row["high"],row["high"]+1e-6])
        varied = replace(d,**{variable:x[:,None]})
        y = evaluate(d.circuit,"cpw",s,varied.inductance(u),geometry=d.geometry)
        np.testing.assert_array_equal(np.all((y["t1_s"]>=.01)&y["readout_ok"],axis=1),
                                      [False,True,True,False])


def test_pareto_excludes_failed_designs():
    row = dict(max_abs_kerr_hz=5e6,max_flux=.3,min_t1_s=.1,min_plasma_hz=9e9,feasible=True)
    rows = [row,dict(row,feasible=False,max_flux=.1),dict(row,min_t1_s=.08,min_plasma_hz=10e9)]
    pareto(rows)
    assert [r["pareto"] for r in rows]==[True,False,False]
    assert [r["pareto_with_plasma"] for r in rows]==[True,False,True]


def test_combined_headroom_and_drive_corners(designs,tmp_path):

    rows = driven_corners(tmp_path,designs["single_800"],biases=5,label="single_800")
    assert len(rows)==16*3*4
    fixed = [r for r in rows if r["policy"]=="fixed"]
    idle = [r for r in fixed if r["readout_photons"]==0.]
    assert min(r["min_down_s"] for r in idle)==pytest.approx(.0181994,rel=.001)
    for row in idle:
        assert row["min_down_s"]==row["min_population_s"]
    assert all(r["min_population_s"]<=r["min_down_s"] for r in rows)
    assert all(r["min_overlap"]>.5 for r in rows)


@pytest.fixture(scope="module")
def hardware():
    return calibrate(), candidates()


def test_zero_temperature_impedance_against_lc_and_real_frequency_integral(hardware):
    _, designs = hardware
    d = designs["original_40fF"]
    geo = dict(d.geometry, delay_s=0.)
    lj = d.lj0
    cap = geo["parallel_f"] + geo["coupling_f"]
    analytic = hbar*np.sqrt(lj/cap)/(2*PHI_REDUCED**2)
    assert vacuum_variance(lj, geo, lambda s: 0.) == pytest.approx(analytic, rel=1e-11)
    # Integrate dissipative spectral density in log ω instead of rotating
    # to the real Laplace axis. A lumped network has no higher CPW poles.
    integral, _ = quad(lambda t: junction_port(1j*np.exp(t), lj, geo, 50.).real,
                       np.log(1e3), np.log(1e19), epsabs=1e-9)
    assert vacuum_variance(lj, geo, lambda s: 50.) == pytest.approx(
        integral*hbar/(np.pi*PHI_REDUCED**2), rel=1e-7)


def test_clamped_cosine_and_open_pole_convergence(hardware):
    q, designs = hardware
    d = designs["original_40fF"]
    m = local_scales(d, 0.)
    args = m["notch_hz"], m["cell_ej_hz"], m["phase_zpf_rad"]
    shift, kerr = projected_cosine(*args)
    np.testing.assert_allclose([shift, kerr], projected_cosine(*args, levels=28), atol=.1, rtol=0.)
    assert kerr < m["kerr_hz"] < 0.
    s = state(q, 0.)
    for d in (d, designs["single"]):
        f, width = filter_pole(d, s, d.lj0)
        np.testing.assert_allclose([f, width], filter_pole(d, s, d.lj0, steps=32), rtol=1e-9)
        assert f > local_scales(d, 0.)["notch_hz"]
        assert width > 9e8


def test_series_cells_retain_internal_fluctuations(hardware):
    q, designs = hardware
    d, a = designs["single"], designs["array"]
    s = state(q, 0.)
    bright, dark = cell_variance(d, s, d.lj0)
    collective, internal = cell_variance(a, s, a.lj0)
    assert dark == 0.
    assert collective == pytest.approx(bright/a.count**2)
    assert 0. < collective < internal < bright


def test_zero_pump_and_weak_stark_limit(hardware):
    q, designs = hardware
    d = designs["single"]
    c = d.circuit
    u = np.linspace(0., q.inverse(4.5e9), 11)
    s = state(q, u, 9)
    lj = d.inductance(u)
    bath = terminated_bath("cpw", lj, **d.geometry)
    r = c.readout(s.fq_hz, bath, n01=s.n01)
    zero = driven_rates(d, s, lj, r, 0.)
    np.testing.assert_allclose(zero["down_s"], c.qubit_mode(s.fq_hz, s.n01, bath)["gamma_ext_s"])
    for key in ("up_s", "phase_peak_rad", "incident_w", "stark_hz"):
        np.testing.assert_array_equal(zero[key], 0.)
    g = c.g_hz(s.n01, r["fr_hz"], r["loaded_cmode_f"])
    weak = driven_rates(d, s, lj, r, .001)
    np.testing.assert_allclose(weak["stark_hz"]/.001, 2*charge_chi_hz(s, r["fr_hz"], g), rtol=2e-6)
    # On the loaded resonance, cavity dissipation fixes the one-port
    # input flux through κ²/(4κ_ext) in the narrow-mode limit.
    expected = (.001*2*np.pi*(2*np.pi*hbar)*r["fr_hz"]*r["kappa_hz"]**2/(4*r["kappa_ext_hz"]))
    np.testing.assert_allclose(weak["incident_w"], expected, rtol=1e-5)


def test_g_e_pair_basis_convergence_and_radiation_threshold(hardware):
    q, designs = hardware
    d = designs["single"]
    u = np.array([0., q.inverse(5e9), q.inverse(4.5e9)])
    s, fine = state(q, u, 9), state(q, u, 15)
    lj = d.inductance(u)
    bath = terminated_bath("cpw", lj, **d.geometry)
    r = d.circuit.readout(s.fq_hz, bath, n01=s.n01)
    for n in (10., 28., 29.):
        y = driven_rates(d, s, lj, r, n)
        z = driven_rates(d, fine, lj, r, n, harmonics=7)
        assert min(z["overlap"]) > .5
        assert np.all(z["up_s"] > 0.)
        assert max(z["outer_s"]) < .01
        assert (max(z["down_s"]) < 100.) == (n < 29.)
        np.testing.assert_allclose(max(y["down_s"]), max(z["down_s"]), rtol=.001)
        np.testing.assert_allclose(max(y["up_s"]), max(z["up_s"]), rtol=.005)


def test_three_photon_resonance_needs_a_local_bias_search(hardware):
    q, designs = hardware
    d = designs["single"]
    coarse = three_photon_gap(d, q, 10., 13, 6)
    fine = three_photon_gap(d, q, 10.)
    assert 5.30e9 < fine["fq_hz"] < 5.31e9
    assert fine["max_e_overlap"] < .5
    assert fine["pair_weight"] > .9
    assert 1e6 < fine["gap_hz"] < 2e6
    assert abs(coarse["fq_hz"]-fine["fq_hz"]) < 1e3
    assert abs(coarse["gap_hz"]-fine["gap_hz"]) < 10.
