"""Checks of independent fabrication errors, fixed hardware and band coverage."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.constants import h
from scipy.optimize import brentq

from connected_system import fabrication as fab
from connected_system.circuit import Circuit, TAU
from connected_system.loss import _budget, _shunt
from connected_system.nonlinear import cell_variance
from connected_system.redesign import candidates, local_scales
from filters.cpw import PHI_REDUCED
from models.transmon import state, calibrate


@pytest.fixture(scope="module")
def context():
    q = calibrate()
    return q, fab._spectrum(q), Circuit.from_targets(1.), candidates()


def test_asymmetric_pair_and_charge_interpolation(context):
    q, spectrum, _, _ = context
    a, b = .955, 1.045
    pair = np.array([a, b])
    u = np.linspace(0, .26, 23)
    phase = np.exp(1j*np.pi*u)
    factors = fab.pair_gain(pair, u)
    np.testing.assert_allclose(factors, abs(a*phase+b/phase)/2, atol=1e-15)
    assert fab.pair_gain(pair, .5) == pytest.approx(abs(a-b)/2)
    np.testing.assert_allclose(fab._flux(pair[None], factors), u, atol=1e-8)
    exact = state(replace(q, ej_sum=q.ej_sum*(a+b)/2, d=(a-b)/(a+b)), u)
    f, n = spectrum(factors).T
    np.testing.assert_allclose(f, exact.fq_hz, rtol=0, atol=.001)
    np.testing.assert_allclose(n, exact.n01, rtol=0, atol=1e-12)


def test_unequal_cells_against_reactance_and_numerical_sensitivity(context):
    _, _, _, ds = context
    d = ds["array"]
    g = d.geometry
    cp = g["parallel_f"]*d.count
    u = .20
    lj = d.inductance(u)/d.count*np.linspace(.96, 1.04, d.count)
    f, k = fab._modes(lj, cp, g, np.asarray(5e9))

    def short(cells):
        def reactance(hz):
            w = TAU*hz
            z = g["line_ohm"]
            load = np.sum(w*cells/(1-w*w*cells*cp))
            t = np.tan(w*g["delay_s"])
            return z*(load+z*t)/(z-load*t) + w*g["series_h"]-1/(w*g["coupling_f"])
        return brentq(reactance, 4e9, 6e9)

    assert f == pytest.approx(short(lj), abs=.001)
    eps = 1e-5
    p = np.array([-np.log(short(lj*(1+delta))/short(lj*(1-delta)))/eps
                  for delta in eps*np.eye(d.count)])
    assert k == pytest.approx(np.sum((p*f)**2*h*lj/(8*PHI_REDUCED**2)), rel=1e-8)
    # Identical cells collapse to one equivalent parallel LC for the clamped mode.
    known = local_scales(d, u)
    f, k = fab._modes(np.full(d.count, d.inductance(u)/d.count), cp, g, np.asarray(5e9))
    assert f == pytest.approx(known["notch_hz"], abs=.001)
    assert k == pytest.approx(-known["kerr_hz"], rel=1e-10)


def test_independent_grid_exposes_coverage_loss_and_headroom(context):
    q, spectrum, _, ds = context
    d = ds["single"]
    grid = np.array(list(product((.99, 1., 1.01), repeat=4)))
    endpoint = np.all(grid != 1., axis=1)
    base = fab.devices(d, grid, q, spectrum)["fixed"]
    expected = grid[:, :2].mean(axis=1) >= 1.
    np.testing.assert_array_equal(base["full_band"], expected)
    assert np.count_nonzero(base["full_pass"]) == 54
    assert np.count_nonzero(base["full_pass"][endpoint]) == 12
    assert np.min(base["high_hz"]) == pytest.approx(replace(q, ej_sum=.99*q.ej_sum).frequency(0), abs=.001)
    extra = fab.devices(d, grid, q, spectrum, headroom=True)["fixed"]
    assert extra["full_pass"].all()
    np.testing.assert_allclose(extra["high_hz"], 5.5e9, rtol=0, atol=.001)
    assert np.min(extra["min_radiative_s"]) > fab.TARGET


def test_static_calibration_on_disordered_array_and_bias_refinement(context):
    q, spectrum, _, ds = context
    d = ds["array"]
    draws = np.random.default_rng(fab.JUNCTION_SEED).uniform(.99, 1.01, (32, 2+2*d.count))
    coarse = fab.devices(d, draws, q, spectrum)
    fine = fab.devices(d, draws, q, spectrum, biases=513)
    np.testing.assert_array_equal(coarse["fixed"]["ratio"], coarse["offset"]["ratio"])
    for policy, data in coarse.items():
        np.testing.assert_allclose(data["min_radiative_s"], fine[policy]["min_radiative_s"], rtol=4e-4)
        np.testing.assert_array_equal(data["full_pass"], fine[policy]["full_pass"])
    for hz in (5e9, 4.5e9):
        nominal = local_scales(d, q.inverse(hz))["notch_hz"]
        uq = fab._flux(draws[:, :2], np.cos(np.pi*q.inverse(hz)))
        for policy in (("offset", "ratio_and_offset") if hz == 5e9 else ("ratio_and_offset",)):
            uf = coarse[policy]["ratio"]*uq + coarse[policy]["offset"]
            factors = fab.pair_gain(draws[:, 2:].reshape(len(uq), d.count, 2), uf[:, None])
            cell_l = d.lj0/(d.count*factors.T)
            fn, _ = fab._modes(cell_l, d.count*d.geometry["parallel_f"], d.geometry, np.full_like(uq, hz))
            np.testing.assert_allclose(fn, nominal, rtol=0, atol=.01)


def test_loop_screening_and_zero_loop_limit(context):
    d = context[-1]["array"]
    lj0 = d.lj0/d.count
    loop = 50e-12
    u = np.linspace(0., .34, 25)
    # Equal arms reduce the flux equation to a single phase coordinate.
    psi = np.array([brentq(lambda x: x + loop*np.sin(x)/(4*lj0) - np.pi*v,
                           0, np.pi/2) for v in u])
    actual = fab.cell_inductance(lj0, np.ones(2), u, loop)
    np.testing.assert_allclose(actual, lj0/np.cos(psi)+loop/4, rtol=1e-11)
    pair = np.array([.99,1.01])
    tiny = fab.cell_inductance(lj0, pair, u, 1e-22)
    np.testing.assert_allclose(tiny, fab.cell_inductance(lj0,pair,u,0.), rtol=1e-11)


def test_scaled_cq_against_direct_transmon_and_circuit(context):
    q, spectrum, base, designs = context
    d = designs["single"]
    draw = np.zeros((1,18))
    draw[0,:3] = [1.,-.7,.4]
    scale = 1+fab.CQ_ERROR
    a,b = (1+fab.EJ_ERROR*draw[0,1:3])*fab.HEADROOM
    direct = replace(q, ec=q.ec/scale, ej_sum=q.ej_sum*(a+b)/2, d=(a-b)/(a+b))
    u = np.linspace(direct.inverse(5.5e9), direct.inverse(4.5e9), 129)
    s = state(direct,u)
    trial = fab.trial(d,draw,spectrum,base,width_hz=1e4,resistance=.01)
    c = replace(d.circuit,cq_f=scale*d.circuit.cq_f)
    c = _shunt(c, base, 1e4, "constant_G")
    line, contact, internal = _budget(c,s,"cpw",d.inductance(u),.01,geometry=d.geometry)
    for key,rate in [("rad",line),("line_contact",line+contact),
                     ("modeled",line+contact+internal)]:
        np.testing.assert_allclose(trial[f"min_{key}_s"],1/max(rate),rtol=1e-8)


def test_identical_cells_include_dark_mode_phase(context):
    q, _, _, designs = context
    u = np.array([0.,.17,.26])
    spec = state(q,u)
    for d in designs.values():
        lj = d.inductance(u)
        cells = np.broadcast_to(lj/d.count,(d.count,len(u)))
        cp = d.count*d.geometry["parallel_f"]
        expected = sum(cell_variance(d,spec,lj))
        actual = fab.cell_variances(d.circuit,spec,cells,cp,d.geometry,0.)
        np.testing.assert_allclose(actual,np.broadcast_to(expected,cells.shape),rtol=1e-12)


def test_headroom_and_coverage_with_imperfect_capacitance(context):
    q, spectrum, base, designs = context
    d = designs["single_800"]
    draw = np.zeros((2,18))
    draw[0,:3] = [1.,-1.,-1.]
    draw[1,:3] = [-1.,1.,1.]
    cases = fab.scenarios(spectrum)
    baseline = fab.trial(d,draw,spectrum,base,**cases["combined"])
    guarded = fab.trial(d,draw,spectrum,base,**cases["guarded"])
    assert baseline["high_hz"][0] < 5.49e9
    np.testing.assert_allclose(guarded["high_hz"],5.5e9,atol=.01,rtol=0)
    assert fab.combined_summary(baseline)["full_coverage_fraction"] == .5
    assert fab.combined_summary(guarded)["full_coverage_fraction"] == 1.


def test_disordered_array_matches_previous_study_and_refines(context):
    q, spectrum, base, designs = context
    d = designs["array"]
    x = np.random.default_rng(fab.COMBINED_SEED).uniform(-1,1,(32,18))
    pairs = 1 + fab.EJ_ERROR*np.column_stack((x[:,1:3],x[:,10:]))
    prior = fab.devices(d,pairs,q,spectrum,headroom=True)["fixed"]
    joint = fab.trial(d,x,spectrum,base,controls=False,qubit_cap=False,filter_caps=False,
                    resistance=0.)
    np.testing.assert_allclose(joint["min_rad_s"],prior["min_radiative_s"],rtol=1e-8)
    coarse = fab.trial(d,x,spectrum,base)
    fine = fab.trial(d,x,spectrum,base,biases=513)
    for key in ("min_rad_s","min_modeled_s"):
        np.testing.assert_allclose(coarse[key],fine[key],rtol=5e-4)
        np.testing.assert_array_equal(coarse[key]>=.01,fine[key]>=.01)
