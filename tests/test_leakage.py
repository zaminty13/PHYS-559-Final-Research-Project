"""Check driven levels, pulse propagation, line emission and field normalization."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.constants import e, h
from scipy.integrate import solve_ivp
from scipy.special import j0

from connected_system.circuit import terminated_bath
from connected_system.final_study import F_REF, P_REF, V_REF, hardware
from connected_system.leakage import _period, pulse_escape, rates, emission
from connected_system.nonlinear import drive_field, driven_rates
from connected_system.redesign import candidates
from connected_system.resonances import crossing, conditional_field
from models.transmon import state, calibrate, charge_chi_hz


def _sample(design, q, biases, levels):
    qs = state(q, np.asarray(biases), levels)
    lj = design.inductance(biases)
    bath = terminated_bath("cpw", lj, **design.geometry)
    return qs, lj, design.circuit.readout(qs.fq_hz, bath, n01=qs.n01)


def test_period_and_positive_emission_sign_against_direct_schrodinger_propagation():
    q, d = calibrate(), candidates()["single"]
    c = d.circuit
    qs, lj, read = _sample(d, q, [14/32*q.inverse(4.5e9)], 13)
    fp = read["fr_hz"]
    vr = np.sqrt(10*h*fp/read["loaded_cmode_f"])
    drive = np.sqrt(2)*e*vr*c.cg_f/(h*c.cq_f)
    t, path = _period(qs, fp, drive, 128)
    s = qs[0]

    def rhs(u, v):
        matrix = np.diag(s.levels_hz) + 2*drive[0]*s.charge*np.cos(2*np.pi*u)
        return (-2j*np.pi/fp[0]*(matrix @ v.reshape(13, 13))).ravel()

    sol = solve_ivp(rhs, [0, 1], np.eye(13, dtype=complex).ravel(), t_eval=np.r_[t,1],
                    rtol=1e-12, atol=1e-13, method="DOP853")
    evolution = sol.y.T.reshape(-1,13,13)
    np.testing.assert_allclose(path[:,0], evolution, atol=1e-8, rtol=0)

    # On this flank the leading emitted photon connects the branches dominated
    # by |1> and |6>. Project the full time-dependent matrix element directly
    # onto exp(−iωt), independently of FFT conventions and quasienergy lifts.
    lam, v = np.linalg.eig(evolution[-1])
    ie, i6 = np.argmax(abs(v[[1,6]]), axis=1)
    cycle = 1 - np.angle(lam[ie]/lam[i6])/(2*np.pi)
    freq = fp*cycle
    bra = (evolution[:-1] @ v[:,i6]).conj()
    ket = evolution[:-1] @ v[:,ie]
    element = np.sum((bra @ s.charge)*ket, axis=-1)
    charge = abs(np.mean(element*np.exp(2j*np.pi*t*cycle)))
    phase, _ = drive_field(c, qs, fp, vr, lj, d.geometry, d.count)
    z = terminated_bath("cpw", lj/j0(phase), **d.geometry)(freq)
    y = rates(d, qs, lj, read, 10.)
    np.testing.assert_allclose(y["leading_leak_hz"], freq, rtol=0., atol=1.)
    np.testing.assert_allclose(y["leading_leak_s"], c.decay(freq, charge, z)["gamma_ext_s"],
                               rtol=1e-6)


def test_emission_channels_and_resolution():
    q, d = calibrate(), candidates()["single"]
    biases = [0., 14/32*q.inverse(4.5e9), q.inverse(4.5e9)]
    qs, lj, read = _sample(d, q, biases, 13)
    idle = rates(d, qs, lj, read, 0.)
    np.testing.assert_allclose(idle["up_s"]+idle["leakage_s"], 0., atol=1e-14)
    y = rates(d, qs, lj, read, 10.)
    pair = driven_rates(d, qs, lj, read, 10., harmonics=7)
    for channel in ("down_s", "up_s"):
        np.testing.assert_allclose(y[channel], pair[channel], rtol=1e-4)
    np.testing.assert_allclose(y["escape_s"], y["down_s"]+y["leakage_s"])
    fine = rates(d, *_sample(d, q, biases, 17), 10., steps=256)
    np.testing.assert_allclose(y["leakage_s"], fine["leakage_s"], rtol=1e-4)


def test_three_photon_hybridization_makes_excited_branch_ambiguous():
    q, d = calibrate(), candidates()["single"]
    y = rates(d, *_sample(d, q, [q.inverse(5.306603e9)], 13), 10.)
    assert y["overlap"][0] < .5


@pytest.mark.parametrize("power", [2, 4])
def test_symmetric_voltage_pulse_against_direct_both_ramps(power):
    q, d = calibrate(), candidates()["single"]
    qs, _, read = _sample(d,q,[q.inverse(5.306603e9)],9)
    fp = read["fr_hz"]
    drive = np.array([.32e9])
    ramp,hold = 4,3
    total = 2*ramp+hold
    def rhs(t,psi):
        envelope = np.sin(.5*np.pi*min(t/ramp,(total-t)/ramp,1.))**power
        voltage = 2*drive[0]*envelope*np.cos(2*np.pi*t)
        return -2j*np.pi/fp[0]*(qs.levels_hz[0]*psi+voltage*(qs.charge[0]@psi))
    exact = solve_ivp(rhs,[0,total],np.eye(9,dtype=complex)[1],method="DOP853",
                      atol=1e-12,rtol=1e-11,t_eval=[ramp+hold,total])
    assert exact.success
    actual = pulse_escape(qs,fp,drive,[hold],ramp=ramp,steps=128,
                          envelope=f"sin{power}",during=True)
    np.testing.assert_allclose(np.ravel(actual),np.sum(abs(exact.y[2:])**2,axis=0),atol=1e-9)
    idle = pulse_escape(qs,fp,0*drive,[hold],ramp=ramp)
    assert 0 <= idle[0,0] < 1e-20


def test_no_drive_and_offset_charge_parity():
    q = calibrate()
    bare = crossing(q, lambda u,s: (7e9, 0.))
    assert bare["high_level_hz"] - bare["fq_hz"] == pytest.approx(21e9, abs=.01, rel=0)
    assert bare["assignment"] == "bare" and bare["gap_hz"] == 0.
    assert crossing(q, lambda u,s: (7e9, 0.), transition=(1, 2, 3)) is None
    # At integer and half-integer offset the 1→4 two-photon matrix element vanishes.
    for ng in (0., .25, .5):
        x = crossing(replace(q, ng=ng), lambda u,s: (7e9, 283e6), transition=(1, 4, 2))
        if ng == .25:
            assert x["gap_hz"] > 50e3 and x["max_e_overlap"] < .5
        else:
            assert x["gap_hz"] < 1. and x["max_e_overlap"] > .9


@pytest.mark.parametrize("name, expected", [("single", 5.306603e9), ("single_800", 5.297254e9)])
def test_loaded_three_photon_crossing(name, expected):
    q, d = calibrate(), candidates()[name]
    c = d.circuit
    def drive(u, s):
        load = terminated_bath("cpw", d.inductance(u), **d.geometry)
        ro = c.readout(s.fq_hz, load, n01=s.n01)
        vr = np.sqrt(10*h*ro["fr_hz"]/ro["loaded_cmode_f"])
        return ro["fr_hz"], np.sqrt(2)*e*vr*c.cg_f/(h*c.cq_f)

    x = crossing(q, drive)
    assert abs(x["fq_hz"]-expected) < 1e3
    assert x["assignment"] == "resolved" and x["max_e_overlap"] < .5
    assert 1.35e6 < x["gap_hz"] < 1.37e6
    # Compare to the eigenphases from direct integration over a pump period.
    s = state(q, [x["uq"]], 17)
    _, path = _period(s, np.array([x["pump_hz"]]), np.array([x["drive_hz"]]), 256)
    values, vectors = np.linalg.eig(path[-1,0])
    i,j = np.argsort(abs(vectors[1]))[-2:]
    gap = abs(np.angle(values[i]/values[j]))*x["pump_hz"]/(2*np.pi)
    assert abs(gap-x["gap_hz"]) < 10.


def test_overlapping_partners_and_charge_dispersion():
    q = calibrate()
    def drive(u, s):
        return 7e9, 282.9e6
    mixed = crossing(replace(q, ng=.125), drive)
    assert mixed["assignment"] == "mixed"
    assert mixed["target_weight"] < .5 and mixed["partner_level"] == 4
    assert mixed["max_e_overlap"] < .5
    shifted = crossing(replace(q, ng=.5), drive)
    assert abs(shifted["fq_hz"]-5.186e9) < .1e6
    assert shifted["partner_level"] == 6
    assert shifted["gap_hz"] > .5e6


@pytest.fixture(scope="module")
def devices():
    return hardware(candidates())


def test_equal_occupation_local_drive_and_port_power(devices):
    q = calibrate()
    u = np.array([q.inverse(5.3e9)])
    s = state(q, u, 15)
    occupations = []
    for device in devices.values():
        c = device.circuit
        ro, *_ = device.operating_point(u, s)
        fp, drive = device.field(u, s, 10., "local")
        np.testing.assert_equal(fp, [F_REF])
        np.testing.assert_allclose(drive, np.sqrt(20)*e*V_REF*c.cg_f/(h*c.cq_f))
        fixed, _ = device.field(u, s, 10., "occupation", details=True)
        energy = ro["loaded_cmode_f"]*fixed["vrms_v"]**2
        np.testing.assert_allclose(energy, 10*h*fixed["pump_hz"], rtol=1e-12, atol=0)
        power, _ = device.field(u, s, 10., "power", details=True)
        np.testing.assert_allclose(power["incident_w"], 10*P_REF, rtol=2e-9, atol=0)
        occupations.append(power["occupation"][0])
    assert min(occupations) < 10 < max(occupations)


def test_same_hamiltonian_different_emission(devices):
    q = calibrate()
    u = np.array([q.inverse(5.317909e9)])
    s = state(q, u, 15)
    emission_rows = []
    for case in ("none", "yan", "single"):
        device = devices[case]
        point, args = device.field(u, s, 10., "local", details=True)
        y = emission(device.circuit, s, point["pump_hz"], point["drive_hz"], *args)
        assert y["overlap"][0] > .5 and y["escape_s"][0] < .01*2*np.pi*point["width_hz"][0]
        emission_rows.append(y)
    for y in emission_rows[1:]:
        np.testing.assert_allclose(y["gap_hz"], emission_rows[0]["gap_hz"], atol=.01, rtol=0)
    assert emission_rows[1]["down_s"] < emission_rows[2]["down_s"] < emission_rows[0]["down_s"]
    assert emission_rows[1]["leakage_s"] < emission_rows[0]["leakage_s"] < emission_rows[2]["leakage_s"]


def test_reactive_feedback_and_unassigned_crossing(devices):
    q = calibrate()
    device = devices["single"]
    def response(fq, n):
        u = q.inverse(fq)
        s = state(q, u, 13)
        point, _ = device.field(u, s, 1., "occupation", details=True)
        fp, g, width = point["pump_hz"], point["drive_hz"], point["width_hz"]
        weak = 2*charge_chi_hz(s, fp, g*s.n01)
        return conditional_field(s, fp, g, width, n), n/(1+(2*weak/width)**2)

    for n in (0., 1e-3):
        out, linear = response(5e9, n)
        assert out["resolved"] and out["occupation"] == pytest.approx(linear, rel=2e-6)
    out, _ = response(5e9, 10.)
    assert out["resolved"] and 6.8 < out["occupation"] < 6.9
    out, _ = response(5.306603e9, 10.)
    assert not out["resolved"] and np.isnan(out["occupation"])
