"""Fixed hardware, matched linewidths, signed mismatch and one-time flux trims."""
import numpy as np
import pytest

from connected_system import idle
from connected_system.circuit import bath_impedance, Circuit, inverse_lj, notch_frequency
from connected_system.study import (
    matched_circuit, settings, trajectory, intervals, _edge_change, _flux, _margin,
    _physical_band, intersection,
)
from filters.cpw import reference_design
from filters.lc import U_MAX
from models.transmon import state, calibrate


@pytest.fixture(scope="module")
def system():
    q = calibrate()
    u = q.inverse(5e9)
    s = state(q, u)
    _, actuator, peak = reference_design()
    return Circuit.from_targets(s.n01, kappa_int_hz=.1e6), s, u, actuator.ratio, peak


@pytest.mark.parametrize("kind", ["lc", "cpw"])
def test_independent_control_distinguishes_two_alignment_frequencies(system, kind):
    c, s, u, r, peak = system
    at_bare = trajectory(c, kind+"_independent", s, u, r, peak)
    at_loaded = trajectory(c, kind+"_dressed", s, u, r, peak)
    assert np.isinf(at_bare["bare_t1_s"]) and np.isfinite(at_bare["t1_s"])
    assert np.isinf(at_loaded["t1_s"]) and np.isfinite(at_loaded["two_channel_t1_s"])
    assert abs(at_loaded["loaded_delta_hz"]) < .001
    assert abs(at_loaded["delta_hz"]) > 1e6
    kind, lj, *_ = settings(c, kind+"_independent", s, u, r, peak)
    pole = c.pole(s.fq_hz,lambda f:bath_impedance(kind,f,lj),readout=False,n01=s.n01)
    assert -4*np.pi*pole.imag == pytest.approx(1/at_bare["two_channel_t1_s"],rel=1e-7)


@pytest.mark.parametrize("case", ["lc_shared","cpw_shared","yan"])
def test_normalization_holds_physical_shunts_and_matches_loaded_external_width(system, case):
    c, s, u, ratio, peak = system
    target = c.readout(s.fq_hz,n01=s.n01)["kappa_ext_hz"]
    b = matched_circuit(c,case,s,u,ratio,peak,target)
    assert b.cr_f-b.ce_f == pytest.approx(c.cr_f-c.ce_f,rel=1e-13,abs=0)
    assert b.cg_f == c.cg_f and b.lr_h == c.lr_h
    y = trajectory(b,case,s,u,ratio,peak)
    assert y["kappa_ext_hz"] == pytest.approx(target,rel=2e-8)
    assert y["readout_ok"] and y["participation"] > .9


def test_qubit_mode_dissipation_at_zero_external_coupling(system):
    c,s,*_ = system
    y = c.with_external_cap(0.).qubit_mode(s.fq_hz,s.n01)
    assert y["gamma_ext_s"] == 0 and y["gamma_int_s"] > 0


def test_intersection_and_margins_preserve_islands_and_signed_nominal():
    families = [[(-3., 2.), (4., 5.)], [(-1., 1.), (3., 4.)]]
    assert intersection(families) == [(-1., 1.), (4., 4.)]
    assert _margin(families, [0., 0.]) == (-1., 1.)
    assert _margin(families, [4.5, 3.75]) == (-.5, .25)
    assert np.isnan(_margin(families, [0., 2.])).all()
    assert _edge_change(families, [[(-3.1, 2.), (4., 5.)], []]) == (pytest.approx(.1), 1)


@pytest.mark.parametrize('kind', ['lc', 'cpw'])
def test_fixed_hardware_inversion_and_physical_displacement_limits(kind):
    peak, fq = 5.5e9, np.array([4.5e9, 5.5e9])
    lj0 = inverse_lj(kind, peak)
    low, high = _physical_band(kind, fq, lj0)
    assert np.allclose(_flux(kind, fq+low, lj0), U_MAX)
    assert np.allclose(_flux(kind, fq+high, lj0), 0., atol=1e-8)
    assert high[-1] == pytest.approx(0., abs=.001)
    uf = .19
    placed = notch_frequency(kind, lj0/np.cos(np.pi*uf))
    assert _flux(kind, placed, lj0) == pytest.approx(uf)


def test_all_signed_error_components_and_censored_edges():
    grid = np.arange(-6., 7.)
    def rule(i, x):
        return ((i == 0) & ((x <= -4.3) | ((x >= -.35) & (x <= 2.2)))) | (i == 2)
    rows = intervals(grid, rule(np.arange(3)[:, None], grid), rule, precision_hz=1e-7)
    np.testing.assert_allclose(rows[0], [(-6, -4.3), (-.35, 2.2)], atol=1e-7)
    assert rows[1] == []
    assert rows[2] == [(-6., 6.)]


def test_static_offset_and_squid_limits():
    geom = {"parallel_f": 5e-15}
    lj0 = inverse_lj("cpw", 5.5e9, **geom)
    r = np.array([1., 1.02])
    uq = .18
    b = idle.anchor_offset("cpw", lj0, r, uq, .15, geom)
    lj = idle.junction_lj(lj0, r*uq+b, .15)
    np.testing.assert_allclose(notch_frequency("cpw", lj, **geom), 5e9, atol=.001, rtol=0)
    assert idle.junction_lj(lj0, 0., .15) == lj0
    assert idle.junction_lj(lj0, .2, 1.) == pytest.approx(lj0)
    assert idle.junction_lj(lj0, .21) == pytest.approx(idle.junction_lj(lj0, -.21))
    with pytest.raises(ValueError):
        idle.anchor_offset("cpw", lj0, 1., uq, .15, geom, target_hz=6e9)


def test_fixed_current_and_calibration_only_changes_offset(monkeypatch):
    q = calibrate()
    c = Circuit.from_targets(state(q, q.inverse(5e9)).n01, kappa_int_hz=.1e6)
    uq = np.linspace(0, q.inverse(4.5e9), 29)
    subset = [v for v in idle._devices() if v[:3] in
              [("ej_factorial", .99, 1.01), ("ej_factorial", 1., 1.)]]
    monkeypatch.setattr(idle, "_devices", lambda: subset)
    trajectories, summaries, bands = idle._device_study(c, q, uq, 1.024, 5.5e9)
    for row in summaries:
        trace = [p for p in trajectories if p["calibration"] == row["calibration"]
                 and p["qubit_ej_scale"] == row["qubit_ej_scale"]]
        assert min(p["t1_s"] for p in trace) == row["min_t1_s"]
        assert row["readout_ok_all"]
        assert len({p["offset"] for p in trace}) == 1
        assert trace[0]["uq"] == 0 and trace[-1]["uq"] == uq[-1]
        if row["calibration"] == "5GHz_static_offset":
            anchor = min(trace, key=lambda p: abs(p["fq_hz"]-5e9))
            assert abs(anchor["delta_hz"]) < 1e-3
            assert abs(anchor["fq_loaded_hz"]-anchor["fq_hz"]) > 1e5
    short = [r for r in bands if r["target_s"] == 100e-6]
    assert all(.96 < r["fraction_of_requested_band"] <= 1 for r in short)
    assert all(r["fraction_of_requested_band"] < .98 for r in short if r["qubit_ej_scale"] < 1)
