"""Independent network, mode, energy and operating-point checks for the terminated CPW."""
import csv
from dataclasses import replace

import numpy as np
import pytest
import skrf as rf
from scipy.constants import e, h
from scipy.optimize import minimize_scalar
from skrf.circuit import Circuit

from filters.fixed_notch.model import analytical
from filters.reporting import RESULTS
from filters.squid_terminated_cpw.model import Branch, junction_regime
from filters.squid_terminated_cpw.simulate import paired, reference_design, summary
from models.transmon import calibrate


def wired_network(frequencies, branch, flux):
    """Connect actual RF elements at a tee, including a distinct CPW impedance."""
    frequencies = np.atleast_1d(frequencies)
    grid = rf.Frequency.from_f(frequencies, unit="hz")
    feed = rf.media.DefinedGammaZ0(grid, z0=50)
    # The test line length and velocity enter only through their ratio.
    velocity = 1.3e8
    cpw = rf.media.DefinedGammaZ0(grid, z0=branch.line_ohm, gamma=2j*np.pi*frequencies/velocity)
    line = cpw.line(velocity*branch.delay_s, unit="m", name="CPW")
    p1, p2 = Circuit.Port(grid, "p1"), Circuit.Port(grid, "p2")
    coupling = feed.capacitor(branch.coupling_f, name="coupling")
    coil = feed.inductor(branch.series_h, name="coil")
    lj = feed.inductor(branch.lj0_h / np.cos(np.pi*flux), name="junction inductance")
    cj = feed.capacitor(branch.parallel_f, name="junction capacitance")
    ground = Circuit.Ground(grid, name="ground")
    return Circuit([[(p1,0), (p2,0), (coupling,0)], [(coupling,1), (coil,0)],
                    [(coil,1), (line,0)], [(line,1), (lj,0), (cj,0)],
                    [(lj,1), (cj,1), (ground,0)]]).network


def test_electrically_short_limit_matches_original_topology():
    """Recover both complex coefficients, the exact zero, DC open and even flux symmetry."""
    b = Branch(150e-15, 5.58e-9)
    for u in (0, -.2, .45):
        lj = b.lj0_h / np.cos(np.pi*u)
        expected = 1/(2*np.pi*np.sqrt(lj*b.coupling_f))
        f = np.array([3.9e9, expected, 6.9e9, 7.1e9])
        np.testing.assert_allclose(b.scattering(f,u), analytical(f,lj,b.coupling_f),
                                   atol=8e-14, rtol=0)
        assert b.fundamental_hz(u) == pytest.approx(expected, abs=.001, rel=0)
        # With a shorted shunt at the tee the whole short-circuit current is 2 V+ / Z0.
        assert b.junction_current_per_volt(expected,u) == pytest.approx(.04, abs=2e-14)
    np.testing.assert_allclose(b.scattering(0,0), (0,1), atol=1e-16)


def test_known_lumped_coil_and_parallel_capacitance_limits():
    """At zero line length an explicit series coil adds L; terminal Cp moves the LC zero."""
    base = Branch(150e-15, 6e-9)
    coil = replace(base, series_h=.45e-9)
    cap = replace(base, parallel_f=42e-15)
    assert coil.fundamental_hz(0) == pytest.approx(1/(2*np.pi*np.sqrt(6.45e-9*150e-15)), abs=.001, rel=0)
    assert cap.fundamental_hz(0) == pytest.approx(1/(2*np.pi*np.sqrt(6e-9*192e-15)), abs=.001, rel=0)
    plasma = 1/(2*np.pi*np.sqrt(cap.lj0_h*cap.parallel_f))
    np.testing.assert_allclose(cap.scattering(plasma,0), (0,1), atol=1e-13, rtol=0)


def test_distributed_network_independent_wiring_and_extracted_zero():
    """Compare a mismatched CPW, both reactive loads and an independently located first null."""
    b = Branch(130e-15, 4.7e-9, delay_s=9e-12, line_ohm=72, series_h=.12e-9, parallel_f=18e-15)
    u = .19
    f = np.linspace(0.5e9, 28e9, 381)
    network = wired_network(f,b,u)
    s11, s21 = b.scattering(f,u)
    np.testing.assert_allclose(s11,network.s[:,0,0],atol=4e-13,rtol=0)
    np.testing.assert_allclose(s21,network.s[:,1,0],atol=4e-13,rtol=0)
    np.testing.assert_allclose(abs(s11)**2+abs(s21)**2,1,atol=1e-14,rtol=0)
    # Find the first dip in a broad independent survey before refining the minimum.
    powers = abs(network.s[:,1,0])**2
    i = np.flatnonzero((powers[1:-1]<powers[:-2]) & (powers[1:-1]<powers[2:]))[0]+1
    result = minimize_scalar(lambda ghz: abs(wired_network(ghz*1e9,b,u).s[0,1,0])**2,
                             bounds=(f[i-1]/1e9,f[i+1]/1e9),method="bounded",options={"xatol":1e-13})
    assert abs(result.x*1e9-b.fundamental_hz(u)) < 40


def test_pole_is_unity_and_band_search_includes_interior_modes():
    """An open stub at the tee transmits fully; a sufficiently wide band also contains a short."""
    omega = 2*np.pi*7e9
    lj, zc = 4e-9, 65.
    tau = np.arctan(zc/(omega*lj))/omega
    b = Branch(120e-15, lj, delay_s=tau, line_ohm=zc)
    assert abs(b.scattering(7e9,0)[0]) < 1e-13
    lower, upper = b.band_power(6.85e9,7.15e9,0)
    assert upper == 1 and 0 < lower < 1
    assert max(abs(b.scattering(f,0)[1])**2 for f in (6.85e9,7.15e9)) < upper
    assert tuple(b.band_power(8e9, 8e9+2/tau, 0)) == (0,1)
    assert tuple(b.band_power(0,0,0)) == (1,1)


def test_band_extrema_against_a_dense_probe_grid():
    """Check edge extrema and bands containing a zero or pole, including broadcast bias arrays."""
    b = Branch(150e-15,5e-9,delay_s=18e-12,parallel_f=14e-15)
    us = np.array([.02,.13,.25])
    centers = np.array([b.fundamental_hz(u) for u in us])
    for lo, hi in [(centers-7e6,centers+11e6), (6.9e9,7.1e9), (5e9,13e9)]:
        expected = abs(b.scattering(np.linspace(np.broadcast_to(lo,us.shape),
                                                np.broadcast_to(hi,us.shape),2001),us)[1])**2
        a, z = b.band_power(lo,hi,us)
        np.testing.assert_allclose(a,expected.min(axis=0),rtol=0,atol=3e-6)
        np.testing.assert_allclose(z,expected.max(axis=0),rtol=0,atol=3e-6)


def test_calibration_changes_only_junction_sum_on_reachable_fundamental():
    """A quarter-wave pole cannot be turned into the target fundamental by fitting a junction."""
    b = Branch(150e-15,5.58e-9,delay_s=2e-12,parallel_f=11e-15)
    matched = b.match_zero_flux(5.5e9)
    assert replace(matched,lj0_h=b.lj0_h) == b and matched.lj0_h < b.lj0_h
    assert abs(matched.fundamental_hz(0) - 5.5e9) < .001
    with pytest.raises(ValueError,match="unreachable"):
        replace(b,delay_s=1/(4*5.5e9)).match_zero_flux(5.5e9)


def test_charging_energy_and_plasma_require_distinct_capacitance_inputs():
    """Use independent charge and energy units; only identical capacitances obey the LC identity."""
    lj = 5.7e-9
    absent = junction_regime(lj,probe_hz=7e9)
    assert all(absent[k] is None for k in ("ec_over_h_hz","ej_over_ec","local_plasma_hz"))
    cap = 9e-15
    known = junction_regime(lj,probe_hz=7e9,charging_f=cap,parallel_f=cap)
    assert known["ec_over_h_hz"] == pytest.approx(e**2/(2*cap*h))
    assert known["ej_over_h_hz"] == pytest.approx(known["effective_critical_current_a"]/(4*np.pi*e))
    assert known["local_plasma_hz"]**2 == pytest.approx(8*known["ej_over_h_hz"]*known["ec_over_h_hz"])
    cap_only = junction_regime(lj,probe_hz=7e9,parallel_f=known["max_parallel_f_for_10pct_admittance"])
    assert cap_only["ej_over_ec"] is None
    assert cap_only["admittance_ratio"] == pytest.approx(.1)
    charge_only = junction_regime(lj,probe_hz=7e9,charging_f=known["min_charging_f_for_ratio_50"])
    assert charge_only["ej_over_ec"] == pytest.approx(50)
    assert charge_only["local_plasma_hz"] is None


def test_junction_current_from_independent_travelling_waves():
    """Use reflection at the terminating load and inverse propagation to check the drive gain."""
    b = Branch(150e-15,4.3e-9,delay_s=6e-12,line_ohm=76,series_h=85e-12,parallel_f=8e-15)
    u, f = .2, np.array([4.5e9,5e9,7e9,7.1e9])
    omega = 2*np.pi*f
    s = wired_network(f,b,u).s
    v_tee = s[:,1,0]  # V+=1 V, other port matched.
    i_tee = (1 - s[:,0,0] - s[:,1,0])/50
    v_in = v_tee - 1j*(omega*b.series_h-1/(omega*b.coupling_f))*i_tee
    v_end = v_in*np.cos(omega*b.delay_s) - 1j*b.line_ohm*i_tee*np.sin(omega*b.delay_s)
    i_j = v_end/(1j*omega*(b.lj0_h/np.cos(np.pi*u)))
    np.testing.assert_allclose(b.junction_current_per_volt(f,u),i_j,rtol=1e-12,atol=2e-15)


def test_original_shared_current_result_from_archived_reference():
    """Use the new network at zero length to replicate the old full-band trajectory and metrics."""
    b, mapping, _ = reference_design()
    q = calibrate()
    u = np.linspace(0,q.inverse(4.5e9),1025)
    new = summary(paired(b,u,mapping.filter_flux(u),np.array([q.frequency(x) for x in u])))
    with (RESULTS/"shared_control/tracking/cases.csv").open(newline="") as stream:
        old = next(row for row in csv.DictReader(stream) if row["case"]=="E-local5")
    for key in ("max_abs_error_hz","rms_error_hz"):
        assert abs(new[key]-float(old[key])) < .001
    for key, original in [("min_readout_power","readout_min"),("worst_actual_db","actual_db"),
                          ("worst_imposed_db","imposed_db"),("worst_additional_db","additional_db")]:
        assert abs(new[key]-float(old[original])) < 1e-8


def test_invalid_designs_biases_and_units():
    """Reject invalid physical inputs instead of silently continuing onto an unintended lobe."""
    b = Branch(150e-15,5e-9)
    for settings in (dict(delay_s=-1e-12),dict(line_ohm=0),dict(parallel_f=-1),dict(lj0_h=np.nan)):
        with pytest.raises(ValueError): replace(b,**settings)
    with pytest.raises(ValueError): b.scattering(4e9,.48)
    with pytest.raises(ValueError): b.scattering(-4e9,0)
    with pytest.raises(ValueError): b.band_power(7.1e9,6.9e9,0)
    with pytest.raises(ValueError): junction_regime(b.lj0_h,probe_hz=7e9,charging_f=0)
