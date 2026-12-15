"""Charge-drive Floquet spectrum, sidebands and multiphoton crossings. Use Hz."""
from dataclasses import replace
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.constants import h
from scipy.optimize import brentq, minimize_scalar

from filters.reporting import write_csv
from models.transmon import calibrate, state, charge_chi_hz

from .circuit import readout_voltage, Circuit, terminated_bath


def _floquet_eigensystem(qs, pump_hz, charge_drive_hz, harmonics):
    """Diagonalize the charge drive in Fourier sectors −k through k.

    H/h = diag(Ej/h) + 2*charge_drive_hz*n*cos(2π fp t). The periodic part
    uses exp(+i k ωp t), hence an e,k -> g,m photon has f=fe−fg+(m−k)fp.
    The prescribed drive leaves out cavity dynamics (Dumas et al., 2402.06615).
    """
    fp = np.asarray(pump_hz)
    orders = np.arange(-harmonics, harmonics+1)
    levels = qs.levels_hz.shape[-1]
    diagonal = qs.levels_hz[..., None, :] + orders[:, None]*fp[..., None, None]
    link = np.diag(np.ones(len(orders)-1), 1)
    H = np.kron(link+link.T, qs.charge*np.asarray(charge_drive_hz)[..., None, None])
    idx = np.arange(H.shape[-1])
    H[...,idx,idx] = diagonal.reshape(diagonal.shape[:-2]+(-1,))
    return np.linalg.eigh(H)


def floquet_pair(qs, pump_hz, charge_drive_hz, harmonics=4):
    """Driven g/e doublet and Fourier charge elements for ±2, ±4 pump sidebands.

    At ng=0 the charge operator is odd under parity, so the g/e sidebands
    carry even pump orders. An overlap below one half flags ambiguity.
    """
    if harmonics < 2:
        raise ValueError("Retain at least two pump harmonics")
    energies, vectors = _floquet_eigensystem(qs,pump_hz,charge_drive_hz,harmonics)
    levels = qs.levels_hz.shape[-1]
    sectors = 2*harmonics+1
    weights = vectors[...,harmonics*levels:harmonics*levels+2,:]**2
    assigned = np.argmax(weights, axis=-1)
    overlap = weights.max(axis=-1).min(axis=-1)
    pair = np.take_along_axis(energies, assigned, axis=-1)
    modes = np.take_along_axis(vectors, assigned[...,None,:], axis=-1)
    modes = modes.reshape(modes.shape[:-2]+(sectors, levels, 2))
    ground = modes[...,0] @ qs.charge
    excited = modes[...,1]
    matrix = {}
    for order in (0, 2, -2, 4, -4):
        m, k = max(0, order), max(0, -order)
        length = sectors-abs(order)
        matrix[order] = abs(np.sum(ground[...,m:m+length,:]*excited[...,k:k+length,:],axis=(-2,-1)))
    return pair[...,1]-pair[...,0], matrix, overlap


def conditional_field(s, fp, coupling, width, incident_n, harmonics=6):
    """Solve n [1 + (2 δf(n)/width)²] = incident_n on the e-like branch.

    Reference the quasienergy slope to the weak ground-state pull (Hz).
    Keep the linewidth fixed. Skip mixed or nonmonotonic branches.
    """
    levels = len(s.levels_hz)
    delta = -s.levels_hz
    ground = coupling**2*np.sum(s.charge[0]**2*(1/(delta+fp)+1/(delta-fp)))
    def pull(n):
        if n == 0:
            return 2*charge_chi_hz(s,fp,coupling*s.n01),1.
        _,v = _floquet_eigensystem(s,fp,coupling*np.sqrt(n),harmonics)
        w = v[harmonics*levels+1]**2
        mode = v[:,w.argmax()].reshape(-1,levels)
        # Hellmann-Feynman derivative of the two adjacent-sector blocks.
        derivative = coupling*np.sum(mode[1:]*(mode[:-1]@s.charge))/np.sqrt(n)
        return derivative-ground,w.max()

    def residual(n):
        shift,overlap = pull(n)
        if overlap<=.5:
            raise ValueError("No majority e branch")
        return n*(1+(2*shift/width)**2)-incident_n

    weak = pull(0)[0]
    if incident_n == 0:
        return dict(weak_pull_hz=weak,occupation=0.,pull_hz=weak,overlap=1.,resolved=True)
    failed = dict(weak_pull_hz=weak,occupation=np.nan,pull_hz=np.nan,overlap=np.nan,
                  resolved=False)
    try:
        points = np.linspace(0.,incident_n,17)
        y = np.array([residual(n) for n in points])
        if np.any(np.diff(y)<=0):
            return failed
        n = brentq(residual,0.,incident_n,xtol=min(1e-8,1e-8*incident_n))
        step = min(1e-5,n/2)
        if abs(residual(n))>1e-6 or residual(n+step)<=residual(n-step):
            return failed
    except ValueError:
        return failed
    shift,weight = pull(n)
    return dict(weak_pull_hz=weak,occupation=n,pull_hz=shift,overlap=weight,resolved=True)


def line_emission(c,qs,bath,pump,vr,harmonics=4):
    """Estimate g/e emission into a linear load at fixed voltage (Kohler, 1707.06494)."""
    gap,m,overlap = floquet_pair(qs,pump,c.drive_hz(vr),harmonics)
    carrier = c.qubit_mode(gap,m[0],bath)
    bands = {}
    for order in (2,-2,4,-4):
        f = abs(carrier["fq_loaded_hz"] + order*pump)
        bands[order] = c.decay(f,m[order],bath(f))["gamma_ext_s"]
    down = carrier["gamma_ext_s"] + bands[2] + bands[4]
    up = bands[-2] + bands[-4]
    return dict(stark_hz=gap-qs.fq_hz, overlap=overlap,
                loaded_gap_hz=carrier["fq_loaded_hz"], down_s=down, up_s=up,
                plus2_s=bands[2], minus2_s=bands[-2], outer_s=bands[4]+bands[-4])


def three_photon_gap(design, q, n, levels=15, harmonics=7):
    """Find the |1,0> ↔ |6,−3> gap by bare pair weight.

    This local search assumes an isolated pair. The broader scan below
    checks the actual partner when crossings overlap.
    """
    c = design.circuit
    def evaluate_bias(u):
        s = state(q,u,levels)
        bath = terminated_bath("cpw",design.inductance(u),**design.geometry)
        r = c.readout(s.fq_hz,bath,n01=s.n01)
        vr = readout_voltage(r, n)
        drive = c.drive_hz(vr)
        energies, vectors = _floquet_eigensystem(s,r["fr_hz"],drive,harmonics)
        weights = vectors[[harmonics*levels+1,(harmonics-3)*levels+6],:]**2
        indices = np.argsort(weights.sum(axis=0))[-2:]
        return dict(fq_hz=s.fq_hz, gap_hz=abs(np.diff(energies[indices])[0]),
                    max_e_overlap=weights[0].max(), pair_weight=weights[:,indices].sum()/2)
    bounds = (q.inverse(5.34e9), q.inverse(5.28e9))
    result = minimize_scalar(lambda u:evaluate_bias(u)["gap_hz"],bounds=bounds,method="bounded",
                             options=dict(xatol=1e-12))
    if not result.success:
        raise ValueError("Could not isolate the three-photon resonance")
    return evaluate_bias(result.x)


def crossing(q, drive, *, levels=15, harmonics=7, transition=(1, 6, 3)):
    """Refine |j,0> ↔ |l,−m> in the 4.5–5.5 GHz bare band.

    drive(u, s) supplies (fp, D) in Hz for Hdrive/h = 2 D n cos(2π fp t).
    An encounter changes the energy rank carrying the largest |j,0> weight.
    Follow each rank change locally, even if the gap is much smaller than a
    mesh step. Near overlapping resonances the partner can be a mixture.
    """
    j, l, m = transition
    if j not in (0, 1) or not 2 <= l < levels or not 1 <= m <= harmonics:
        raise ValueError("The chosen transition must fit the retained Floquet basis")
    start = q.inverse(min(5.5e9, q.frequency(0.)))
    stop = q.inverse(4.5e9)

    @lru_cache(None)
    def inputs(u):
        s = state(q, u, levels)
        fp, amp = drive(u, s)
        return s, float(fp), float(amp)

    def detuning(u):
        s, fp, _ = inputs(u)
        return s.levels_hz[l] - s.levels_hz[j] - m*fp

    if detuning(start)*detuning(stop) > 0:
        return None
    u0 = brentq(detuning, start, stop, xtol=1e-14)
    s0, fp, amp = inputs(u0)
    bare = s0.fq_hz
    if amp == 0.:
        return dict(uq=u0, fq_hz=bare, pump_hz=fp, drive_hz=0., bare_fq_hz=bare,
                    gap_hz=0., max_e_overlap=1., pair_weight=1., high_level_hz=s0.levels_hz[l],
                    target_weight=1., partner_level=l, partner_order=m, assignment="bare")

    initial = harmonics*levels + j
    target = (harmonics-m)*levels + l

    @lru_cache(None)
    def spectrum(u):
        s, fp, amp = inputs(u)
        values, vectors = _floquet_eigensystem(s, fp, amp, harmonics)
        weights = vectors**2
        return values, weights, np.argmax(weights[initial])

    def brackets(a, b):
        ra, rb = spectrum(a)[2], spectrum(b)[2]
        if abs(ra-rb) == 1:
            yield a, b, min(ra, rb)
        elif ra != rb and b-a > 1e-11:
            mid = (a+b)/2
            yield from brackets(a, mid)
            yield from brackets(mid, b)

    def refine(a, b, rank):
        def gap2(du):
            energies = spectrum(a+du)[0]
            return (energies[rank+1] - energies[rank])**2
        sol = minimize_scalar(gap2, bounds=(0., b-a), method="bounded", options={"xatol":1e-14})
        if not sol.success:
            raise ValueError("Floquet gap search failed")
        u = a+sol.x
        s, fp, amp = inputs(u)
        energies, w, _ = spectrum(u)
        pair = w[:, rank:rank+2].sum(axis=1)
        weight = (pair[initial] + pair[target])/2
        pair[initial] = 0.
        sector, partner = divmod(int(pair.argmax()), levels)
        gap = energies[rank+1] - energies[rank]
        # Partner identification concerns the two-dimensional spectral
        # subspace. Neither hybridized eigenstate need be mostly |j,0>.
        assignment = "resolved" if pair[target] > .5 else "mixed"
        if gap < 1.:
            assignment = "crossing"  # Unresolved below 1 Hz, including symmetry zeros.
        return dict(uq=u, fq_hz=s.fq_hz, pump_hz=fp, drive_hz=amp, bare_fq_hz=bare,
                    gap_hz=gap, max_e_overlap=w[initial].max(), pair_weight=weight,
                    high_level_hz=s.levels_hz[l], target_weight=pair[target],
                    partner_level=partner, partner_order=harmonics-sector, assignment=assignment)

    # Cover Stark shifts of both participants. Keep a near-edge root in band.
    left = q.inverse(min(bare+80e6, q.frequency(start)))
    right = q.inverse(max(bare-80e6, 4.5e9))
    mesh = np.linspace(left, right, 11)
    candidates = []
    for a, b in zip(mesh[:-1], mesh[1:], strict=True):
        for lo, hi, rank in brackets(a, b):
            # Omit unrelated, remote sectors with negligible target weight.
            scores = [spectrum(u)[1][target,rank:rank+2].sum() for u in (lo,hi)]
            if max(scores) > .03:
                candidates.append(refine(lo,hi,rank))
    return max(candidates, key=lambda x: x["target_weight"], default=None)


def catalog(out):
    """Search at 7 GHz and the nominal ten-photon voltage.

    Keep mixed assignments for both initial states, levels 2–8 and 1–4 photons.
    """
    q = calibrate()
    c = Circuit.from_targets(state(q, q.inverse(5e9)).n01)
    fp = 7e9
    vrms = np.sqrt(10*h*fp/c.cr_f)
    amp = c.drive_hz(vrms)
    rows = []
    for ng in (0., .125, .25, .375, .5):
        device = replace(q, ng=ng)
        for transition in product((0, 1), range(2, 9), range(1, 5)):
            row = crossing(device, lambda u,s: (fp,amp), transition=transition)
            if row is not None:
                j, l, m = transition
                rows.append(dict(ng=ng, initial=j, target=l, absorbed=m, vrms_v=vrms, **row))
    write_csv(out/"multiphoton_catalog.csv", rows)
    return rows
