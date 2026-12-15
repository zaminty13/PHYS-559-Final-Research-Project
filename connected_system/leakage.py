"""Propagate the prescribed voltage independently of the Floquet solver.

Count line emission only. Initial escape from e includes decay to g and
higher-state leakage. It doesn’t give a long-time population decay rate.
"""
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0

from filters.reporting import broadcast_rows, write_csv
from models.transmon import calibrate, state

from .circuit import readout_voltage, terminated_bath
from .nonlinear import drive_field


def _period(qs, pump, amplitude, steps):
    """Propagate one pump cycle with fourth-order symmetric splitting.

    Integrate each cosine kick in the charge basis. The three symmetric
    substeps cancel the cubic error. Time is in pump cycles.
    """
    levels = qs.levels_hz/pump[:, None]
    charges, basis = np.linalg.eigh(qs.charge)
    drive = 2*amplitude[:, None]*charges/pump[:, None]
    t = np.arange(steps)/steps
    a = 1/(2-2**(1/3))
    phase = np.sin(2*np.pi*(t[:, None]+np.array([0.,a,1-a,1.])/steps))
    kick = np.exp(-1j*np.diff(phase)[:, :, None, None]*drive)
    # D U diag(kick) U^T D acts from the left; D is a free half step.
    drift = [np.exp(-1j*np.pi*b*levels/steps)[..., None]*basis for b in (a,1-2*a,a)]
    path = np.empty((steps+1, *basis.shape), complex)
    path[0] = np.eye(levels.shape[1])
    for i in range(steps):
        u = path[i]
        for j, d in enumerate(drift):
            u = d @ (kick[i,j,...,None] * (d.swapaxes(-2,-1) @ u))
        path[i+1] = u
    return t, path


def _modes(qs, pump, amplitude, steps):
    """Lift g and e to their bare energy zones by their period-averaged overlap."""
    t, path = _period(qs, pump, amplitude, steps)
    values, vectors = np.linalg.eig(path[-1])
    energy = -np.angle(values)/(2*np.pi)
    modes = (path[:-1] @ vectors)*np.exp(2j*np.pi*t[:,None,None,None]*energy[:,None,:])
    # For this 4.5–5.5 GHz qubit and ~7 GHz pump the e branch is in zone +1.
    phase = np.exp(2j*np.pi*t[:,None,None])
    g = abs(np.mean(modes[:,:,0,:],axis=0))**2
    exc = abs(np.mean(modes[:,:,1,:]*phase,axis=0))**2
    ig, ie = g.argmax(axis=-1), exc.argmax(axis=-1)
    overlap = np.minimum(g.max(axis=-1), exc.max(axis=-1))
    if np.any(ig==ie):
        raise ValueError("Ambiguous driven-state assignment")
    index = np.arange(len(pump))
    modes.swapaxes(-2,-1)[:,index,ie] *= phase
    energy[index,ie] += 1
    return modes, energy*pump[:,None], ig, ie, overlap


def rates(design, qs, lj, read, photons, steps=128):
    """Sum positive-frequency emission to all other states on the Fourier mesh.

    <u_j|n|u_e> at harmonic −m emits at (Ee−Ej)/h + m fp. Use the same
    susceptance loading as the doublet calculation for the g/e carrier. Other
    levels use leading-order unshifted quasienergies. Results near additional
    resonances are sensitive to this choice and to the transmon truncation.
    """
    c, geo = design.circuit, design.geometry
    pump = read["fr_hz"]
    vr = readout_voltage(read, photons)
    angle, _ = drive_field(c, qs, pump, vr, lj, geo, design.count)
    probe_l = lj/j0(angle)
    amplitude = c.drive_hz(vr)
    return emission(c, qs, pump, amplitude, "cpw", probe_l, geo, steps)


def emission(c, qs, pump, amplitude, kind, probe_l, geo, steps=128):
    """Line emission at a specified local drive, including odd sidebands for nonzero ng."""
    modes, energy, ig, ie, overlap = _modes(qs, pump, amplitude, steps)
    idx = np.arange(len(pump))
    excited = modes.swapaxes(-2,-1)[:,idx,ie]
    matrix = modes.conj().swapaxes(-2,-1) @ (qs.charge @ excited[...,None])
    charge = abs(np.fft.ifft(matrix[...,0],axis=0))
    order = np.fft.fftfreq(steps, 1/steps)[:,None,None]
    gap = energy[idx,ie]-energy[idx,ig]
    carrier = c.qubit_mode(gap, charge[0,idx,ig], terminated_bath(kind,probe_l,**geo))
    freq = energy[idx,ie,None]-energy + order*pump[:,None]
    freq[:,idx,ig] += carrier["fq_loaded_hz"]-gap
    f = np.where(freq==0., pump[:,None], abs(freq))
    bath = terminated_bath(kind,None if probe_l is None else probe_l[:,None],**geo)
    emitted = c.decay(f,charge,bath(f))["gamma_ext_s"]
    emitted[0,idx,ig] = carrier["gamma_ext_s"]
    pair = emitted[:,idx,ig]
    down = np.sum(np.where(freq[:,idx,ig]>0., pair, 0.),axis=0)
    up = np.sum(np.where(freq[:,idx,ig]<0., pair, 0.),axis=0)
    emitted[:,idx,ig] = emitted[:,idx,ie] = 0.
    emitted[freq<=0.] = 0.
    leakage = emitted.sum(axis=(0,2))
    im, final = np.unravel_index(emitted.transpose(1,0,2).reshape(len(idx),-1).argmax(axis=1),
                                 (steps,energy.shape[1]))
    return dict(overlap=overlap, gap_hz=gap, down_s=down, up_s=up, leakage_s=leakage,
                escape_s=down+leakage, leading_leak_hz=freq[im,idx,final],
                leading_leak_s=emitted[im,idx,final])


def pulse_escape(qs,pump,amplitude,holds,*,ramp=320,steps=64,envelope="sin2",during=False):
    """Propagate from e through a symmetric sin² or sin⁴ voltage pulse.

    With whole cycles and real symmetric H, ramp-down is the transpose
    of ramp-up. Only the g/e columns are needed. No loss or feedback.
    """
    if ramp < 1 or not isinstance(ramp,int):
        raise ValueError("Require a positive integer number of ramp cycles")
    levels = qs.levels_hz/pump[:,None]
    charges, basis = np.linalg.eigh(qs.charge)
    drive = 2*amplitude[:,None]*charges/pump[:,None]
    a = 1/(2-2**(1/3))
    # Integrate the modulated cosine exactly on each kick. Time is in pump cycles.
    t = (np.arange(ramp*steps)[:,None]+np.array([0.,a,1-a,1.]))/steps
    x = 2*np.pi*t
    lo,hi = 1-1/(2*ramp),1+1/(2*ramp)
    integral = .5*np.sin(x)-.25*(np.sin(lo*x)/lo+np.sin(hi*x)/hi)
    if envelope == "sin4" and ramp>1:
        lo,hi = 1-1/ramp,1+1/ramp
        integral += -.125*np.sin(x)+.0625*(np.sin(lo*x)/lo+np.sin(hi*x)/hi)
    elif envelope != "sin2":
        raise ValueError("Use sin2 or sin4 with at least two ramp cycles")
    area = np.diff(integral)
    drift = [np.exp(-1j*np.pi*b*levels/steps)[...,None]*basis for b in (a,1-2*a,a)]
    up = np.broadcast_to(np.eye(levels.shape[1])[:,:2],(*levels.shape,2))
    for kicks in area:
        for d,delta in zip(drift,kicks,strict=True):
            up = d @ (np.exp(-1j*delta*drive)[...,None]*(d.swapaxes(-2,-1)@up))
    _, path = _period(qs,pump,amplitude,steps)
    # Project onto the complement directly. Subtracting from 1 loses tiny leakage.
    if np.max(abs(up.conj().swapaxes(-2,-1)@up-np.eye(2)))>1e-7:
        raise ValueError("Nonunitary ramp")
    ge_basis = np.linalg.qr(up.conj())[0]
    results, plateau = [], []
    for cycles in holds:
        top = np.linalg.matrix_power(path[-1],int(cycles)) @ up[...,1:]
        norm = np.sum(abs(top[...,0])**2,axis=-1)
        if np.max(abs(norm-1))>1e-7:
            raise ValueError("Nonunitary plateau")
        lost = top - ge_basis @ (ge_basis.conj().swapaxes(-2,-1) @ top)
        results.append(np.sum(abs(lost[...,0])**2,axis=-1)/norm)
        if during:
            plateau.append(np.sum(abs(top[...,2:,0])**2,axis=-1)/norm)
    if during:
        return np.asarray(plateau), np.asarray(results)
    return np.asarray(results)


def pulse_study(out,designs,resonances):
    """Probe a resolved avoided crossing, including nearby detuned control points."""
    import matplotlib.pyplot as plt
    q = calibrate()
    offsets = np.array([-10.,-1.,-.25,0.,.25,1.,10.])*1e6
    holds = np.arange(0,5601,140)
    rows = []
    fig,axes = plt.subplots(1,2,figsize=(10.2,4.1),layout="constrained")
    for i,name in enumerate(("single","single_800")):
        d = designs[name]
        c = d.circuit
        for n in (1.,10.):
            f0 = next(r["fq_hz"] for r in resonances if r["design"]==name and
                      r["levels"]==15 and r["readout_photons"]==n)
            u = np.array([q.inverse(f0+df) for df in offsets])
            bath = terminated_bath("cpw",d.inductance(u),**d.geometry)
            for levels,steps in ((13,64),(15,128)):
                s = state(q,u,levels)
                ro = c.readout(s.fq_hz,bath,n01=s.n01)
                fp = ro["fr_hz"]
                vr = readout_voltage(ro, n)
                drive = c.drive_hz(vr)
                leak = pulse_escape(s,fp,drive,holds,steps=steps)
                rows.extend(broadcast_rows(dict(fq_hz=s.fq_hz,offset_hz=offsets,pump_hz=fp,
                    ramp_s=320/fp,plateau_s=holds[:,None]/fp,p_outside_ge=leak),
                    design=name,readout_photons=n,levels=levels,steps_per_cycle=steps))
            for j,style in ((3,"-"),(6,"--")):
                color = ("#087e83","#3961a0")[i] if n==10 else "#ad5313"
                label = f"{int(n)} photon" + ("s" if n>1 else "") + (" · center" if j==3 else " · +10 MHz")
                axes[i].plot(holds*1e9/fp[j],leak[:,j],style,color=color,label=label)
        axes[i].set(xlabel="Plateau duration (ns)",ylabel="Population outside g and e",
                    title=("600 / 100 fF","800 / 200 fF")[i],yscale="log",ylim=(1e-12,2))
        axes[i].grid(alpha=.2)
    fig.suptitle("Three-photon resonance   /   Prescribed voltage pulse, no dissipation")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    fig.savefig(Path(out)/"pulse_leakage.png",dpi=165)
    plt.close(fig)
    write_csv(Path(out)/"pulse_leakage.csv",rows)


def run(out, designs):
    """First 100/s escape-rate crossing resolved by the sampled bias and drive grid."""
    q = calibrate()
    uq = np.linspace(0., q.inverse(4.5e9), 33)
    qs = state(q, uq, 13)
    rows = []
    for name, design in designs.items():
        lj = design.inductance(uq)
        bath = terminated_bath("cpw",lj,**design.geometry)
        read = design.circuit.readout(qs.fq_hz,bath,n01=qs.n01)
        def measure(n):
            return rates(design, qs, lj, read, n)
        def margin(n):
            y = measure(n)
            return max(y["escape_s"])-100 if min(y["overlap"])>.5 else np.nan
        grid = (0.,1.,5.,10.,15.,20.,25.,28.,30.)
        crossed = False
        for n in grid:
            y = measure(n)
            if not crossed and min(y["overlap"]) <= .5:
                crossed = True  # Censor after an ambiguous branch.
            if not crossed and max(y["escape_s"])>=100:
                crossed = True
                root = brentq(margin,previous,n,xtol=.01) if n else 0.
                rows.extend(broadcast_rows(dict(fq_hz=qs.fq_hz,**measure(root)), design=name,
                                  readout_photons=root, threshold=True))
            rows.extend(broadcast_rows(dict(fq_hz=qs.fq_hz,**y), design=name, readout_photons=n,
                              threshold=False))
            previous = n
    write_csv(Path(out)/"leakage.csv",rows)
