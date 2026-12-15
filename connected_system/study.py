"""Match the readout, follow each notch and find the allowed mismatch in Hz."""
import numpy as np
from scipy.optimize import brentq

from filters.lc import U_MAX
from filters.reporting import write_csv
from models.transmon import charge_chi_hz, chi_hz, state

from .circuit import inverse_lj, notch_frequency, terminated_bath

CASES = ("none", "lc_shared", "lc_independent", "cpw_shared", "cpw_independent", "yan",
         "lc_dressed", "cpw_dressed")
TARGETS_S = (100e-6, 500e-6, 1e-3, 10e-3)


def settings(circuit, case, s, uq, ratio, peak):
    """For independent control keep LJ0 fixed and stay on the positive lobe."""
    kind = case.split("_")[0]
    if kind in ("none", "yan"):
        return kind, None, np.full_like(s.fq_hz, np.nan), False, False
    lj0 = inverse_lj(kind, peak)
    if case.endswith("shared"):
        uf = ratio * uq
        return kind, lj0 / np.cos(np.pi * uf), uf, False, False
    dressed = case.endswith("dressed")
    target = (circuit.qubit_mode(s.fq_hz, s.n01, bath=lambda f: 0.)["fq_loaded_hz"]
              if dressed else s.fq_hz)
    wanted = inverse_lj(kind, target)
    lj = np.clip(wanted, lj0, lj0 / np.cos(np.pi*U_MAX))
    ok = wanted == lj
    uf = np.arccos(np.clip(lj0/lj, -1, 1))/np.pi
    return kind, lj, uf, ok if not dressed else False, ok if dressed else False


def matched_circuit(base, case, s, uq, ratio, peak, target):
    """Match the external linewidth at 5 GHz by varying Ce alone."""
    if case == "none":
        return base
    def difference(ff):
        c = base.with_external_cap(ff * 1e-15)
        kind, lj, _, _, _ = settings(c, case, s, uq, ratio, peak)
        bath = terminated_bath(kind, lj)
        read = c.readout(s.fq_hz, bath, n01=s.n01)
        return float(read["kappa_ext_hz"] - target) if read["valid"] else np.nan
    previous = None
    for ff in np.geomspace(base.ce_f*1e15/8, base.ce_f*1e15*8, 81):
        residual = difference(ff)
        if np.isfinite(residual) and previous and previous[1]*residual <= 0:
            root = brentq(difference, previous[0], ff, xtol=1e-10)
            return base.with_external_cap(root*1e-15)
        previous = (ff, residual) if np.isfinite(residual) else None
    raise ValueError(f"No physical linewidth match found for {case}")


def evaluate(circuit, kind, s, lj_h=None, *, aligned=False,
             dressed_aligned=False, geometry=None):
    """Get bare and loaded rates (1/s) and the readout response (Hz).

    Only flag exact shorts we constructed. A short at the bare frequency
    needn’t suppress emission at the loaded frequency.
    """
    fq_hz, n01 = s.fq_hz, s.n01
    bath = terminated_bath(kind, lj_h, **(geometry or {}))
    if kind not in ("lc", "cpw") and (np.any(aligned) or np.any(dressed_aligned)):
        raise ValueError("Only a shunt transmission zero can short this bath node")
    zq = np.where(aligned, 0j, bath(fq_hz))
    decay = circuit.decay(fq_hz, n01, zq)
    mode = circuit.qubit_mode(fq_hz, n01, bath, exact_short=dressed_aligned)
    read = circuit.readout(fq_hz, bath=bath, n01=n01)
    g = circuit.g_hz(n01, read["fr_uncoupled_hz"], read["cmode_f"])
    chi = charge_chi_hz(s, read["fr_uncoupled_hz"], g)
    duffing = chi_hz(fq_hz, s.alpha_hz, read["fr_uncoupled_hz"], g)
    linewidth = read["kappa_hz"]
    with np.errstate(divide="ignore", invalid="ignore"):
        separation = 2 * abs(chi) / linewidth
    total_rate = mode["gamma_ext_s"] + mode["gamma_int_s"]
    two_channel_t1 = np.divide(1., total_rate, out=np.full_like(total_rate,np.inf), where=total_rate > 0)
    ok = (read["valid"] & (read["fr_hz"] >= 6.9e9) & (read["fr_hz"] <= 7.1e9)
          & (read["kappa_ext_hz"] >= 1e6) & (read["kappa_ext_hz"] <= 10e6)
          & (separation >= .10))
    return dict(**mode, two_channel_t1_s=two_channel_t1,
                bare_t1_s=decay["t1_s"], bare_gamma_ext_s=decay["gamma_ext_s"],
                delta_q_hz=mode["fq_loaded_hz"]-fq_hz,
                gamma_flat_s=decay["gamma_flat_s"], gamma_harmonic_s=decay["gamma_harmonic_s"],
                g_hz=g, chi_hz=chi, duffing_chi_hz=duffing, ratio=separation, readout_ok=ok,
                **{k:read[k] for k in ("fr_hz","fr_uncoupled_hz","kappa_ext_hz",
                                        "kappa_int_hz","kappa_hz","cmode_f","participation","valid")})


def trajectory(circuit, case, s, uq, ratio, peak):
    kind, lj, uf, aligned, dressed = settings(circuit, case, s, uq, ratio, peak)
    y = evaluate(circuit, kind, s, lj, aligned=aligned,
                 dressed_aligned=dressed)
    fn = notch_frequency(kind, lj) if lj is not None else np.full_like(s.fq_hz, np.nan)
    return dict(uq=uq, uf=uf, fq_hz=s.fq_hz, alpha_hz=s.alpha_hz, n01=s.n01,
                notch_hz=fn, delta_hz=fn-s.fq_hz, loaded_delta_hz=fn-y["fq_loaded_hz"],
                lj_h=lj if lj is not None else np.nan, bare_aligned=aligned,
                dressed_aligned=dressed,
                **y)


def intervals(grid, passed, qualifies, *, precision_hz=100.):
    """Refine every sampled change of state. Keep disconnected and scan-limited intervals.

    passed is a bias-by-mismatch boolean matrix. qualifies accepts paired row indices
    and mismatches, so each bisection evaluates all crossing brackets in one batch.
    A finite sampling grid can miss an island entirely between two probes.
    """
    grid = np.asarray(grid, dtype=float)
    passed = np.asarray(passed, dtype=bool)
    if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0) or passed.ndim != 2 or passed.shape[1] != len(grid)
            or not np.isfinite(precision_hz) or precision_hz <= 0):
        raise ValueError("Ordered finite grid, matching rows and positive precision required")
    row, col = np.nonzero(passed[:, :-1] != passed[:, 1:])
    left, right = grid[col].copy(), grid[col + 1].copy()
    left_pass = passed[row, col]
    while left.size and np.max(right - left) > precision_hz:
        mid = (left + right) / 2
        same = qualifies(row, mid) == left_pass
        left = np.where(same, mid, left)
        right = np.where(same, right, mid)
    # Use the feasible side of each bracket so an exported finite edge qualifies.
    edges = np.where(left_pass, left, right)
    result = []
    for i, flags in enumerate(passed):
        boundaries = list(edges[row == i])
        if flags[0]:
            boundaries.insert(0, grid[0])
        if flags[-1]:
            boundaries.append(grid[-1])
        result.append(list(zip(boundaries[::2], boundaries[1::2], strict=True)))
    return result


def intersection(families):
    """Keep all shared intervals, including isolated points."""
    common = [(-np.inf, np.inf)]
    for family in families:
        common = [(max(a, c), min(b, d)) for a, b in common for c, d in family
                  if max(a, c) <= min(b, d)]
        if not common:
            break
    return common


def _physical_band(kind, fq, lj0, **geometry):
    """Reachable delta bounds for an independent flux at the fixed qubit bias."""
    return (notch_frequency(kind, lj0 / np.cos(np.pi * U_MAX), **geometry) - fq,
            notch_frequency(kind, lj0, **geometry) - fq)


def _flux(kind, freq, lj0, **geometry):
    """Convert a reachable frequency back to positive flux."""
    cosine = np.clip(lj0 / inverse_lj(kind, freq, **geometry), -1., 1.)
    # Roundoff in LJ looks like a small flux near the quadratic maximum.
    cosine = np.where(1 - cosine <= 8*np.finfo(float).eps, 1., cosine)
    return np.arccos(cosine) / np.pi


def _contains(family, x):
    return next(((a, b) for a, b in family if a <= x <= b), None)


def _margin(families, centers):
    """Signed lower/upper edges of the common additive error about each row's center."""
    around = [_contains(family, c) for family, c in zip(families, centers, strict=True)]
    if any(pair is None for pair in around):
        return np.nan, np.nan
    return max(pair[0] - c for pair, c in zip(around, centers, strict=True)), min(
        pair[1] - c for pair, c in zip(around, centers, strict=True))


def _edge_change(fine, coarse):
    """Check edge shifts and count changes in the number of intervals."""
    errors = [abs(x - y) for f, c in zip(fine, coarse, strict=True) if len(f) == len(c)
              for pf, pc in zip(f, c, strict=True) for x, y in zip(pf, pc, strict=True)]
    changes = sum(len(f) != len(c) for f, c in zip(fine, coarse, strict=True))
    return max(errors, default=np.nan), changes


def mismatch_windows(kind, circuit, q, uq, ratio, peak, grid, **geometry):
    """Vary LJ at fixed bias. Only part of the signed mismatch grid is reachable with fixed LJ0."""
    s = state(q, uq)
    fq = s.fq_hz
    row_indices = np.arange(len(fq))
    def response(row, delta):
        lj = inverse_lj(kind, fq[row] + delta, **geometry)
        return evaluate(circuit, kind, s[row], lj, geometry=geometry)

    # Split larger meshes by bias to limit simultaneous temporary complex arrays.
    maps = {}
    for row in np.array_split(row_indices, 8):
        result = response(row[:, None], grid)
        for key in ('t1_s', 'chi_hz', 'kappa_ext_hz', 'kappa_hz', 'fr_hz', 'ratio', 'readout_ok'):
            maps.setdefault(key, []).append(result[key])
    maps = {k: np.concatenate(v) for k, v in maps.items()}
    lj0 = inverse_lj(kind, peak, **geometry)
    nominal_flux = ratio * uq
    nominal_lj = lj0 / np.cos(np.pi * nominal_flux)
    delta_nom = notch_frequency(kind, nominal_lj, **geometry) - fq
    nominal = evaluate(circuit, kind, s, nominal_lj, geometry=geometry)
    lo, hi = _physical_band(kind, fq, lj0, **geometry)
    archive = dict(**maps, uq=uq, fq_hz=fq, delta_hz=grid, nominal_delta_hz=delta_nom,
                   nominal_uf=nominal_flux, nominal_t1_s=nominal["t1_s"],
                   nominal_readout_ok=nominal["readout_ok"], physical_low_hz=lo,
                   physical_high_hz=hi)
    results, summary, refinements, band_rows = [], [], [], []
    bounds_for_plot = {}
    for target in TARGETS_S:
        for joint in (False, True):
            criterion = 'lifetime_readout' if joint else 'lifetime'
            tags = dict(kind=kind, target_s=target, criterion=criterion)
            def qualifies(row, delta):
                y = response(row, delta)
                return (y['t1_s'] >= target) & (y['readout_ok'] if joint else True)

            passed = (maps['t1_s'] >= target) & (maps['readout_ok'] if joint else True)
            fine = intervals(grid, passed, qualifies)
            coarse = intervals(grid[::2], passed[::2, ::2],
                               lambda row, d: qualifies(row * 2, d))
            max_edge, changed = _edge_change(fine[::2], coarse)
            common = intersection(fine)
            common_coarse = intersection(coarse)
            envelope_change, envelope_count_change = _edge_change([common], [common_coarse])
            refinements.append(dict(**tags, fine_biases=len(fq), coarse_biases=len(fq[::2]),
                fine_step_hz=grid[1]-grid[0], coarse_step_hz=grid[2]-grid[0], bracket_hz=100.,
                changed_component_counts=changed, max_shared_bias_edge_change_hz=max_edge,
                changed_common_component_count=envelope_count_change,
                max_common_edge_change_hz=envelope_change))
            physical_families = []
            bounds_for_plot[target, joint] = fine
            nominal_pass = (nominal['t1_s'] >= target) & (nominal['readout_ok'] if joint else True)
            for i, family in enumerate(fine):
                physical = intersection([family, [(lo[i], hi[i])]])
                physical_families.append(physical)
                fields = dict(**tags, uq=uq[i], fq_hz=fq[i], nominal_uf=nominal_flux[i],
                    nominal_delta_hz=delta_nom[i], nominal_pass=nominal_pass[i],
                    physical_low_hz=lo[i], physical_high_hz=hi[i])
                for j, (a, b) in enumerate(family or [(np.nan, np.nan)]):
                    start, stop = max(a, lo[i]), min(b, hi[i])
                    reachable = start <= stop
                    results.append(dict(**fields, component=j if family else -1,
                        low_hz=a, high_hz=b, low_at_scan_limit=a == grid[0],
                        high_at_scan_limit=b == grid[-1], contains_zero=a <= 0 <= b,
                        contains_nominal=a <= delta_nom[i] <= b, reachable=reachable,
                        reachable_low_hz=start if reachable else np.nan,
                        reachable_high_hz=stop if reachable else np.nan,
                        uf_min=_flux(kind, fq[i]+stop, lj0, **geometry) if reachable else np.nan,
                        uf_max=_flux(kind, fq[i]+start, lj0, **geometry) if reachable else np.nan))
            for name, families in [('artificial', fine), ('independent_flux', physical_families)]:
                shared_bounds = intersection(families)
                for j, (a, b) in enumerate(shared_bounds or [(np.nan, np.nan)]):
                    band_rows.append(dict(**tags, perturbation=name, component=j if shared_bounds else -1,
                        common_low_hz=a, common_high_hz=b))
                zero_low, zero_high = _margin(families, np.zeros_like(fq))
                nom_low, nom_high = _margin(families, delta_nom)
                summary.append(dict(**tags, perturbation=name, all_nominal_pass=nominal_pass.all(),
                    nominal_pass_biases=nominal_pass.sum(), total_biases=len(fq),
                    nominal_min_t1_s=min(nominal['t1_s']),
                    min_nominal_ratio=min(nominal['ratio']), max_abs_nominal_delta_hz=max(abs(delta_nom)),
                    common_components=len(shared_bounds), worst_zero_low_hz=zero_low,
                    worst_zero_high_hz=zero_high, worst_additional_low_hz=nom_low,
                    worst_additional_high_hz=nom_high))
    return archive, bounds_for_plot, (results, summary, refinements, band_rows)


def mismatch_scan(out, circuits, qubit, uq, ratio, peak_hz):
    """Evaluate 129 fluxes and nested 2.5/5 MHz artificial displacements, including ±750 MHz."""
    out = out / "tolerance"
    out.mkdir(parents=True, exist_ok=True)
    uq = np.linspace(min(uq), max(uq), 129)
    grid = np.linspace(-750e6, 750e6, 601)
    tables = {name: [] for name in ('intervals', 'summary', 'refinement', 'common_intervals')}
    plot_data = {}
    for kind in ('lc', 'cpw'):
        archive, bounds, rows = mismatch_windows(kind, circuits[kind], qubit, uq, ratio, peak_hz, grid)
        np.savez_compressed(out/(kind+'_mismatch_grid.npz'), **archive)
        plot_data[kind] = archive, bounds
        for destination, extra in zip(tables.values(), rows, strict=True):
            destination.extend(extra)
    for name, rows in tables.items():
        write_csv(out/(name+'.csv'), rows)
    return plot_data
