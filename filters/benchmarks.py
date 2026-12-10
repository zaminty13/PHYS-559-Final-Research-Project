"""Project operating bands and power metrics for a held, matched two-port."""

import numpy as np

from filters.reporting import magnitude_db


CANDIDATE_BAND_HZ = (4.5e9, 5.5e9)
READOUT_BAND_HZ = (6.9e9, 7.1e9)
READOUT_HZ = 7e9
MIN_READOUT_POWER = 0.90
MISMATCH_HZ = 10e6


def evaluate_requirement(evaluate):
    """Sample the original 1 MHz candidate grid and 0.5 MHz readout grid in one solve."""
    candidates = np.linspace(*CANDIDATE_BAND_HZ, 1001)
    guard = np.linspace(*READOUT_BAND_HZ, 401)
    through = evaluate(np.concatenate((candidates, guard))).s[:, 1, 0]
    rejection = -magnitude_db(through[:candidates.size])
    guard_s21 = through[candidates.size:]
    center = guard_s21[np.searchsorted(guard, READOUT_HZ)]
    floor = float(np.min(abs(guard_s21) ** 2))
    worst = int(np.argmin(rejection))
    return dict(
        readout_7ghz_power=abs(center) ** 2, readout_7ghz_db=float(magnitude_db(center)),
        min_readout_band_power=floor, min_readout_band_db=float(10 * np.log10(floor)),
        meets_readout_requirement=floor >= MIN_READOUT_POWER,
        worst_candidate_attenuation_db=float(rejection[worst]),
        worst_candidate_frequency_hz=candidates[worst], readout_requirement_power=MIN_READOUT_POWER,
        readout_band_low_hz=guard[0], readout_band_high_hz=guard[-1],
        candidate_band_low_hz=candidates[0], candidate_band_high_hz=candidates[-1],
    )
