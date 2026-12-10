"""Shift-tolerant cost, offline (docs/PREREG.md, 2026-12-10): does a column-shift-tolerant comparison of DINOv2
tokens pick a better candidate than arm A's cell-by-cell cost? Descriptive, with one go/no-go line.

    ext/venv/bin/python -m jepa.shiftcost          # -> results/shiftcost.json

CPU only, on the stored latents of the MAP01-03 recordings.
"""
import json

import numpy as np
import torch
from scipy.stats import spearmanr

from jepa import j3
from jepa.probe import wrap
from jepa.record import ROOT

LATENTS, DATA = ROOT / 'ext/runs/latents/dinov2s14_p2', ROOT / 'ext/data'
SOURCES = [f'{m}_{k}' for m in ('MAP01', 'MAP02', 'MAP03') for k in ('random', 'replay')]
GOALS, NEAR, FAR, SEED, SHIFT = 300, 8, 100, 15, 3
LAMBDAS = (0.0, 0.02, 0.05, 0.1, 0.2)
ROWS, COLS = 6, 8
ANGLE_BINS = (0, 15, 30, 45, 60, 180)


def shifted(z, g):
    """z [N, 6, 8, D], g [6, 8, D] -> [N, 2*SHIFT+1]: mean squared difference over the overlapping columns."""
    out = []
    for d in range(-SHIFT, SHIFT + 1):
        a, b = (z[:, :, d:], g[:, :COLS - d]) if d >= 0 else (z[:, :, :d], g[:, -d:])
        out.append(((a - b) ** 2).mean((1, 2, 3)))
    return np.stack(out, 1)


def main():
    ck = torch.load(j3.RUN / 'model_last.pt', map_location='cpu', weights_only=True)
    mean, std = ck['mean'].numpy(), ck['std'].numpy()
    rng, goals, dropped = np.random.default_rng(SEED), [], 0
    for s in SOURCES:
        lat = np.load(LATENTS / f'latents_{s}.npy', mmap_mode='r')
        meta = np.load(DATA / f'meta_{s}.npz')
        ep, var = meta['episode'], meta['variables']
        for t in rng.choice(len(ep), GOALS, replace=False):
            idx = np.r_[np.arange(t - FAR, t - NEAR + 1), np.arange(t + NEAR, t + FAR + 1)]
            idx = idx[(idx >= 0) & (idx < len(ep))]
            idx = idx[ep[idx] == ep[t]]
            if not len(idx):
                dropped += 1
                continue
            pos = np.hypot(*(var[idx, :2] - var[t, :2]).T)
            ang = np.abs(wrap(var[idx, 2] - var[t, 2]))
            dist = np.maximum(pos / j3.POS_OK, ang / j3.ANG_OK)
            if dist.min() > 1:
                dropped += 1
                continue
            z = ((lat[np.r_[idx, t]].astype(np.float32) - mean) / std).reshape(-1, ROWS, COLS, 384)
            goals.append({'source': s, 'by_shift': shifted(z[:-1], z[-1]), 'dist': dist, 'pos': pos, 'ang': ang})
        print(s, len(goals), flush=True)
    mid = SHIFT
    even, odd = goals[0::2], goals[1::2]
    scale = float(np.median(np.concatenate([g['by_shift'][:, mid] for g in even])))
    pen = np.abs(np.arange(-SHIFT, SHIFT + 1))

    def cost(g, lam):
        return g['by_shift'][:, mid] if lam is None else (g['by_shift'] + lam * scale * pen).min(1)

    def picks(rows, lam):
        return np.array([g['dist'][np.argmin(cost(g, lam))] <= 1 for g in rows], float)

    def describe(rows, lam):
        basin = {}
        for lo, hi in zip(ANGLE_BINS[:-1], ANGLE_BINS[1:]):
            v = np.concatenate([cost(g, lam)[(g['pos'] <= j3.POS_OK) & (g['ang'] >= lo) & (g['ang'] < hi)] for g in rows])
            basin[f'{lo}-{hi}'] = round(float(np.median(v)) / scale, 3) if len(v) else None
        rho = [spearmanr(cost(g, lam), g['dist'])[0] for g in rows]
        return {'pick_success': round(float(picks(rows, lam).mean()), 3),
                'spearman_cost_pose_distance_quartiles': [round(float(x), 3) for x in np.nanpercentile(rho, [25, 50, 75])],
                'cost_over_scale_within_64_units_by_heading_error': basin}

    choose = {str(lam): round(float(picks(even, lam).mean()), 3) for lam in LAMBDAS}
    best = max(LAMBDAS, key=lambda lam: picks(even, lam).mean())
    a, b = picks(odd, best), picks(odd, None)
    boot = np.random.default_rng(0).integers(0, len(odd), (10000, len(odd)))
    diff = (a - b)[boot].mean(1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    out = {'what': 'Shift-tolerant cost, offline (docs/PREREG.md, 2026-12-10): pick success of the lowest-cost candidate among frames 8-100 tics from the goal in the same episode',
           'settings': {'goals_per_source': GOALS, 'near': NEAR, 'far': FAR, 'seed': SEED, 'max_shift': SHIFT, 'lambdas': LAMBDAS},
           'goals_kept': len(goals), 'goals_dropped': dropped, 'scale': round(scale, 4),
           'choosing_half': {'goals': len(even), 'plain': round(float(picks(even, None).mean()), 3), 'pick_success_by_lambda': choose, 'chosen_lambda': best},
           'reading_half': {'goals': len(odd), 'plain': describe(odd, None), **{f'lambda_{lam}': describe(odd, lam) for lam in LAMBDAS},
                            'chosen_minus_plain': round(float(a.mean() - b.mean()), 3), 'interval': [round(float(lo), 3), round(float(hi), 3)],
                            'reading': 'worth an engine-arm run' if lo > 0 else 'no engine run'}}
    (ROOT / 'results/shiftcost.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
