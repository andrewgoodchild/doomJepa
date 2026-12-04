"""Cost along a path (docs/PREREG.md, 2026-12-05): the DINOv2 latent cost along J13's navigator walks. Descriptive.

    ext/venv/bin/python -m jepa.costpath          # -> results/costpath.json, results/costpath.png

CPU only. The cost is arm A's: mean squared difference of normalised DINOv2 latents, frame against the walk's last
frame, divided by the walk's cost at its first frame.
"""
import json

import numpy as np
import torch
from scipy.stats import spearmanr

from jepa import j3
from jepa.model import load_dinov2
from jepa.record import ROOT

DATA = ROOT / 'ext/data_jepa'
MAPS, PER_MAP, FAR, SEED, BIN, TOP = ('MAP01', 'MAP02', 'MAP03'), 100, 256, 14, 64, 512


def walks(doom_map, rng):
    meta = np.load(DATA / f'meta_{doom_map}_nav.npz')
    ep, xy = meta['episode'], meta['variables'][:, :2]
    cuts = np.flatnonzero(np.diff(ep)) + 1
    spans = list(zip(np.r_[0, cuts], np.r_[cuts, len(ep)]))
    far = [(a, b) for a, b in spans if np.hypot(*(xy[a] - xy[b - 1])) >= FAR]
    pick = sorted(rng.choice(len(far), min(PER_MAP, len(far)), replace=False))
    return [far[i] for i in pick], xy, len(spans), len(far)


def quart(v):
    return [round(float(x), 3) for x in np.percentile(v, [25, 50, 75])]


def stats(rows):
    edges = np.arange(0, TOP + BIN, BIN)
    bins = {}
    for lo in edges:
        v = [float(np.mean(r['cost'][(r['left'] >= lo) & ((r['left'] < lo + BIN) | (lo == TOP))])) for r in rows
             if ((r['left'] >= lo) & ((r['left'] < lo + BIN) | (lo == TOP))).any()]
        bins[f'{lo}+' if lo == TOP else f'{lo}-{lo + BIN}'] = {'walks': len(v), 'quartiles': quart(v)}
    last_high, half = [], []
    for r in rows:
        high = np.flatnonzero(r['cost'] >= 0.9)
        last_high.append(r['left'][high[-1]])
        mid = np.argmin(np.abs(r['left'] - r['left'][0] / 2))
        half.append(r['cost'][mid] < 0.9)
    return {'walks': len(rows), 'relative_cost_by_distance_left': bins,
            'spearman_cost_distance_left': quart([spearmanr(r['cost'], r['left'])[0] for r in rows]),
            'distance_left_when_cost_last_at_0.9_of_start': quart(last_high),
            'share_under_0.9_at_half_distance': round(float(np.mean(half)), 3)}


def main():
    torch.set_num_threads(6)
    ck = torch.load(j3.RUN / 'model_last.pt', map_location='cpu', weights_only=True)
    mean, std = ck['mean'].numpy(), ck['std'].numpy()
    net = load_dinov2(pool=2)
    rng, rows, out = np.random.default_rng(SEED), {}, {'what': 'Cost along a path (docs/PREREG.md, 2026-12-05): DINOv2 latent cost along J13 navigator walks, relative to the first frame',
                                                      'settings': {'per_map': PER_MAP, 'min_start_distance': FAR, 'seed': SEED}, 'maps': {}}
    for m in MAPS:
        spans, xy, n_all, n_far = walks(m, rng)
        frames = np.load(DATA / f'frames_{m}_nav.npy', mmap_mode='r')
        rows[m] = []
        for a, b in spans:
            x = torch.from_numpy(np.ascontiguousarray(frames[a:b])).permute(0, 3, 1, 2).float() / 255
            with torch.no_grad():
                z = np.concatenate([net(x[i:i + 64]).numpy() for i in range(0, len(x), 64)])
            z = (z - mean) / std
            cost = ((z - z[-1]) ** 2).mean(axis=(1, 2))
            rows[m].append({'cost': cost / cost[0], 'left': np.hypot(*(xy[a:b] - xy[b - 1]).T)})
        out['maps'][m] = {'walks_recorded': n_all, 'walks_far': n_far, **stats(rows[m])}
        print(m, json.dumps(out['maps'][m]), flush=True)
    every = [r for m in MAPS for r in rows[m]]
    out['all'] = stats(every)
    (ROOT / 'results/costpath.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out['all'], indent=1))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    grid = np.arange(0, 801, 16)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for r in every[::6]:
        ax.plot(r['left'], r['cost'], color='0.75', lw=0.5, zorder=1)
    med, lo, hi = [], [], []
    for g in grid:
        v = [np.mean(r['cost'][np.abs(r['left'] - g) < 16]) for r in every if (np.abs(r['left'] - g) < 16).any()]
        q = np.percentile(v, [25, 50, 75]) if len(v) >= 20 else [np.nan] * 3
        lo.append(q[0]); med.append(q[1]); hi.append(q[2])
    ax.fill_between(grid, lo, hi, color='#3b6fb6', alpha=0.25, lw=0, zorder=2, label='middle half of walks')
    ax.plot(grid, med, color='#1f3f77', lw=2, zorder=3, label='median walk')
    ax.plot([0, 800], [0, 800 / np.median([r['left'][0] for r in every])], color='#b6483b', lw=1.5, ls='--', zorder=3,
            label='true distance left (for the median start)')
    ax.axvline(64, color='0.4', lw=0.8, ls=':'); ax.text(70, 0.04, 'success radius', fontsize=8, color='0.3')
    ax.set_xlim(800, 0); ax.set_ylim(0, 1.6)
    ax.set_xlabel('straight-line distance left to the goal (map units)')
    ax.set_ylabel('picture cost, relative to the start of the walk')
    ax.set_title(f'DINOv2 picture cost along {len(every)} walks that reach their goal', fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc='lower left')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(ROOT / 'results/costpath.png')


if __name__ == '__main__':
    main()
