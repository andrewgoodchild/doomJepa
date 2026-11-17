"""J5 head test (docs/PREREG.md): does a cost head learn range better on V-JEPA 2.1 features than on DINOv2's?

    ext/venv/bin/python -m jepa.headtest                       # -> results/j5_headtest.json
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from jepa import probe
from jepa.bakeoff import Dinov2, Vjepa
from jepa.costhead import CostHead, pairs, pose_distance
from jepa.stage1 import REACH, TRAIN, Source

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'ext/runs/j5/headtest'
DEVICE = 'mps'
PAIRS, STEPS, BATCH, LR, SEEDS, TRIPLETS = 100_000, 6000, 512, 3e-4, (0, 1, 2), 2000


def triplets(s, rng):
    """The encoder check's triplets (jepa/bakeoff.py, same draws)."""
    lo, hi = s.ranges['a']
    g = rng.integers(lo, hi, TRIPLETS * 3)
    off = rng.integers(1, REACH + 1, (len(g), 2)) * rng.choice([-1, 1], (len(g), 2))
    a, b = g + off[:, 0], g + off[:, 1]
    ok = (a >= lo) & (a < hi) & (b >= lo) & (b < hi) & (a != b)
    g, a, b = g[ok], a[ok], b[ok]
    ok = (s.episode[a] == s.episode[g]) & (s.episode[b] == s.episode[g]) & s.moving[g]
    return g[ok][:TRIPLETS], a[ok][:TRIPLETS], b[ok][:TRIPLETS]


def cached(name, shape, fill):
    """A float16 array on the Scratch volume, computed once."""
    path = WORK / f'{name}.npy'
    if not path.exists():
        tmp = np.lib.format.open_memmap(WORK / f'{name}.tmp.npy', 'w+', np.float16, shape)
        fill(tmp)
        tmp.flush(); del tmp
        (WORK / f'{name}.tmp.npy').rename(path)
    return np.load(path, mmap_mode='r')


def features(enc, s, idx, out, at):
    for i in range(0, len(idx), 2000):
        out[at + i:at + i + len(idx[i:i + 2000])] = enc.features(s, idx[i:i + 2000]).numpy()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    sources = [Source(n, d, False) for n, d in TRAIN.items()]
    rng = np.random.default_rng(300)
    weights = np.array([s.ranges['train'][1] for s in sources], np.float64); weights /= weights.sum()
    train = [pairs(s, rng, c) for s, c in zip(sources, rng.multinomial(PAIRS, weights))]
    y = np.concatenate([np.log1p(pose_distance(s.variables, x, g)) for s, (x, g) in zip(sources, train)]).astype(np.float32)
    evals = [triplets(s, np.random.default_rng(31)) for s in sources]
    n_eval = sum(len(g) for g, _, _ in evals)

    def pose(s, x, g):
        return pose_distance(s.variables, x, g)
    da = np.concatenate([pose(s, a, g) for s, (g, a, b) in zip(sources, evals)])
    db = np.concatenate([pose(s, b, g) for s, (g, a, b) in zip(sources, evals)])
    src = np.concatenate([np.full(len(g), i) for i, (g, _, _) in enumerate(evals)])
    clear = np.abs(da - db) >= 0.5
    far = clear & (np.minimum(da, db) >= 4)

    out_path = ROOT / 'results/j5_headtest.json'
    out = json.loads(out_path.read_text()) if out_path.exists() else {'what': 'J5 head test (docs/PREREG.md)', 'encoders': {}}
    t0 = time.time()
    for make, dim in ((Dinov2, 384), (lambda: Vjepa(False, 1), 768)):
        enc = make()

        def fill_train(arr, enc=enc):
            at = 0
            for s, (x, g) in zip(sources, train):
                for idx in (x, g):
                    features(enc, s, idx, arr, at); at += len(idx)
                print(f'{enc.name}: training features {at}/{2 * PAIRS}, {time.time() - t0:.0f} s', flush=True)

        def fill_eval(arr, enc=enc):
            at = 0
            for s, tri in zip(sources, evals):
                for idx in tri:
                    features(enc, s, idx, arr, at); at += len(idx)
        ztr = cached(f'train_{enc.name}', (2 * PAIRS, 48, dim), fill_train)
        zev = cached(f'eval_{enc.name}', (3 * n_eval, 48, dim), fill_eval)
        # rows of ztr: per source, its x block then its g block; rows of zev: per source, g, a, b
        xi, gi, at = [], [], 0
        for x, g in train:
            xi.append(np.arange(at, at + len(x))); gi.append(np.arange(at + len(x), at + 2 * len(x))); at += 2 * len(x)
        xi, gi = np.concatenate(xi), np.concatenate(gi)
        eg, ea, eb, at = [], [], [], 0
        for g, _, _ in evals:
            n = len(g)
            eg.append(np.arange(at, at + n)); ea.append(np.arange(at + n, at + 2 * n)); eb.append(np.arange(at + 2 * n, at + 3 * n)); at += 3 * n
        eg, ea, eb = np.concatenate(eg), np.concatenate(ea), np.concatenate(eb)
        sample = np.sort(np.random.default_rng(301).choice(len(ztr), 4000, replace=False))
        flat = torch.from_numpy(ztr[sample].astype(np.float32)).reshape(-1, dim)
        mean, std = flat.mean(0).to(DEVICE), (flat.std(0) + 1e-6).to(DEVICE)

        def load(arr, rows):
            order = np.argsort(rows)
            z = np.empty((len(rows), 48, dim), np.float16)
            z[order] = arr[rows[order]]
            return (torch.from_numpy(z).to(DEVICE).float() - mean) / std
        row = out['encoders'].setdefault(enc.name, {'seeds': {}})
        for seed in SEEDS:
            if str(seed) in row['seeds']:
                continue
            torch.manual_seed(seed); r = np.random.default_rng(seed)
            head = CostHead()
            head.token = nn.Linear(dim, 128)
            head, losses = head.to(DEVICE), []
            opt = torch.optim.Adam(head.parameters(), LR)
            for step in range(STEPS):
                k = r.integers(0, PAIRS, BATCH)
                loss = nn.functional.smooth_l1_loss(head(load(ztr, xi[k]), load(ztr, gi[k])), torch.from_numpy(y[k]).to(DEVICE))
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
                if step % 1000 == 0 or step == STEPS - 1:
                    print(f'{enc.name} seed {seed} step {step} loss {np.mean(losses[-200:]):.4f} {time.time() - t0:.0f} s', flush=True)
            head.eval()
            with torch.no_grad():
                ca = np.concatenate([head(load(zev, ea[i:i + 500]), load(zev, eg[i:i + 500])).cpu().numpy() for i in range(0, n_eval, 500)])
                cb = np.concatenate([head(load(zev, eb[i:i + 500]), load(zev, eg[i:i + 500])).cpu().numpy() for i in range(0, n_eval, 500)])
            agree = (ca < cb) == (da < db)
            per = lambda mask: round(float(np.mean([agree[mask & (src == i)].mean() for i in range(len(sources))])), 3)
            row['seeds'][str(seed)] = {'agreement': per(clear), 'agreement_far': per(far), 'final_loss': round(float(np.mean(losses[-200:])), 4)}
            print(enc.name, seed, row['seeds'][str(seed)], flush=True)
            out_path.write_text(json.dumps(out, indent=1))
        for k in ('agreement', 'agreement_far'):
            row[f'mean_{k}'] = round(float(np.mean([v[k] for v in row['seeds'].values()])), 3)
        out['far_triplets'] = int(far.sum())
        out_path.write_text(json.dumps(out, indent=1))
        del enc
        torch.mps.empty_cache()
    d, v = out['encoders']['dinov2_vits14'], out['encoders']['vjepa21_vitb16_image_x1']
    out['far_difference'] = round(v['mean_agreement_far'] - d['mean_agreement_far'], 3)
    out['every_vjepa_seed_above_every_dinov2_seed'] = bool(min(s['agreement_far'] for s in v['seeds'].values()) > max(s['agreement_far'] for s in d['seeds'].values()))
    out['line'] = 'met' if out['far_difference'] >= 0.05 and out['every_vjepa_seed_above_every_dinov2_seed'] else 'not met'
    out_path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('far_triplets', 'far_difference', 'line')}), flush=True)


if __name__ == '__main__':
    main()
