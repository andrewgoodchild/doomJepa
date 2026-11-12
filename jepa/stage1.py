"""J1a (stage 1): the displacement probe on true latent pairs and the cost check (docs/PREREG.md).

    ext/venv/bin/python -m jepa.stage1        # -> results/j1a_stage1.json, log to stdout
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from jepa import probe

ROOT = Path(__file__).resolve().parents[1]
LATENTS = ROOT / 'ext/runs/latents/dinov2s14_p2'
TRAIN = {name: ROOT / 'ext/data' for name in probe.SOURCES}
CROSS = {'MAP04_random': ROOT / 'ext/data_jepa', 'MAP06_random': ROOT / 'ext/data_jepa'}
HORIZONS = (1, 8, 35)
STEPS, BATCH, LR = 6000, 512, 1e-3
N_EVAL, N_TRIPLETS, REACH = 20000, 20000, 175
DEVICE = 'mps'


class Source:
    def __init__(self, name, data_dir, cross):
        self.name, self.cross = name, cross
        self.actions, self.variables, self.episode = probe.load(name, data_dir)
        self.latents = np.load(LATENTS / f'latents_{name}.npy', mmap_mode='r')
        self.frames = np.load(Path(data_dir) / f'frames_{name}.npy', mmap_mode='r')
        n = len(self.episode)
        # episodes that never leave a 16-unit box are dropped everywhere
        ids, inverse = np.unique(self.episode, return_inverse=True)
        lo = np.full((len(ids), 2), np.inf); hi = np.full((len(ids), 2), -np.inf)
        np.minimum.at(lo, inverse, self.variables[:, :2]); np.maximum.at(hi, inverse, self.variables[:, :2])
        self.moving = (np.hypot(*(hi - lo).T) >= 16)[inverse]
        self.ranges = {'train': probe.split(n, 'train'), 'a': probe.split(n, 'a'), 'all': (0, n)}

    def starts(self, part, k):
        t = probe.starts(self.episode, *self.ranges[part], k)
        return t[self.moving[t]]

    def z(self, t):
        order = np.argsort(t)
        out = np.empty((len(t), 48, 384), np.float16)
        out[order] = self.latents[t[order]]
        return out


class Head(nn.Module):
    """The registered readout: 384 -> 64 per token (shared), the two frames joined per position, one hidden layer."""

    def __init__(self):
        super().__init__()
        self.token = nn.Linear(384, 64)
        self.mlp = nn.Sequential(nn.Linear(48 * 128, 512), nn.GELU(), nn.Linear(512, 3))

    def forward(self, a, b):
        return self.mlp(torch.cat([self.token(a), self.token(b)], -1).flatten(1))


class Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(2 * 48 * 384, 3)

    def forward(self, a, b):
        return self.out(torch.cat([a, b], -1).flatten(1))


class AttnHead(nn.Module):
    """Exploration after the registered reading: a readout that can match content across the two frames.
    Two transformer layers, 128 wide, over the 96 tokens of both frames, mean-pooled."""

    def __init__(self, dim=128, depth=2):
        super().__init__()
        self.token = nn.Linear(384, dim)
        self.pos = nn.Parameter(torch.randn(1, 96, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 4, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, depth)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3))

    def forward(self, a, b):
        return self.out(self.body(self.token(torch.cat([a, b], 1)) + self.pos).mean(1))


def to_dev(z, mean, std):
    return (torch.from_numpy(z).to(DEVICE).float() - mean) / std


def summarise(pos, ang):
    return {'n': int(len(pos)), 'pos_mean': round(float(pos.mean()), 2), 'pos_median': round(float(np.median(pos)), 2),
            'angle_mean': round(float(ang.mean()), 2)}


def run_probe(train, evals, rng, log, make_heads=None, steps=STEPS, lr=LR):
    # latent statistics from 20,000 training frames
    sample = np.concatenate([s.z(np.sort(rng.choice(s.ranges['train'][1], 20000 // len(train), replace=False))) for s in train])
    mean = torch.from_numpy(sample.astype(np.float32).mean((0, 1))).to(DEVICE)
    std = torch.from_numpy(sample.astype(np.float32).std((0, 1))).to(DEVICE) + 1e-6
    w_dr, w_ph = probe.fit_dead_reckoning(probe.SOURCES), probe.fit_physics(probe.SOURCES)
    out = {}
    for k in HORIZONS:
        pools = [s.starts('train', k) for s in train]
        weights = np.array([len(p) for p in pools], np.float64); weights /= weights.sum()
        scale = np.concatenate([probe.displacement(s.variables, p[::50], k) for s, p in zip(train, pools)]).std(0)
        scale_t = torch.from_numpy(scale.astype(np.float32)).to(DEVICE)
        torch.manual_seed(k)
        heads = make_heads() if make_heads else {'head': Head().to(DEVICE), 'linear': Linear().to(DEVICE)}
        opt = torch.optim.Adam([p for h in heads.values() for p in h.parameters()], lr)
        t0 = time.time()
        for step in range(steps):
            counts = rng.multinomial(BATCH, weights)
            za, zb, ys = [], [], []
            for s, p, c in zip(train, pools, counts):
                if c:
                    t = p[rng.integers(0, len(p), c)]
                    za.append(s.z(t)); zb.append(s.z(t + k)); ys.append(probe.displacement(s.variables, t, k))
            a, b = to_dev(np.concatenate(za), mean, std), to_dev(np.concatenate(zb), mean, std)
            y = torch.from_numpy(np.concatenate(ys).astype(np.float32)).to(DEVICE) / scale_t
            loss = sum(nn.functional.smooth_l1_loss(h(a, b), y) for h in heads.values())
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 1000 == 0 or step == steps - 1:
                log(f'  k={k} step {step} loss {loss.item():.4f} {time.time() - t0:.0f} s')
        for h in heads.values():
            h.eval()
        for s in evals:
            t = s.starts('all' if s.cross else 'a', k)
            t = np.sort(rng.choice(t, min(N_EVAL, len(t)), replace=False))
            target = probe.displacement(s.variables, t, k)
            preds = {name: [] for name in heads}
            with torch.no_grad():
                for i in range(0, len(t), 1024):
                    a, b = to_dev(s.z(t[i:i + 1024]), mean, std), to_dev(s.z(t[i:i + 1024] + k), mean, std)
                    for name, h in heads.items():
                        preds[name].append((h(a, b) * scale_t).cpu().numpy())
            methods = {'copy_last': np.zeros_like(target), 'dead_reckoning': probe.dead_reckon(w_dr, s.actions, t, k),
                       'physics': probe.physics_reckon(w_ph, s.actions, s.variables, t, k),
                       **{f'probe_{name}': np.concatenate(p) for name, p in preds.items()}}
            errs = {m: probe.errors(p, target) for m, p in methods.items()}
            wrong = errs['physics'][0] > probe.WRONG
            row = {m: summarise(*e) for m, e in errs.items()}
            row['physics_wrong_share'] = round(float(wrong.mean()), 3)
            for label, mask in (('where_physics_wrong', wrong), ('where_physics_right', ~wrong)):
                if mask.sum() > 50:
                    row[label] = {m: summarise(e[0][mask], e[1][mask]) for m, e in errs.items()}
            out.setdefault(s.name, {})[f'{k}_tics'] = row
            log(f"{s.name:13s} k={k:2d} pos: " + ' '.join(f"{m} {row[m]['pos_mean']:.1f}" for m in methods)
                + ' | angle: ' + ' '.join(f"{m} {row[m]['angle_mean']:.1f}" for m in methods if m in ('copy_last',) or m.startswith('probe')))
    return out


def ranks(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x))
    return r


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def run_cost(sources, rng, log, extra=None, pixels=True):
    """`extra`: {label: fn(source, candidate frames, goal frames) -> cost}, read beside latent distance (J3's arm B)."""
    out = {}
    for s in sources:
        lo, hi = s.ranges['all' if s.cross else 'a']
        g = rng.integers(lo, hi, N_TRIPLETS * 3)
        off = rng.integers(1, REACH + 1, (len(g), 2)) * rng.choice([-1, 1], (len(g), 2))
        a, b = g + off[:, 0], g + off[:, 1]
        ok = (a >= lo) & (a < hi) & (b >= lo) & (b < hi) & (a != b)
        g, a, b = g[ok], a[ok], b[ok]
        ok = (s.episode[a] == s.episode[g]) & (s.episode[b] == s.episode[g]) & s.moving[g]
        g, a, b = g[ok][:N_TRIPLETS], a[ok][:N_TRIPLETS], b[ok][:N_TRIPLETS]

        def pose(x):
            pos = np.hypot(s.variables[x, 0] - s.variables[g, 0], s.variables[x, 1] - s.variables[g, 1])
            return np.maximum(pos / 64.0, np.abs(probe.wrap(s.variables[x, 2] - s.variables[g, 2])) / 30.0)

        def latent(x):
            c = np.empty(len(x))
            for i in range(0, len(x), 2000):
                c[i:i + 2000] = ((s.z(x[i:i + 2000]).astype(np.float32) - s.z(g[i:i + 2000]).astype(np.float32)) ** 2).mean((1, 2))
            return c

        def pixel(x):
            c = np.empty(len(x))
            for i in range(0, len(x), 500):
                fx = np.stack([s.frames[j] for j in x[i:i + 500]]).astype(np.float32) / 255
                fg = np.stack([s.frames[j] for j in g[i:i + 500]]).astype(np.float32) / 255
                c[i:i + 500] = ((fx - fg) ** 2).mean((1, 2, 3))
            return c

        da, db = pose(a), pose(b)
        clear = np.abs(da - db) >= 0.5
        near = clear & (np.maximum(da, db) < 4)
        row = {'triplets': int(len(g)), 'clear': int(clear.sum()), 'near': int(near.sum())}
        fns = [('latent', latent)] + ([('pixel', pixel)] if pixels else []) + [(k, lambda x, f=f: f(s, x, g)) for k, f in (extra or {}).items()]
        for label, fn in fns:
            ca, cb = fn(a), fn(b)
            agree = (ca < cb) == (da < db)
            row[label] = {'agreement': round(float(agree[clear].mean()), 3), 'agreement_near': round(float(agree[near].mean()), 3),
                          'spearman': round(spearman(np.r_[ca, cb], np.r_[da, db]), 3)}
        out[s.name] = row
        log(f"{s.name:13s} cost agreement: " + ' | '.join(f"{k} {row[k]['agreement']:.3f} (near {row[k]['agreement_near']:.3f}, rho {row[k]['spearman']:.2f})"
                                                          for k, _ in fns) + f" | {row['clear']} clear, {row['near']} near")
    return out


def main():
    import sys

    def log(msg):
        print(msg, flush=True)
    rng = np.random.default_rng(0)
    train = [Source(n, d, False) for n, d in TRAIN.items()]
    cross = [Source(n, d, True) for n, d in CROSS.items()]
    if '--explore' in sys.argv:   # not the registered reading: is the weak probe the readout's fault?
        rng = np.random.default_rng(1)
        out = run_probe(train, train + cross, rng, log, lambda: {'attn': AttnHead().to(DEVICE)}, steps=15000, lr=3e-4)
        (ROOT / 'results/j1a_explore_attn.json').write_text(json.dumps(
            {'what': 'J1a exploration after the registered reading: attention readout, 15,000 steps, lr 3e-4; part a and MAP04/06',
             'probe': out}, indent=1))
        return
    for s in train + cross:
        log(f'{s.name}: {len(s.episode)} frames, {1 - s.moving.mean():.1%} in dropped (stuck) episodes')
    result = {'what': 'J1a stage 1 (docs/PREREG.md): displacement probe on true latent pairs and the cost check',
              'latent': 'DINOv2 ViT-S/14 frozen, 48 tokens x 384', 'read_on': 'test part a (MAP01-03), all frames (MAP04, MAP06)',
              'stuck_share': {s.name: round(float(1 - s.moving.mean()), 4) for s in train + cross}}
    result['cost'] = run_cost(train + cross, rng, log)
    (ROOT / 'results/j1a_stage1.json').write_text(json.dumps(result, indent=1))
    result['probe'] = run_probe(train, train + cross, rng, log)
    (ROOT / 'results/j1a_stage1.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
