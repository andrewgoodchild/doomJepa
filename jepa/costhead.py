"""J3 arm B: a learned cost head on (frame tokens, goal tokens), and its gate (docs/PREREG.md, J3).

    ext/venv/bin/python -m jepa.costhead --run ext/runs/pred2      # -> ext/runs/pred2/costhead.pt, results/j3_costhead_gate.json

The head regresses log(1 + pose distance), pose distance = max(position / 64, angle / 30), from true latent pairs up
to 175 tics apart in one episode of the training split. The gate is the J1a cost check on part a.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from jepa import probe
from jepa.stage1 import CROSS, REACH, TRAIN, AttnHead, Source, run_cost

ROOT = Path(__file__).resolve().parents[1]
STEPS, LR, BATCH = 30000, 3e-4, 512
DEVICE = 'mps'


class CostHead(AttnHead):
    """The J1 attention readout with one output: predicted log(1 + pose distance) from a frame to a goal frame."""

    def __init__(self):
        super().__init__()
        self.out = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 1))

    def forward(self, frame, goal):
        return super().forward(frame, goal)[:, 0]


def pose_distance(variables, x, g):
    pos = np.hypot(variables[x, 0] - variables[g, 0], variables[x, 1] - variables[g, 1])
    return np.maximum(pos / 64.0, np.abs(probe.wrap(variables[x, 2] - variables[g, 2])) / 30.0)


def pairs(s, rng, n):
    """Random (frame, goal) from the training split, 1..REACH tics apart either way, same moving episode."""
    lo, hi = s.ranges['train']
    out_x, out_g = [], []
    while sum(len(v) for v in out_x) < n:
        g = rng.integers(lo, hi, n * 2)
        x = g + rng.integers(1, REACH + 1, len(g)) * rng.choice([-1, 1], len(g))
        ok = (x >= lo) & (x < hi)
        g, x = g[ok], x[ok]
        ok = (s.episode[x] == s.episode[g]) & s.moving[g]
        out_x.append(x[ok]); out_g.append(g[ok])
    return np.concatenate(out_x)[:n], np.concatenate(out_g)[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    ck = torch.load(a.run / 'model_last.pt', map_location=DEVICE, weights_only=True)
    mean, std = ck['mean'].to(DEVICE), ck['std'].to(DEVICE)

    def norm(z):
        return (torch.from_numpy(z).to(DEVICE).float() - mean) / std
    train = [Source(n, d, False) for n, d in TRAIN.items()]
    cross = [Source(n, d, True) for n, d in CROSS.items()]
    path = a.run / 'costhead.pt'
    head = CostHead().to(DEVICE)
    if path.exists():
        head.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True)['head'])
    else:
        rng = np.random.default_rng(200); torch.manual_seed(200)
        weights = np.array([s.ranges['train'][1] for s in train], np.float64); weights /= weights.sum()
        opt = torch.optim.Adam(head.parameters(), LR)
        t0 = time.time()
        for step in range(STEPS):
            zx, zg, ys = [], [], []
            for s, c in zip(train, rng.multinomial(BATCH, weights)):
                if c:
                    x, g = pairs(s, rng, c)
                    zx.append(s.z(x)); zg.append(s.z(g)); ys.append(np.log1p(pose_distance(s.variables, x, g)))
            y = torch.from_numpy(np.concatenate(ys).astype(np.float32)).to(DEVICE)
            loss = nn.functional.smooth_l1_loss(head(norm(np.concatenate(zx)), norm(np.concatenate(zg))), y)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 3000 == 0 or step == STEPS - 1:
                print(f'cost head step {step} loss {loss.item():.4f} {time.time() - t0:.0f} s', flush=True)
        torch.save({'head': head.state_dict()}, path)
    head.eval()

    @torch.no_grad()
    def learned(s, x, g):
        c = np.empty(len(x))
        for i in range(0, len(x), 1000):
            c[i:i + 1000] = head(norm(s.z(x[i:i + 1000])), norm(s.z(g[i:i + 1000]))).cpu().numpy()
        return c
    rows = run_cost(train + cross, np.random.default_rng(0), lambda m: print(m, flush=True), extra={'head': learned}, pixels=False)
    avg = lambda key, names: float(np.mean([rows[n][key]['agreement'] for n in names]))
    gate = avg('head', TRAIN) >= 0.75 and all(rows[n]['head']['agreement'] > rows[n]['latent']['agreement'] for n in TRAIN)
    result = {'what': 'J3 arm B gate (docs/PREREG.md): cost agreement with pose distance on part a (MAP04/06: all frames)',
              'map01_03_head': round(avg('head', TRAIN), 3), 'map01_03_latent': round(avg('latent', TRAIN), 3),
              'map04_06_head': round(avg('head', CROSS), 3), 'map04_06_latent': round(avg('latent', CROSS), 3),
              'gate': 'pass' if gate else 'fail', 'sources': rows}
    print(json.dumps({k: v for k, v in result.items() if k != 'sources'}, indent=1), flush=True)
    (ROOT / 'results/j3_costhead_gate.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
