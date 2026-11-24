"""J11 (docs/PREREG.md): does a sharper picture lift the ceiling of the picture cost? Engine rollouts, DINOv2 latent cost.

    ext/venv/bin/python -m jepa.j11 oracle --arm high [--shard i n] [--limit n]   # -> ext/runs/j11/oracle_<arm>_s<i>.json
    ext/venv/bin/python -m jepa.j11 merge --arm high                              # -> results/j11_oracle_<arm>.json
    ext/venv/bin/python -m jepa.j11 summary                                       # -> results/j11.json

Both arms are J3's engine arm (j3.run_oracle, the same 160 test pairs, search and cost) through the same code here:
the frozen DINOv2 ViT-S/14 in torch on one CPU thread, its patch tokens averaged 2 x 2 and scaled as in J3.
  low:  the game at 256 x 192 averaged to 128 x 96, the encoder at 224 x 168 (8 x 6 tokens). J3's pixels.
  high: the game at 320 x 240, not reduced, the encoder at 336 x 252 (12 x 9 tokens).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import j3
from .model import load_dinov2
from .record import make_game

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ext/runs/j11'
ARMS = {'low': {'resolution': 'RES_256X192', 'reduce': True, 'size': (168, 224)},
        'high': {'resolution': 'RES_320X240', 'reduce': False, 'size': (252, 336)}}


class Env(j3.Env):
    def __init__(self, doom_map, tag, arm):
        self.game = make_game(doom_map, 1, extra_args=j3.ENGINE_ARGS, resolution=ARMS[arm]['resolution'])
        self.path, self.tics, self.reduce = str(j3.SAVE / f'{doom_map}_{tag}.zds'), 0, ARMS[arm]['reduce']

    def frame(self):
        return super().frame() if self.reduce else self.game.get_state().screen_buffer.copy()


class Encoder:
    def __init__(self, arm):
        ck = torch.load(j3.RUN / 'model_last.pt', map_location='cpu', weights_only=True)
        self.mean, self.std = ck['mean'].numpy(), ck['std'].numpy()
        self.net = load_dinov2(pool=2, size=ARMS[arm]['size'])

    @torch.no_grad()
    def encode(self, frame):
        x = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1)[None])).float() / 255
        return (self.net(x).numpy() - self.mean) / self.std


def pairs():
    count, keep = {}, []
    for p in json.loads((ROOT / 'results/j3_pairs_test.json').read_text()):
        count[p['source']] = count.get(p['source'], 0) + 1
        if count[p['source']] <= j3.ORACLE_PER_SOURCE:
            keep.append(p)
    return keep


def oracle(a):
    torch.set_num_threads(1)
    todo = pairs()
    todo = todo[a.shard[0]::a.shard[1]] if a.shard else todo
    todo = todo[:a.limit] if a.limit else todo
    tag = f'{a.arm}_s{a.shard[0]}' if a.shard else a.arm
    out, model, envs, t0 = OUT / f'oracle_{tag}.json', Encoder(a.arm), {}, time.time()
    OUT.mkdir(exist_ok=True)
    rows = json.loads(out.read_text())['episodes'] if out.exists() else []
    for i, pair in enumerate(todo):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = Env(pair['map'], f'j11_{tag}', a.arm)
        row = j3.run_oracle(envs[pair['map']], pair, model, np.random.default_rng([7, pair['t'], pair['k']]), 'latent')
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row})
        out.write_text(json.dumps({'what': 'J11', 'arm': a.arm, 'episodes': rows}, indent=1))
        print(f'{tag}: {i + 1}/{len(todo)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
    for env in envs.values():
        env.close()


def merge(a):
    rows = [r for p in sorted(OUT.glob(f'oracle_{a.arm}_s*.json')) for r in json.loads(p.read_text())['episodes']]
    (ROOT / f'results/j11_oracle_{a.arm}.json').write_text(json.dumps({'what': 'J11: engine rollouts, DINOv2 latent cost', 'arm': a.arm, **ARMS[a.arm],
                                                                       'episodes': rows}, indent=1))
    print(a.arm, len(rows), 'episodes, success', round(float(np.mean([r['success'] for r in rows])), 3))


def summary(_=None):
    rng = np.random.default_rng(0)

    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(Path(path).read_text())['episodes']}
    arms = {'j3_latent': load(ROOT / 'results/j3_test_oracle_latent.json'), 'j3_pose': load(ROOT / 'results/j3_test_oracle_pose.json'),
            'low': load(ROOT / 'results/j11_oracle_low.json'), 'high': load(ROOT / 'results/j11_oracle_high.json')}
    out = {'what': 'J11 (docs/PREREG.md): engine rollouts with the DINOv2 latent cost at two picture sizes', 'groups': {}}
    for name, keep in (('all', lambda r: True), ('MAP01-03', lambda r: not r['cross']), ('MAP04/06', lambda r: r['cross']),
                       ('start under 256 units', lambda r: r['start_distance'] < 256), ('start 256 units or more', lambda r: r['start_distance'] >= 256)):
        keys = sorted(k for k in set.intersection(*(set(v) for v in arms.values())) if keep(arms['low'][k]))
        idx = rng.integers(0, len(keys), (10000, len(keys)))
        g = {'pairs': len(keys), 'success': {a: round(float(np.mean([v[k]['success'] for k in keys])), 3) for a, v in arms.items()}}
        for x, y in (('high', 'low'), ('low', 'j3_latent')):
            d = np.array([float(arms[x][k]['success']) - float(arms[y][k]['success']) for k in keys])
            g[f'{x} minus {y}'] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
        out['groups'][name] = g
    (ROOT / 'results/j11.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['oracle', 'merge', 'summary'])
    p.add_argument('--arm', choices=list(ARMS), default='high')
    p.add_argument('--shard', type=int, nargs=2)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    {'oracle': oracle, 'merge': merge, 'summary': summary}[a.cmd](a)


if __name__ == '__main__':
    main()
