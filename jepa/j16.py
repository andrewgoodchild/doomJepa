"""J16 (docs/PREREG.md): does a column-shift-tolerant comparison lift the ceiling of the picture cost? Engine arm.

    ext/venv/bin/python -m jepa.j16 oracle [--shard i n] [--limit n]    # -> ext/runs/j16/oracle_shift_s<i>.json
    ext/venv/bin/python -m jepa.j16 merge                               # -> results/j16_oracle_shift.json
    ext/venv/bin/python -m jepa.j16 summary                             # -> results/j16.json

J11's arm 'low' (J3's engine arm, the same 160 test pairs, search, pixels and encoder, CPU) with one change: the cost
between a rolled-out frame and the goal is the smallest, over column shifts of -3 to +3 of the 6 x 8 token grid, of
the mean squared difference over the overlapping columns (jepa/shiftcost.py, weight 0). Compared with J11's 'low'.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import j3, j11
from .shiftcost import COLS, ROWS, shifted

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ext/runs/j16'


class Encoder(j11.Encoder):
    def cost(self, z, goal):
        return shifted(z.reshape(1, ROWS, COLS, -1), goal.reshape(ROWS, COLS, -1)).min()


def oracle(a):
    torch.set_num_threads(1)
    todo = j11.pairs()
    todo = todo[a.shard[0]::a.shard[1]] if a.shard else todo
    todo = todo[:a.limit] if a.limit else todo
    tag = f'shift_s{a.shard[0]}' if a.shard else 'shift'
    out_dir = Path(a.out) if a.out else OUT
    out_dir.mkdir(exist_ok=True, parents=True)
    out, model, envs, t0 = out_dir / f'oracle_{tag}.json', Encoder('low'), {}, time.time()
    rows = json.loads(out.read_text())['episodes'] if out.exists() else []
    for i, pair in enumerate(todo):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = j11.Env(pair['map'], f'j16_{tag}', 'low')
        row = j3.run_oracle(envs[pair['map']], pair, model, np.random.default_rng([7, pair['t'], pair['k']]), 'model')
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row})
        out.write_text(json.dumps({'what': 'J16', 'arm': 'shift', 'episodes': rows}, indent=1))
        print(f'{tag}: {i + 1}/{len(todo)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
    for env in envs.values():
        env.close()


def merge(_=None):
    rows = [r for p in sorted(OUT.glob('oracle_shift_s*.json')) for r in json.loads(p.read_text())['episodes']]
    (ROOT / 'results/j16_oracle_shift.json').write_text(json.dumps({'what': 'J16: engine rollouts, DINOv2 latent cost, column shifts of up to 3',
                                                                    'arm': 'shift', 'episodes': rows}, indent=1))
    print('shift', len(rows), 'episodes, success', round(float(np.mean([r['success'] for r in rows])), 3))


def summary(_=None):
    rng = np.random.default_rng(0)

    def load(name):
        return {(r['source'], r['t'], r['k']): r for r in json.loads((ROOT / f'results/{name}.json').read_text())['episodes']}
    arms = {'shift': load('j16_oracle_shift'), 'plain': load('j11_oracle_low'), 'pose': load('j3_test_oracle_pose')}
    out = {'what': 'J16 (docs/PREREG.md): engine rollouts with the DINOv2 latent cost, column-shift-tolerant against plain (J11 low)', 'groups': {}}
    for name, keep in (('all', lambda r: True), ('MAP01-03', lambda r: not r['cross']), ('MAP04/06', lambda r: r['cross']),
                       ('start under 256 units', lambda r: r['start_distance'] < 256), ('start 256 units or more', lambda r: r['start_distance'] >= 256)):
        keys = sorted(k for k in set.intersection(*(set(v) for v in arms.values())) if keep(arms['plain'][k]))
        idx = rng.integers(0, len(keys), (10000, len(keys)))
        g = {'pairs': len(keys)}
        for a in ('shift', 'plain', 'pose'):
            rows = [arms[a][k] for k in keys]
            g[a] = {'success': j3.rate(rows), 'ever_within': j3.rate(rows, 'ever'),
                    'ends_within_64_units_but_over_30_degrees': round(float(np.mean([r['final_position_error'] <= j3.POS_OK and abs(r['final_angle_error']) > j3.ANG_OK
                                                                                     for r in rows])), 3)}
        for key in ('success', 'ever'):
            d = np.array([float(arms['shift'][k][key]) - float(arms['plain'][k][key]) for k in keys])
            g[f'shift minus plain, {key}'] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
        out['groups'][name] = g
    (ROOT / 'results/j16.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['oracle', 'merge', 'summary'])
    p.add_argument('--shard', type=int, nargs=2)
    p.add_argument('--limit', type=int)
    p.add_argument('--out', help='another output folder (smoke tests)')
    a = p.parse_args()
    {'oracle': oracle, 'merge': merge, 'summary': summary}[a.cmd](a)


if __name__ == '__main__':
    main()
