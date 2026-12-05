"""J14 (docs/PREREG.md): is the plain-distance cost of J13's encoder better than DINOv2's? Engine arm, 340 unused pairs.

    <venv_lewm>/bin/python -m jepa.j14 oracle --arm j13 [--shard i n]     # also --arm j12; -> ext/runs/j14_<arm>/
    ext/venv/bin/python   -m jepa.j14 oracle --arm dinov2 [--shard i n]   # -> ext/runs/j14_dinov2/
    ext/venv/bin/python   -m jepa.j14 merge                               # -> results/j14_oracle_<arm>.json
    ext/venv/bin/python   -m jepa.j14 summary                             # -> results/j14.json

Nothing is trained. The arms are J12's and J11's code unchanged (jepa/j12.py with cost 'mse', jepa/j11.py arm
'low'); only the pair list differs: the 340 pairs of results/j3_pairs_test.json that no engine arm has used.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import j3

ROOT = Path(__file__).resolve().parents[1]
CKPT = {'j13': ('td_doom13/weights_epoch_42.pt', 'doom13_train.h5'), 'j12': ('td_doom/weights_epoch_42.pt', 'doom_train.h5')}
ARMS = ('j13', 'j12', 'dinov2')
OLD = {'j13': 'j13_oracle_mse', 'j12': 'j12_oracle_mse', 'dinov2': 'j11_oracle_low'}      # the same arms on the first 160 pairs


def pairs():
    count, rest = {}, []
    for p in json.loads((ROOT / 'results/j3_pairs_test.json').read_text()):
        count[p['source']] = count.get(p['source'], 0) + 1
        if count[p['source']] > j3.ORACLE_PER_SOURCE:
            rest.append(p)
    return rest


def oracle(a):
    if a.arm == 'dinov2':
        from . import j11
        j11.pairs, j11.OUT = pairs, ROOT / 'ext/runs/j14_dinov2'
        j11.oracle(argparse.Namespace(arm='low', shard=a.shard, limit=a.limit))
    else:
        ckpt, data = CKPT[a.arm]
        os.environ.update(J12_STAGE=f'j14_{a.arm}', J10C_REPO='tdjepa', J10C_DATA=data)      # read when j12 and j10c are imported
        from . import j12
        j12.pairs = pairs
        j12.oracle(argparse.Namespace(ckpt=ckpt, cost='mse', shard=a.shard, limit=a.limit))


def merge(_=None):
    for arm in ARMS:
        parts = sorted((ROOT / f'ext/runs/j14_{arm}').glob('oracle_*_s*.json'))
        rows = [r for p in parts for r in json.loads(p.read_text())['episodes']]
        (ROOT / f'results/j14_oracle_{arm}.json').write_text(json.dumps({'what': 'J14: engine rollouts on the 340 unused test pairs', 'arm': arm,
                                                                       'episodes': rows}, indent=1))
        print(arm, len(rows), 'episodes, success', round(float(np.mean([r['success'] for r in rows])), 3))


def table(arms, keys, rng):
    idx = rng.integers(0, len(keys), (10000, len(keys)))
    out = {'pairs': len(keys), 'success': {a: round(float(np.mean([v[k]['success'] for k in keys])), 3) for a, v in arms.items()}}
    for x, y in (('j13', 'dinov2'), ('j13', 'j12'), ('j12', 'dinov2')):
        d = np.array([float(arms[x][k]['success']) - float(arms[y][k]['success']) for k in keys])
        out[f'{x} minus {y}'] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
    return out


def summary(_=None):
    def load(name):
        return {(r['source'], r['t'], r['k']): r for r in json.loads((ROOT / f'results/{name}.json').read_text())['episodes']}
    new = {a: load(f'j14_oracle_{a}') for a in ARMS}
    keys = sorted(set.intersection(*(set(v) for v in new.values())))
    groups = {'all': keys, 'start_under_256': [k for k in keys if new['j13'][k]['start_distance'] < 256],
              'start_256_or_more': [k for k in keys if new['j13'][k]['start_distance'] >= 256],
              'MAP01-03': [k for k in keys if not new['j13'][k]['cross']], 'MAP04_06': [k for k in keys if new['j13'][k]['cross']]}
    out = {'what': 'J14 (docs/PREREG.md): plain latent distance of the J13 and J12 encoders and DINOv2 distance, engine arm, 340 unused pairs',
           **{g: table(new, k, np.random.default_rng(0)) for g, k in groups.items()}}
    both = {a: {**load(OLD[a]), **new[a]} for a in ARMS}
    keys = sorted(set.intersection(*(set(v) for v in both.values())))
    out['pooled_with_the_first_160 (no line)'] = table(both, keys, np.random.default_rng(0))
    (ROOT / 'results/j14.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['oracle', 'merge', 'summary'])
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--shard', type=int, nargs=2)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    {'oracle': oracle, 'merge': merge, 'summary': summary}[a.cmd](a)


if __name__ == '__main__':
    main()
