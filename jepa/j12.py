"""J12 (docs/PREREG.md): Temporal-Distance-JEPA's learned cost with the real engine as the model.

Runs in the LeWM environment with J10C_REPO=tdjepa (see jepa/j10c.py, which also makes J12's planner runs):

    J10C_REPO=tdjepa <venv_lewm>/bin/python -m jepa.j12 oracle --ckpt td_doom/weights_epoch_42.pt --cost td_jepa [--shard i n]
    J10C_REPO=tdjepa <venv_lewm>/bin/python -m jepa.j12 merge --cost td_jepa        # -> results/j12_oracle_td_jepa.json
    J10C_REPO=tdjepa <venv_lewm>/bin/python -m jepa.j12 summary                     # -> results/j12_oracle.json

J3's engine arm (j3.run_oracle, the 160 test pairs of J11) with the cost between the model's latent of the frame a
rollout ends on and its latent of the goal image: 'td_jepa' is the trained directed distance d(frame -> goal),
'mse' the squared distance between the same two latents.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import j10c
from . import j3

ROOT = Path(__file__).resolve().parents[1]
STAGE = os.environ.get('J12_STAGE', 'j12')        # J13 reruns both tests on its own model: J12_STAGE=j13
OUT = ROOT / 'ext/runs' / STAGE


class Model:
    def __init__(self, ckpt, cost, img=96):
        self.planner = j10c.Planner(ckpt, img, 'cpu')
        self.net, self.kind = self.planner.model, cost

    @torch.no_grad()
    def encode(self, frame):
        return self.net.encode({'pixels': self.planner.pixels(frame)})['emb'][:, -1]      # [1, 192]

    @torch.no_grad()
    def cost(self, z, goal):
        return self.net.distance(z, goal)[0] if self.kind == 'td_jepa' else (z - goal).pow(2).sum()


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
    tag = f'{a.cost}_s{a.shard[0]}' if a.shard else a.cost
    out, model, envs, t0 = OUT / f'oracle_{tag}.json', Model(a.ckpt, a.cost), {}, time.time()
    OUT.mkdir(exist_ok=True)
    rows = json.loads(out.read_text())['episodes'] if out.exists() else []
    for i, pair in enumerate(todo):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], f'{STAGE}_{tag}')
        row = j3.run_oracle(envs[pair['map']], pair, model, np.random.default_rng([7, pair['t'], pair['k']]), 'model')
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row})
        out.write_text(json.dumps({'what': STAGE.upper(), 'ckpt': a.ckpt, 'cost': a.cost, 'episodes': rows}, indent=1))
        print(f'{tag}: {i + 1}/{len(todo)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
    for env in envs.values():
        env.close()


def merge(a):
    parts = [json.loads(p.read_text()) for p in sorted(OUT.glob(f'oracle_{a.cost}_s*.json'))]
    rows = [r for part in parts for r in part['episodes']]
    (ROOT / f'results/{STAGE}_oracle_{a.cost}.json').write_text(json.dumps({'what': f'{STAGE.upper()}: engine rollouts, the Temporal-Distance-JEPA model\'s cost',
                                                                        'ckpt': parts[0]['ckpt'], 'cost': a.cost, 'episodes': rows}, indent=1))
    print(a.cost, len(rows), 'episodes, success', round(float(np.mean([r['success'] for r in rows])), 3))


def summary(_=None):
    rng = np.random.default_rng(0)

    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(Path(path).read_text())['episodes']}
    arms = {'td_jepa': load(ROOT / f'results/{STAGE}_oracle_td_jepa.json'), 'mse': load(ROOT / f'results/{STAGE}_oracle_mse.json'),
            'dinov2_low': load(ROOT / 'results/j11_oracle_low.json'), 'j3_pose': load(ROOT / 'results/j3_test_oracle_pose.json')}
    keys = sorted(set.intersection(*(set(v) for v in arms.values())))
    idx = rng.integers(0, len(keys), (10000, len(keys)))
    out = {'what': f'{STAGE.upper()} (docs/PREREG.md): engine rollouts with the Temporal-Distance-JEPA model\'s costs', 'pairs': len(keys),
           'success': {a: round(float(np.mean([v[k]['success'] for k in keys])), 3) for a, v in arms.items()}}
    compare = [('td_jepa', 'mse'), ('td_jepa', 'dinov2_low'), ('mse', 'dinov2_low')]
    if STAGE != 'j12':                          # the same model family trained on J12's recordings
        arms['j12_td_jepa'], arms['j12_mse'] = load(ROOT / 'results/j12_oracle_td_jepa.json'), load(ROOT / 'results/j12_oracle_mse.json')
        compare += [('td_jepa', 'j12_td_jepa'), ('mse', 'j12_mse')]
        keys = sorted(set.intersection(*(set(v) for v in arms.values())))
        out['success'] = {a: round(float(np.mean([v[k]['success'] for k in keys])), 3) for a, v in arms.items()}
    for x, y in compare:
        d = np.array([float(arms[x][k]['success']) - float(arms[y][k]['success']) for k in keys])
        out[f'{x} minus {y}'] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
    (ROOT / f'results/{STAGE}_oracle.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def plans(_=None):
    """The planner runs (jepa/j10c.py, 60 development pairs): the TD model under each cost, beside part C's LeWM and arm A."""
    rng = np.random.default_rng(0)

    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(Path(path).read_text())['episodes']}
    arms = {'td_jepa': load(ROOT / f'results/j10_{STAGE}_td.json'), 'mse': load(ROOT / f'results/j10_{STAGE}_mse.json'),
            'part_c_lewm': load(ROOT / 'results/j10_c_lewm.json'), 'arm_A': load(ROOT / 'results/j3_deva_A.json')}
    keys = sorted(set.intersection(*(set(v) for v in arms.values())))
    idx = rng.integers(0, len(keys), (10000, len(keys)))
    out = {'what': f'{STAGE.upper()} (docs/PREREG.md): Temporal-Distance-JEPA on Doom, planner runs on the 60 development pairs', 'pairs': len(keys),
           'success': {a: round(float(np.mean([v[k]['success'] for k in keys])), 3) for a, v in arms.items()},
           'ever_within': {a: round(float(np.mean([v[k]['ever'] for k in keys])), 3) for a, v in arms.items()}}
    compare = [('td_jepa', 'part_c_lewm'), ('td_jepa', 'arm_A'), ('td_jepa', 'mse'), ('mse', 'part_c_lewm')]
    if STAGE != 'j12':
        arms['j12_td_jepa'], arms['j12_mse'] = load(ROOT / 'results/j10_j12_td.json'), load(ROOT / 'results/j10_j12_mse.json')
        compare += [('td_jepa', 'j12_td_jepa'), ('mse', 'j12_mse')]
        keys = sorted(set.intersection(*(set(v) for v in arms.values())))
        for name in ('success', 'ever'):
            out['success' if name == 'success' else 'ever_within'] = {a: round(float(np.mean([v[k][name] for k in keys])), 3) for a, v in arms.items()}
    for x, y in compare:
        d = np.array([float(arms[x][k]['success']) - float(arms[y][k]['success']) for k in keys])
        out[f'{x} minus {y}'] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
    (ROOT / f'results/{STAGE}_plans.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['oracle', 'merge', 'summary', 'plans'])
    p.add_argument('--ckpt')
    p.add_argument('--cost', choices=['td_jepa', 'mse'], default='td_jepa')
    p.add_argument('--shard', type=int, nargs=2)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    {'oracle': oracle, 'merge': merge, 'summary': summary, 'plans': plans}[a.cmd](a)


if __name__ == '__main__':
    main()
