"""J10 part D (docs/PREREG.md): a trained encoder's latent distance as the cost, with the real engine as the model.

    ext/venv/bin/python -m jepa.j10 oracle --run doom_lewm [--shard i n] [--limit n]   # -> ext/runs/j10/oracle_<run>_s<i>.json
    ext/venv/bin/python -m jepa.j10 merge --run doom_lewm                              # -> results/j10_oracle_<run>.json
    ext/venv/bin/python -m jepa.j10 summary                                            # -> results/j10_oracle.json
    ext/venv/bin/python -m jepa.j10 seeds                                              # part B -> results/j10_b.json

The episode, the search and the pairs are J3's engine arm (j3.run_oracle on the test split's first 20 pairs of each
source); only the encoder changes, to the TorchScript encoder exported by jepa/j8_export.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import j3

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ext/runs/j10'


class Encoder:
    def __init__(self, run):
        self.net = torch.jit.load(str(ROOT / 'ext/runs/j8/export' / run / 'encoder.pt'), map_location='cpu').eval()

    @torch.no_grad()
    def encode(self, frame):
        return self.net(torch.from_numpy(np.ascontiguousarray(frame))[None])[0].numpy()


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
    tag = f'{a.run}_s{a.shard[0]}' if a.shard else a.run
    out, model, envs, t0 = OUT / f'oracle_{tag}.json', Encoder(a.run), {}, time.time()
    OUT.mkdir(exist_ok=True)
    rows = json.loads(out.read_text())['episodes'] if out.exists() else []
    for i, pair in enumerate(todo):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], f'j10_{tag}')
        row = j3.run_oracle(envs[pair['map']], pair, model, np.random.default_rng([7, pair['t'], pair['k']]), 'latent')
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row})
        out.write_text(json.dumps({'what': 'J10 part D', 'run': a.run, 'episodes': rows}, indent=1))
        print(f'{tag}: {i + 1}/{len(todo)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
    for env in envs.values():
        env.close()


def merge(a):
    rows = [r for p in sorted(OUT.glob(f'oracle_{a.run}_s*.json')) for r in json.loads(p.read_text())['episodes']]
    (ROOT / f'results/j10_oracle_{a.run}.json').write_text(json.dumps({'what': 'J10 part D: engine rollouts, this encoder\'s latent distance as the cost',
                                                                       'run': a.run, 'episodes': rows}, indent=1))
    print(a.run, len(rows), 'episodes, success', round(float(np.mean([r['success'] for r in rows])), 3))


def summary():
    rng = np.random.default_rng(0)

    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(Path(path).read_text())['episodes']}
    arms = {'dinov2_latent': load(ROOT / 'results/j3_test_oracle_latent.json'), 'pose': load(ROOT / 'results/j3_test_oracle_pose.json')}
    arms.update({p.stem[len('j10_oracle_'):]: load(p) for p in sorted((ROOT / 'results').glob('j10_oracle_*.json'))})
    out = {'what': 'J10 part D (docs/PREREG.md): engine rollouts with each encoder\'s latent distance as the cost; MAP01-03 and MAP04/06 apart', 'groups': {}}
    for name, cross in (('MAP01-03', False), ('MAP04/06', True)):
        keys = sorted(k for k in set.intersection(*(set(v) for v in arms.values())) if arms['pose'][k]['cross'] == cross)
        idx = rng.integers(0, max(len(keys), 1), (10000, max(len(keys), 1)))
        g = {'pairs': len(keys), 'success': {a: round(float(np.mean([v[k]['success'] for k in keys])), 3) for a, v in arms.items()}, 'minus_dinov2_latent': {}}
        for a, v in arms.items():
            if a not in ('dinov2_latent', 'pose') and keys:
                d = np.array([float(v[k]['success']) - float(arms['dinov2_latent'][k]['success']) for k in keys])
                g['minus_dinov2_latent'][a] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(x), 3) for x in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
        out['groups'][name] = g
    (ROOT / 'results/j10_oracle.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def seeds():
    """Part B: J9's runs 1, 3 and 4 with the models trained again at seed 43, beside seed 42 and arm A, 60 pairs."""
    def load(name):
        return {(r['source'], r['t'], r['k']): r for r in json.loads((ROOT / f'results/{name}.json').read_text())['episodes']}

    def config(name):
        return json.loads((ROOT / f'results/{name}.json').read_text())['config']
    arm, rng = load('j3_deva_A'), np.random.default_rng(0)
    out = {'what': 'J10 part B (docs/PREREG.md): J9 runs 1, 3 and 4 with models trained again at seed 43, beside seed 42 and arm A; 60 development pairs', 'runs': {}}

    def diff(x, y, keys):
        d = np.array([float(x[k]['success']) - float(y[k]['success']) for k in keys])
        idx = rng.integers(0, len(keys), (10000, len(keys)))
        return {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
    for run in ('flat_lewm', 'two', 'l1flat'):
        new, old = load(f'j9_s43_{run}'), load(f'j9_reg_{run}')
        c43, c42 = config(f'j9_s43_{run}'), config(f'j9_reg_{run}')
        assert c43['settings'] == c42['settings'] and c43['model'] == c42['model']
        keys = sorted(set(new) & set(old) & set(arm))
        rate = lambda v, f: round(float(np.mean([v[k][f] for k in keys])), 3)
        out['runs'][run] = {'model': c43['model'], 'pairs': len(keys),
                            'success': {'seed43': rate(new, 'success'), 'seed42': rate(old, 'success'), 'arm_A': rate(arm, 'success')},
                            'ever_within': {'seed43': rate(new, 'ever'), 'seed42': rate(old, 'ever'), 'arm_A': rate(arm, 'ever')},
                            'seed43 minus seed42': diff(new, old, keys), 'seed43 minus arm_A': diff(new, arm, keys)}
    (ROOT / 'results/j10_b.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['oracle', 'merge', 'summary', 'seeds'])
    p.add_argument('--run')
    p.add_argument('--shard', type=int, nargs=2)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    {'oracle': oracle, 'merge': merge, 'seeds': lambda _: seeds()}.get(a.cmd, lambda _: summary())(a)


if __name__ == '__main__':
    main()
