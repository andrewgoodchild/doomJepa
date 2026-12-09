"""J15 (docs/PREREG.md): does more time help? The first planner, the map memory and random presses at 30 seconds.

    ext/venv/bin/python -m jepa.j15 run --arm A [--limit n]     # also D, random -> ext/runs/j15/<arm>.json (resumes)
    ext/venv/bin/python -m jepa.j15 summary                     # -> results/j15_<arm>.json, results/j15.json

J3's episode and arms through J3's code with only the length changed: 1,050 tics in place of 350, on the first 20
test pairs of each MAP01-03 source (120 pairs). Each episode also records where it stood at tics 350 and 700, so
10, 20 and 30 seconds are read from the same run. Arm D uses its frozen settings (results/j4_subgoal_config.json).
"""
import argparse
import json
import time

import numpy as np

from jepa import j3, probe
from jepa.record import ROOT

TICS, MARKS, PER_SOURCE = 1050, (350, 700, 1050), 20
OUT = ROOT / 'ext/runs/j15'
ARMS = ('A', 'D', 'random')
OLD = {'A': 'j3_test_A', 'D': 'j3_test_D', 'random': 'j3_test_random'}      # the same arms at 350 tics, run in J3 and J4


class Track(j3.Track):
    """J3's, with the result it would have given had the episode ended at each mark."""
    def __init__(self, env, goal):
        super().__init__(env, goal)
        self.at = {}

    def step(self, b, tics=1):
        for _ in range(tics):
            alive = super().step(b)
            if self.tics in MARKS and self.tics not in self.at:
                self.at[self.tics] = {'success': bool(not self.left and j3.pose_distance(self.pose, self.goal) <= 1), 'ever': bool(self.ever)}
            if not alive:
                return False
        return True

    def result(self):
        last = {'success': False, 'ever': bool(self.ever)}                  # the level was left before the mark
        return {**super().result(), 'at': {str(m): self.at.get(m, last) for m in MARKS}}


def pairs():
    count, keep = {}, []
    for p in json.loads((ROOT / 'results/j3_pairs_test.json').read_text()):
        count[p['source']] = count.get(p['source'], 0) + 1
        if not p['cross'] and count[p['source']] <= PER_SOURCE:
            keep.append(p)
    return keep


def run(a):
    j3.EPISODE_TICS, j3.Track = TICS, Track
    out_dir = OUT / 'smoke' if a.limit else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    out, todo = out_dir / f'{a.arm}.json', pairs()[:a.limit] if a.limit else pairs()
    cfg = json.loads((ROOT / 'results/j4_subgoal_config.json').read_text())['settings'] if a.arm == 'D' else None
    models = j3.Models(cfg['cost'], head=True) if a.arm == 'D' else j3.Models('A') if a.arm == 'A' else None
    rows = json.loads(out.read_text())['episodes'] if out.exists() else []
    envs, memories, recorded, t0 = {}, {}, {}, time.time()
    for i, pair in enumerate(todo):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], f'j15_{a.arm}')
        env, rng = envs[pair['map']], np.random.default_rng([7, pair['t'], pair['k']])
        if a.arm == 'A':
            row = j3.run_model(env, pair, models, rng)
        elif a.arm == 'random':
            row = j3.run_random(env, pair, rng)
        else:
            import torch
            from jepa.memory import Memory
            if 'episode' not in pair:
                if pair['source'] not in recorded:
                    recorded[pair['source']] = probe.load(pair['source'], ROOT / 'ext/data')[2]
                pair['episode'] = int(recorded[pair['source']][pair['t']])
            if pair['map'] not in memories:
                memories[pair['map']] = Memory(pair['map'])
            row = j3.run_subgoal(env, pair, models, rng, memories[pair['map']], cfg)
            torch.mps.empty_cache()
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row})
        out.write_text(json.dumps({'what': 'J15', 'arm': a.arm, 'tics': TICS, 'config': cfg, 'episodes': rows}, indent=1))
        print(f'{a.arm}: {i + 1}/{len(todo)} episodes, at 350/700/1050 success '
              + ' '.join(f'{np.mean([r["at"][str(m)]["success"] for r in rows]):.3f}' for m in MARKS) + f', {time.time() - t0:.0f} s', flush=True)
    for env in envs.values():
        env.close()


def summary(_=None):
    rng = np.random.default_rng(0)
    new, old = {}, {}
    for arm in ARMS:
        d = json.loads((OUT / f'{arm}.json').read_text())
        (ROOT / f'results/j15_{arm}.json').write_text(json.dumps(d, indent=1))
        new[arm] = {(r['source'], r['t'], r['k']): r for r in d['episodes']}
        old[arm] = {(r['source'], r['t'], r['k']): r for r in json.loads((ROOT / f'results/{OLD[arm]}.json').read_text())['episodes']}
    keys = sorted(set.intersection(*(set(v) for v in new.values())))
    val = lambda arm, m, f, ks: np.array([float(new[arm][k]['at'][str(m)][f]) for k in ks])

    def boot(d):
        idx = rng.integers(0, len(d), (10000, len(d)))
        return {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}

    def table(ks):
        t = {'pairs': len(ks)}
        for f in ('success', 'ever'):
            t[f] = {arm: {str(m): round(float(val(arm, m, f, ks).mean()), 3) for m in MARKS} for arm in ARMS}
            gain = {arm: val(arm, 1050, f, ks) - val(arm, 350, f, ks) for arm in ARMS}
            t[f'{f}: 1050 minus 350'] = {arm: boot(gain[arm]) for arm in ARMS}
            t[f'{f}: gain of A minus gain of random'] = boot(gain['A'] - gain['random'])
            t[f'{f}: gain of D minus gain of A'] = boot(gain['D'] - gain['A'])
        t['success at 1050: D minus A'] = boot(val('D', 1050, 'success', ks) - val('A', 1050, 'success', ks))
        return t
    near = [k for k in keys if new['A'][k]['start_distance'] < 256]
    far = [k for k in keys if new['A'][k]['start_distance'] >= 256]
    out = {'what': 'J15 (docs/PREREG.md): arms A, D and random at 1,050 tics, read at tics 350, 700 and 1,050 of the same episodes; 120 test pairs on MAP01-03',
           'all': table(keys), 'start_under_256': table(near), 'start_256_or_more': table(far),
           'repeat_check (tic 350 here against the 350-tic runs of J3 and J4, same pairs)': {
               arm: {'here': round(float(val(arm, 350, 'success', keys).mean()), 3), 'then': round(float(np.mean([old[arm][k]['success'] for k in keys])), 3),
                     'same_outcome': round(float(np.mean([new[arm][k]['at']['350']['success'] == old[arm][k]['success'] for k in keys])), 3)} for arm in ARMS}}
    (ROOT / 'results/j15.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run', 'summary'])
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--limit', type=int, help='smoke test: output goes to ext/runs/j15/smoke')
    a = p.parse_args()
    {'run': run, 'summary': summary}[a.cmd](a)


if __name__ == '__main__':
    main()
