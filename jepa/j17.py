"""J17 (docs/PREREG.md): does stopping on arrival help the first planner? Arm A with J4's arrival comparator.

    ext/venv/bin/python -m jepa.j17 run [--limit n]     # -> ext/runs/j17/stop.json (resumes)
    ext/venv/bin/python -m jepa.j17 summary             # -> results/j17_stop.json, results/j17.json

J3's arm A (jepa/j3.run_model) with one addition, the rule arm E used in J4: at each replan the arrival comparator
(ext/runs/pred2/arrivehead.pt) reads the current frame against the goal frame; the agent stops when it reads at most
0.40 and stays stopped until it reads above 0.55 (results/j4_arrive_config.json). While stopped it idles until the
next replan. No memory, no tuning. Compared with the stored arm A on the same 500 test pairs.
"""
import argparse
import json
import time

import numpy as np
import torch

from jepa import j3
from jepa.record import ROOT
from jepa.train import CHUNK, CONTEXT

OUT = ROOT / 'ext/runs/j17'
CFG = json.loads((ROOT / 'results/j4_arrive_config.json').read_text())['settings']
STOP, RELEASE = CFG['stop'], CFG['release']


def run_stop(env, pair, models, rng):
    goal = models.encode(j3.setup(env, pair)).astype(np.float32)
    goal_t = torch.from_numpy(goal)
    track = j3.Track(env, pair['goal'])
    frames = [env.frame()]
    for _ in range(j3.FILL_TICS):
        env.step(j3.IDLE); frames.append(env.frame())
    cem, stopped, stops, replans, alive = j3.Cem(rng), False, 0, 0, True
    while alive:
        z = np.stack([models.encode(frames[-1 - (CONTEXT - 1 - i) * CHUNK])[0] for i in range(CONTEXT)])[None].astype(np.float32)
        with torch.no_grad():
            sight = float(models.arrive(torch.from_numpy(z[0, -1:]), goal_t)[0])
        stopped = sight <= STOP or (stopped and sight <= RELEASE)
        stops, replans = stops + stopped, replans + 1
        plan = cem.plan(lambda seqs: models.rollout.predict({'z': z, 'actions': j3.ACTION_TABLE[seqs], 'goal': goal})['cost'])
        for prim in plan[:j3.EXECUTE]:
            for _ in range(CHUNK):
                alive = track.step(j3.IDLE if stopped else j3.buttons(prim))
                if not alive:
                    break
                frames.append(env.frame())
            if not alive:
                break
    return {**track.result(), 'replans': replans, 'stops': int(stops), 'stopped_at_end': bool(stopped)}


def run(a):
    out_dir = OUT / 'smoke' if a.limit else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = json.loads((ROOT / 'results/j3_pairs_test.json').read_text())
    todo = todo[:a.limit] if a.limit else todo
    out, models, envs, t0 = out_dir / 'stop.json', j3.Models('A', head=True), {}, time.time()
    rows = json.loads(out.read_text())['episodes'] if out.exists() else []
    for i, pair in enumerate(todo):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], 'j17_stop')
        row = run_stop(envs[pair['map']], pair, models, np.random.default_rng([7, pair['t'], pair['k']]))
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row})
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f'stop: {i + 1}/{len(todo)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, ever {np.mean([r["ever"] for r in rows]):.3f}, '
                  f'{time.time() - t0:.0f} s', flush=True)
            out.write_text(json.dumps({'arm': 'A with stop', 'stop': STOP, 'release': RELEASE, 'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


def summary(_=None):
    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(path.read_text())['episodes']}
    (ROOT / 'results/j17_stop.json').write_text((OUT / 'stop.json').read_text())
    stop, plain = load(OUT / 'stop.json'), load(ROOT / 'results/j3_test_A.json')
    out = {'what': 'J17 (docs/PREREG.md): arm A with the arrival comparator (stop 0.40, release 0.55) against the stored arm A, J3 test pairs', 'groups': {}}
    for name, keep in (('MAP01-03', lambda r: not r['cross']), ('MAP04/06', lambda r: r['cross']),
                       ('MAP01-03, start under 256 units', lambda r: not r['cross'] and r['start_distance'] < 256),
                       ('MAP01-03, start 256 units or more', lambda r: not r['cross'] and r['start_distance'] >= 256)):
        keys = sorted(k for k in set(stop) & set(plain) if keep(stop[k]))
        idx = np.random.default_rng(0).integers(0, len(keys), (10000, len(keys)))
        s, p = [stop[k] for k in keys], [plain[k] for k in keys]
        g = {'pairs': len(keys), 'stop': {'success': j3.rate(s), 'ever_within': j3.rate(s, 'ever'), 'arrived_then_left': j3.rate([{'x': r['ever'] and not r['success']} for r in s], 'x'),
                                          'stopped_at_end': j3.rate(s, 'stopped_at_end'),
                                          'stopped_at_end_and_outside': j3.rate([{'x': r['stopped_at_end'] and not r['success']} for r in s], 'x'),
                                          'share_of_replans_stopped': round(float(sum(r['stops'] for r in s) / sum(r['replans'] for r in s)), 3)},
             'plain': {'success': j3.rate(p), 'ever_within': j3.rate(p, 'ever'), 'arrived_then_left': j3.rate([{'x': r['ever'] and not r['success']} for r in p], 'x')}}
        for key in ('success', 'ever'):
            d = np.array([float(stop[k][key]) - float(plain[k][key]) for k in keys])
            g[f'stop minus plain, {key}'] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
        out['groups'][name] = g
    (ROOT / 'results/j17.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run', 'summary'])
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    {'run': run, 'summary': summary}[a.cmd](a)


if __name__ == '__main__':
    main()
