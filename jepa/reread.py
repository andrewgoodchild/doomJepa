"""Readings added on 2026-12-30 after an outside review, from episode files already in results/. Nothing is run.

    ext/venv/bin/python -m jepa.reread      # -> results/reread.json

  horizon   J5's 128-tic runs on the 60 development pairs, compared pair by pair: cost against model.
  memory    the map memory (arm D) minus the first planner (arm A) over both sets of test pairs, by start distance.
  overlap   how close in time the second set of test pairs starts to the first.
  new_maps  the first planner and the real-game simulator on near goals, random-walk recordings, MAP01-03 against MAP04/06.
  published the planners of J8 to J13 against the rebuilt arm A on the same 60 development pairs.

None of these was registered; they describe results already seen. Intervals: paired bootstrap, 10,000 draws, seed 0.
"""
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / 'results'
FAR = 256


def episodes(name):
    rows = json.loads((RESULTS / f'{name}.json').read_text())['episodes']
    return {(e['source'], e['t'], e['k']): e for e in rows}


def interval(d, groups=None):
    """95 % bootstrap interval of the mean of d; whole groups are drawn when given."""
    rng = np.random.default_rng(0)
    if groups is None:
        means = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    else:
        ids = sorted(set(groups)); at = {g: i for i, g in enumerate(ids)}
        total, n = np.zeros(len(ids)), np.zeros(len(ids))
        for v, g in zip(d, groups):
            total[at[g]] += v; n[at[g]] += 1
        pick = rng.integers(0, len(ids), (10000, len(ids)))
        means = total[pick].sum(1) / n[pick].sum(1)
    return [round(float(v), 3) for v in np.percentile(means, [2.5, 97.5])]


def compare(x, y, keep=lambda e: True, block=None):
    keys = [k for k in x if k in y and keep(x[k])]
    a, b = (np.array([float(s[k]['success']) for k in keys]) for s in (x, y))
    out = {'pairs': len(keys), 'first': round(a.mean(), 3), 'second': round(b.mean(), 3),
           'difference': round((a - b).mean(), 3), 'interval': interval(a - b)}
    if block:       # neighbouring start times in one recording drawn together (a key ends in source, t, k)
        out[f'interval_blocks_of_{block}_tics'] = interval(a - b, [(k[-3], k[-2] // block) for k in keys])
    return out


def by_distance(x, y, keep=lambda e: True, block=None):
    return {'all': compare(x, y, keep, block),
            'start_under_256': compare(x, y, lambda e: keep(e) and e['start_distance'] < FAR, block),
            'start_256_or_more': compare(x, y, lambda e: keep(e) and e['start_distance'] >= FAR, block)}


def main():
    run = {n: episodes(f) for n, f in {
        'engine, trained cost': 'j5_ceiling_B_mean_8', 'engine, latent distance': 'j5_ceiling_A_mean_8',
        'engine, true distance': 'j5_ceiling_pose_mean_8', 'engine, trained cost, 32 tics': 'j5_ceiling_B_mean_2',
        'pred2, trained cost': 'j5_model_B_mean_8', 'pred2, trained cost, 32 tics': 'j5_model_B_mean_2',
        'arm A': 'j3_deva_A'}.items()}
    pairs = [('engine, trained cost', 'pred2, trained cost'), ('engine, true distance', 'engine, trained cost'),
             ('engine, trained cost', 'engine, latent distance'), ('engine, trained cost', 'engine, trained cost, 32 tics'),
             ('engine, trained cost, 32 tics', 'pred2, trained cost, 32 tics'), ('engine, trained cost', 'arm A'),
             ('engine, latent distance', 'arm A')]
    out = {'what': __doc__.split('\n')[0], 'horizon': {f'{a} minus {b}': by_distance(run[a], run[b]) for a, b in pairs}}

    known = lambda e: not e['cross']
    arm = {(a, s): episodes(f'j3_{s}_{a}') for a in 'AD' for s in ('test', 'test2')}
    both = {a: {(s, *k): e for s in ('test', 'test2') for k, e in arm[a, s].items()} for a in 'AD'}
    out['memory'] = {'D minus A, both tests, MAP01-03': by_distance(both['D'], both['A'], known, 700),
                     'D minus A, first test': by_distance(arm['D', 'test'], arm['A', 'test'], known),
                     'D minus A, second test': by_distance(arm['D', 'test2'], arm['A', 'test2'], known)}

    first, second = (json.loads((RESULTS / f'j3_pairs_{s}.json').read_text()) for s in ('test', 'test2'))
    out['overlap'] = {}
    for name, cross in (('MAP01-03', False), ('MAP04/06', True)):
        gap = np.array([min(abs(p['t'] - q['t']) for q in first if q['source'] == p['source']) for p in second if p['cross'] == cross])
        out['overlap'][name] = {'pairs': len(gap), 'same_start': int((gap == 0).sum()),
                                'share_within_35_tics': round(float((gap <= 35).mean()), 3),
                                'share_within_175_tics': round(float((gap <= 175).mean()), 3)}

    engine = {**episodes('j3_test_oracle_latent'), **episodes('j14_oracle_dinov2')}
    walk = lambda e: e['source'].endswith('random') and e['start_distance'] < FAR
    rate = lambda s, cross: round(float(np.mean([e['success'] for e in s.values() if walk(e) and e['cross'] == cross])), 3)
    out['new_maps'] = {'what': 'near goals, random-walk recordings: MAP01-03, then MAP04/06',
                       'arm A, both tests': [rate(both['A'], c) for c in (False, True)],
                       'engine as the model, first test': [rate(engine, c) for c in (False, True)],
                       'engine minus arm A, all pairs, first test': {
                           'MAP01-03': compare(engine, arm['A', 'test'], known),
                           'MAP04/06': compare(engine, arm['A', 'test'], lambda e: e['cross'])}}

    out['published'] = {f'{n} minus arm A': compare(episodes(n), run['arm A']) for n in (
        'j8_t1_model_last', 'j8_t1_model_mean', 'j8_t4_doom_lewm_big', 'j8_t4_doom_lewm_small', 'j8_t4_doom_lewm_idm_big',
        'j8_t4_doom_lewm_idm_small', 'j9_reg_flat_lewm', 'j9_reg_flat_lewm_idm', 'j9_reg_two', 'j9_reg_l1flat',
        'j9_s43_flat_lewm', 'j9_s43_two', 'j9_s43_l1flat', 'j10_c_lewm', 'j10_j12_td', 'j10_j12_mse', 'j10_j13_td', 'j10_j13_mse')}
    (RESULTS / 'reread.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
