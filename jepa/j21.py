"""J21 (docs/PREREG.md): 90 seconds. J15 again with 3,150 tics in place of 1,050, read at tics 350, 1,050, 2,100 and 3,150.

    ext/venv/bin/python -m jepa.j21 run --arm A [--limit n]     # also D, random -> ext/runs/j21/<arm>.json (resumes)
    ext/venv/bin/python -m jepa.j21 summary                     # -> results/j21_<arm>.json, results/j21.json

J15's code and pairs with only the length and the marks changed (jepa/j15.py is not edited: its constants are set here).
"""
import argparse
import json

import numpy as np

from jepa import j15
from jepa.record import ROOT

TICS, MARKS = 3150, (350, 1050, 2100, 3150)
OUT = ROOT / 'ext/runs/j21'
j15.TICS, j15.MARKS, j15.OUT = TICS, MARKS, OUT
ARMS = j15.ARMS


def summary(_=None):
    rng = np.random.default_rng(0)
    new, old = {}, {}
    for arm in ARMS:
        d = json.loads((OUT / f'{arm}.json').read_text())
        d['what'] = 'J21'
        (ROOT / f'results/j21_{arm}.json').write_text(json.dumps(d, indent=1))
        new[arm] = {(r['source'], r['t'], r['k']): r for r in d['episodes']}
        old[arm] = {(r['source'], r['t'], r['k']): r for r in json.loads((ROOT / f'results/j15_{arm}.json').read_text())['episodes']}
    keys = sorted(set.intersection(*(set(v) for v in new.values())))
    val = lambda arm, m, f, ks: np.array([float(new[arm][k]['at'][str(m)][f]) for k in ks])

    def boot(d):
        idx = rng.integers(0, len(d), (10000, len(d)))
        return {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}

    def table(ks):
        t = {'pairs': len(ks)}
        for f in ('success', 'ever'):
            t[f] = {arm: {str(m): round(float(val(arm, m, f, ks).mean()), 3) for m in MARKS} for arm in ARMS}
            for lo in (1050, 350):
                gain = {arm: val(arm, 3150, f, ks) - val(arm, lo, f, ks) for arm in ARMS}
                t[f'{f}: 3150 minus {lo}'] = {arm: boot(gain[arm]) for arm in ARMS}
                t[f'{f}: gain of A minus gain of random, {lo} to 3150'] = boot(gain['A'] - gain['random'])
                t[f'{f}: gain of D minus gain of A, {lo} to 3150'] = boot(gain['D'] - gain['A'])
        t['success at 3150: D minus A'] = boot(val('D', 3150, 'success', ks) - val('A', 3150, 'success', ks))
        return t
    near = [k for k in keys if new['A'][k]['start_distance'] < 256]
    far = [k for k in keys if new['A'][k]['start_distance'] >= 256]
    out = {'what': 'J21 (docs/PREREG.md): arms A, D and random at 3,150 tics, read at tics 350, 1,050, 2,100 and 3,150 of the same episodes; the 120 test pairs of J15',
           'all': table(keys), 'start_under_256': table(near), 'start_256_or_more': table(far),
           'repeat_check (tics 350 and 1050 here against the same tics of J15, same pairs)': {
               arm: {str(m): {'here': round(float(val(arm, m, 'success', keys).mean()), 3),
                              'then': round(float(np.mean([old[arm][k]['at'][str(m)]['success'] for k in keys])), 3),
                              'same_outcome': round(float(np.mean([new[arm][k]['at'][str(m)]['success'] == old[arm][k]['at'][str(m)]['success'] for k in keys])), 3)}
                     for m in (350, 1050)} for arm in ARMS}}
    (ROOT / 'results/j21.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run', 'summary'])
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--limit', type=int, help='smoke test: output goes to ext/runs/j21/smoke')
    a = p.parse_args()
    {'run': j15.run, 'summary': summary}[a.cmd](a)


if __name__ == '__main__':
    main()
