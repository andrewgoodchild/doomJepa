"""J20 (docs/PREREG.md): the map memory planning with the plain latent cost A in place of the trained cost B.

The runs are J3's code with J20's settings files:

    ext/venv/bin/python -m jepa.j3 run --arm D --split test  --config results/j20_subgoal_config.json --tag costA
    ext/venv/bin/python -m jepa.j3 run --arm D --split test2 --config results/j20_subgoal_config.json --tag costA
    ext/venv/bin/python -m jepa.j3 run --arm D --split test2 --config results/j20_arrive_config.json  --tag E_costA
    ext/venv/bin/python -m jepa.j20                              # -> results/j20.json

Paired bootstrap over pairs, 10,000 draws, seed 0, against the stored arms on the same pairs.
"""
import json

import numpy as np

from jepa.record import ROOT

FILES = {'test': {'D_costA': 'j3_test_D_costA', 'D': 'j3_test_D', 'A': 'j3_test_A'},
         'test2': {'D_costA': 'j3_test2_D_costA', 'E_costA': 'j3_test2_D_E_costA', 'D': 'j3_test2_D', 'E': 'j3_test2_D_E', 'A': 'j3_test2_A'}}
DIFFS = {'test': [('D_costA', 'D'), ('D_costA', 'A')],
         'test2': [('D_costA', 'D'), ('D_costA', 'A'), ('E_costA', 'E'), ('E_costA', 'A'), ('E_costA', 'D_costA')]}


def main():
    rng = np.random.default_rng(0)

    def boot(d):
        idx = rng.integers(0, len(d), (10000, len(d)))
        return {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}

    out = {'what': 'J20 (docs/PREREG.md): arms D and E with cost A in place of cost B, against the stored arms on the same pairs'}
    for split, files in FILES.items():
        arms = {a: {(r['source'], r['t'], r['k']): r for r in json.loads((ROOT / f'results/{f}.json').read_text())['episodes']} for a, f in files.items()}
        keys = sorted(set.intersection(*(set(v) for v in arms.values())))
        groups = {'MAP01-03': [k for k in keys if not arms['A'][k]['cross']], 'MAP04/06': [k for k in keys if arms['A'][k]['cross']]}
        groups['MAP01-03, start under 256'] = [k for k in groups['MAP01-03'] if arms['A'][k]['start_distance'] < 256]
        groups['MAP01-03, start 256 or more'] = [k for k in groups['MAP01-03'] if arms['A'][k]['start_distance'] >= 256]
        out[split] = {}
        for name, ks in groups.items():
            val = lambda a, f: np.array([float(arms[a][k][f]) for k in ks])
            t = {'pairs': len(ks), 'success': {a: round(float(val(a, 'success').mean()), 3) for a in arms},
                 'ever': {a: round(float(val(a, 'ever').mean()), 3) for a in arms}}
            for a, b in DIFFS[split]:
                t[f'success: {a} minus {b}'] = boot(val(a, 'success') - val(b, 'success'))
            for a in arms:
                if a != 'A':
                    t.setdefault('holds a replan, mean', {})[a] = round(float(np.mean([arms[a][k]['holds'] / max(arms[a][k]['replans'], 1) for k in ks])), 3)
                    t.setdefault('plan_ms_median', {})[a] = round(float(np.median(val(a, 'plan_ms_median'))), 1)
            out[split][name] = t
    (ROOT / 'results/j20.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
