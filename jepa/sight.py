"""Was the goal in line of sight of the start? A reading added after the project closed, from the maps' geometry.

    ext/venv/bin/python -m jepa.sight            # -> results/j3_sight.json

Each J3 episode resets the level and warps to the start (j3.setup), so doors stand as at the level's start.
The sight line runs from the start's eye to the goal's eye (41 units above each floor). It is blocked by
  a wall         a one-sided line it crosses,
  a closed door  a two-sided line whose two sectors leave no opening (ceiling at or under floor),
  a ledge        a two-sided line whose opening the sight line passes over or under.
Not modelled: things standing in the way, the 90-degree field of view (reported separately as `facing`), and
anything that moves after the start. Sector lookup is by point-in-polygon; a pair whose start or goal falls in no
sector is counted as unknown.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .record import inside, make_game

ROOT = Path(__file__).resolve().parents[1]
EYE = 41.0


def geometry(doom_map):
    game = make_game(doom_map, 1, sectors=True, extra_args=('-nomonsters',))
    game.new_episode()
    sectors = game.get_state().sectors
    out, sides = [], defaultdict(list)
    for i, s in enumerate(sectors):
        out.append({'floor': s.floor_height, 'ceil': s.ceiling_height, 'lines': list(s.lines)})
        for ln in s.lines:
            a, b = (round(ln.x1), round(ln.y1)), (round(ln.x2), round(ln.y2))
            sides[(min(a, b), max(a, b))].append(i)
    game.close()
    return out, sides


def sector_of(sectors, x, y):
    hits = [s for s in sectors if s['lines'] and inside(x, y, s['lines'])]
    return min(hits, key=lambda s: s['ceil'] - s['floor']) if len(hits) > 1 else (hits[0] if hits else None)


def crossing(p, q, a, b):
    """Fraction along p->q where it crosses segment a-b, or None."""
    r, s = (q[0] - p[0], q[1] - p[1]), (b[0] - a[0], b[1] - a[1])
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return None
    t = ((a[0] - p[0]) * s[1] - (a[1] - p[1]) * s[0]) / den
    u = ((a[0] - p[0]) * r[1] - (a[1] - p[1]) * r[0]) / den
    return t if 0 < t < 1 and 0 <= u <= 1 else None


def sight(sectors, sides, start, goal):
    s0, s1 = sector_of(sectors, *start[:2]), sector_of(sectors, *goal[:2])
    if s0 is None or s1 is None:
        return 'unknown'
    z0, z1 = s0['floor'] + EYE, s1['floor'] + EYE
    found = set()
    for (a, b), owners in sides.items():
        t = crossing(start, goal, a, b)
        if t is None:
            continue
        if len(owners) == 1:
            found.add('wall')
            continue
        lo, hi = max(sectors[i]['floor'] for i in owners), min(sectors[i]['ceil'] for i in owners)
        if hi <= lo:
            found.add('door')
        elif not lo < z0 + t * (z1 - z0) < hi:
            found.add('ledge')
    return next((k for k in ('wall', 'door', 'ledge') if k in found), 'clear')


def main():
    geo, out = {}, {'what': 'line of sight from start to goal for the J3 pairs (jepa/sight.py); added after the project closed', 'splits': {}}
    for split, arm in (('test', 'j3_test_A'), ('deva', 'j3_deva_A')):
        pairs = json.loads((ROOT / f'results/j3_pairs_{split}.json').read_text())
        runs = {(e['source'], e['t'], e['k']): e for e in json.loads((ROOT / f'results/{arm}.json').read_text())['episodes']}
        rows = []
        for p in pairs:
            if p['map'] not in geo:
                geo[p['map']] = geometry(p['map'])
            kind = sight(*geo[p['map']], p['start'], p['goal'])
            bearing = np.degrees(np.arctan2(p['goal'][1] - p['start'][1], p['goal'][0] - p['start'][0]))
            facing = bool(abs((bearing - p['start'][2] + 180) % 360 - 180) <= 45)
            e = runs.get((p['source'], p['t'], p['k']))
            rows.append({'source': p['source'], 'cross': p['cross'], 't': p['t'], 'k': p['k'], 'distance': p['start_distance'], 'sight': kind,
                         'facing': facing, 'success': None if e is None else e['success']})

        def table(sel):
            res = {}
            for kind in ('clear', 'wall', 'door', 'ledge', 'unknown'):
                r = [x for x in sel if x['sight'] == kind]
                ran = [x for x in r if x['success'] is not None]
                res[kind] = {'pairs': len(r), 'share': round(len(r) / max(len(sel), 1), 3), 'median_distance': round(float(np.median([x['distance'] for x in r])), 0) if r else None,
                             'ran': len(ran), 'success': round(float(np.mean([x['success'] for x in ran])), 3) if ran else None}
            return res
        main_pairs = [x for x in rows if not x['cross']]
        out['splits'][split] = {'pairs_trained_maps': len(main_pairs), 'by_sight': table(main_pairs),
                                'clear_and_facing': table([x for x in main_pairs if x['facing']])['clear'],
                                'by_sight_under_256': table([x for x in main_pairs if x['distance'] < 256]),
                                'by_sight_256_and_over': table([x for x in main_pairs if x['distance'] >= 256]),
                                'other_maps': table([x for x in rows if x['cross']]), 'rows': rows}
    (ROOT / 'results/j3_sight.json').write_text(json.dumps(out, indent=1))
    for split, d in out['splits'].items():
        print(split, json.dumps({k: v for k, v in d.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    main()
