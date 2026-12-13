"""J18 (docs/PREREG.md): the map memory without pose labels. Arm D with a graph built from pictures and time only.

    ext/venv/bin/python -m jepa.j18 graph                         # -> results/j18_graph.json (edge counts; false edges, by pose, for analysis)
    ext/venv/bin/python -m jepa.j18 dev --alike 25 [--limit n]    # 60 development pairs with one setting -> ext/runs/j18/dev_25.json
    ext/venv/bin/python -m jepa.j18 freeze                        # -> results/j18_config.json (the setting with the best development success)
    ext/venv/bin/python -m jepa.j18 test                          # 300 MAP01-03 test pairs -> ext/runs/j18/test.json (resumes)
    ext/venv/bin/python -m jepa.j18 summary                       # -> results/j18_test.json, results/j18.json

Arm D (jepa/j3.run_subgoal, frozen settings of results/j4_subgoal_config.json) with a memory that never reads a
recorded position when it decides anything:
  edges      recorded steps as before; "same place" edges join each node to its ten most alike nodes by latent distance,
             kept when the distance is at most the `alike`-th percentile of the distance between recorded steps
             (arm D used the 90th percentile and asked for 24 units and 30 degrees by recorded pose as well; alike is 25, 15 or 10). Length 1 + 8 * distance / limit tics.
  tracking   the nodes "near the last place" are those within RADIUS tics of it along the graph, either way
             (arm D took those within 192 units by recorded pose).
The stored poses are still used to make the pictures (J4 rendered them by warping) and, afterwards, to analyse.
"""
import argparse
import json
import time

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from jepa import j3
from jepa.memory import DEVICE, NEAR_MAX, STRIDE, Memory
from jepa.record import ROOT, wrap

OUT = ROOT / 'ext/runs/j18'
MAPS, ALIKE, RADIUS, DEV_PAIRS = ('MAP01', 'MAP02', 'MAP03'), (25, 15, 10), 32.0, 60


class PictureMemory(Memory):
    alike = 25

    def _graph(self):
        n, dev = self.n, torch.device(DEVICE)
        nxt = np.flatnonzero((self.src[1:] == self.src[:-1]) & (self.ep[1:] == self.ep[:-1]) & (self.t[1:] - self.t[:-1] == STRIDE))
        flat = self.lat.reshape(n, -1)
        sq = torch.cat([(flat[i:i + 4096].float() ** 2).sum(1) for i in range(0, n, 4096)])
        dim = flat.shape[1]
        step = torch.cat([((flat[torch.from_numpy(nxt[i:i + 4096]).to(dev)].float() - flat[torch.from_numpy(nxt[i:i + 4096] + 1).to(dev)].float()) ** 2).mean(1)
                          for i in range(0, len(nxt), 4096)]).cpu().numpy()
        self.step_limit = float(np.percentile(step, self.alike))
        rows, cols, dist = [], [], []
        wide = flat.float().T                                                                # once, not once a block (2.6 GB)
        for i in range(0, n, 512):
            a = flat[i:i + 512].float()
            d = (sq[i:i + 512, None] + sq[None, :] - 2 * a @ wide) / dim                     # [512, n]
            d[torch.arange(len(a)), torch.arange(i, i + len(a))] = float('inf')
            v, j = torch.topk(d, NEAR_MAX, largest=False)
            ok = v <= self.step_limit
            rows.append((torch.arange(i, i + len(a), device=dev)[:, None].expand_as(j))[ok].cpu().numpy())
            cols.append(j[ok].cpu().numpy()); dist.append(v[ok].clamp(min=0).cpu().numpy())
        del wide
        i, j, d = np.concatenate(rows), np.concatenate(cols), np.concatenate(dist)
        r, c = np.concatenate([nxt, i]), np.concatenate([nxt + 1, j])
        length = np.concatenate([np.full(len(nxt), float(STRIDE)), 1 + STRIDE * d / self.step_limit])
        self.graph = csr_matrix((length, (r, c)), shape=(n, n))                              # duplicate (i, j) entries add up; rare and harmless
        self.both = self.graph.maximum(self.graph.T).tocsr()
        pos = np.hypot(*(self.pose[i, :2] - self.pose[j, :2]).T)                             # analysis only
        ang = np.abs(wrap(self.pose[i, 2] - self.pose[j, 2]))
        self.edges = {'recorded': int(len(nxt)), 'alike': int(len(i)), 'alike_per_node': round(len(i) / n, 2),
                      'alike_over_64_units_apart': round(float((pos > 64).mean()), 4) if len(i) else None,
                      'alike_over_256_units_apart': round(float((pos > 256).mean()), 4) if len(i) else None,
                      'alike_within_24_units_and_30_degrees': round(float(((pos <= 24) & (ang <= 30)).mean()), 4) if len(i) else None}

    def around(self, node, radius):
        d = dijkstra(self.both, directed=False, indices=node, limit=radius)
        return np.flatnonzero(np.isfinite(d))


def memory(doom_map, alike):
    cls = type('PictureMemory', (PictureMemory,), {'alike': alike})
    return cls(doom_map)


def settings(alike):
    cfg = dict(json.loads((ROOT / 'results/j4_subgoal_config.json').read_text())['settings'])
    return {**cfg, 'radius': RADIUS, 'alike': alike}


def episodes(pairs, cfg, out, tag):
    models = j3.Models(cfg['cost'], head=True)
    rows = json.loads(out.read_text())['episodes'] if out.exists() else []
    envs, memories, t0 = {}, {}, time.time()
    for i, pair in enumerate(pairs):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], f'j18_{tag}')
        if pair['map'] not in memories:
            memories[pair['map']] = memory(pair['map'], cfg['alike'])
        row = j3.run_subgoal(envs[pair['map']], pair, models, np.random.default_rng([7, pair['t'], pair['k']]), memories[pair['map']], cfg)
        torch.mps.empty_cache()
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row})
        if (i + 1) % 10 == 0 or i + 1 == len(pairs):
            print(f'{tag}: {i + 1}/{len(pairs)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, ever {np.mean([r["ever"] for r in rows]):.3f}, '
                  f'{time.time() - t0:.0f} s', flush=True)
            out.write_text(json.dumps({'arm': 'D with a picture memory', 'settings': cfg, 'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


def graph(a):
    out = {'what': 'J18: edges of the picture memory by setting; the pose columns are analysis, never read by the agent', 'radius_tics': RADIUS, 'maps': {}}
    for m in MAPS:
        out['maps'][m] = {}
        for alike in ALIKE:
            mem = memory(m, alike)
            sizes = [len(mem.around(int(k), RADIUS)) for k in np.random.default_rng(0).choice(mem.n, 200, replace=False)]
            out['maps'][m][str(alike)] = {'nodes': mem.n, **mem.edges, 'nodes_within_radius_median': int(np.median(sizes))}
            print(m, alike, out['maps'][m][str(alike)], flush=True)
            del mem; torch.mps.empty_cache()
    (ROOT / 'results/j18_graph.json').write_text(json.dumps(out, indent=1))


def dev(a):
    out_dir = OUT / 'smoke' if a.limit else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = json.loads((ROOT / 'results/j3_pairs_deva.json').read_text())[:a.limit or DEV_PAIRS]
    episodes(pairs, settings(a.alike), out_dir / f'dev_{a.alike}.json', f'dev_{a.alike}')


def freeze(a):
    score = {str(k): j3.rate(json.loads((OUT / f'dev_{k}.json').read_text())['episodes']) for k in ALIKE}
    best = max(ALIKE, key=lambda k: score[str(k)])                                           # ties go to the first listed
    (ROOT / 'results/j18_config.json').write_text(json.dumps({'what': f'J18: setting chosen on the first {DEV_PAIRS} part-a development pairs, frozen before any test episode',
                                                              'development_success_by_alike': score, 'settings': settings(best)}, indent=1))
    print(score, 'chosen', best)


def test(a):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / 'results/j18_config.json').read_text())['settings']
    pairs = [p for p in json.loads((ROOT / 'results/j3_pairs_test.json').read_text()) if not p['cross']]
    episodes(pairs, cfg, OUT / 'test.json', 'test')


def summary(a):
    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(path.read_text())['episodes']}
    (ROOT / 'results/j18_test.json').write_text((OUT / 'test.json').read_text())
    arms = {'picture': load(OUT / 'test.json'), 'D': load(ROOT / 'results/j3_test_D.json'), 'A': load(ROOT / 'results/j3_test_A.json')}
    out = {'what': 'J18 (docs/PREREG.md): arm D with a memory built from pictures and time only, against the stored arms D and A, 300 MAP01-03 test pairs',
           'settings': json.loads((ROOT / 'results/j18_config.json').read_text()), 'groups': {}}
    for name, keep in (('all', lambda r: True), ('start under 256 units', lambda r: r['start_distance'] < 256), ('start 256 units or more', lambda r: r['start_distance'] >= 256)):
        keys = sorted(k for k in set.intersection(*(set(v) for v in arms.values())) if keep(arms['picture'][k]))
        idx = np.random.default_rng(0).integers(0, len(keys), (10000, len(keys)))
        g = {'pairs': len(keys)}
        for arm, v in arms.items():
            rows = [v[k] for k in keys]
            g[arm] = {'success': j3.rate(rows), 'ever_within': j3.rate(rows, 'ever'), **({'goal_found': j3.rate(rows, 'goal_found')} if arm != 'A' else {})}
        for x, y in (('picture', 'A'), ('picture', 'D')):
            d = np.array([float(arms[x][k]['success']) - float(arms[y][k]['success']) for k in keys])
            g[f'{x} minus {y}'] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
        out['groups'][name] = g
    (ROOT / 'results/j18.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['graph', 'dev', 'freeze', 'test', 'summary'])
    p.add_argument('--alike', type=int, choices=ALIKE)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    {'graph': graph, 'dev': dev, 'freeze': freeze, 'test': test, 'summary': summary}[a.cmd](a)


if __name__ == '__main__':
    main()
