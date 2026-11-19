"""J8, T1 (docs/PREREG.md): is the planner under-searching? Arm A's planner with the published search budget.

    ext/venv/bin/python -m jepa.j8 model --read last        # -> results/j8_t1_model_last.json
    ext/venv/bin/python -m jepa.j8 model --read mean        # -> results/j8_t1_model_mean.json
    ext/venv/bin/python -m jepa.j8 engine                   # -> results/j8_t1_engine_last.json
    ext/venv/bin/python -m jepa.j8 summary                  # -> results/j8_t1.json
    ext/venv/bin/python -m jepa.j8 lewm --run doom_lewm --search small|big    # T4 -> results/j8_t4_<run>_<search>.json
    ext/venv/bin/python -m jepa.j8 summary4                 # -> results/j8_t4.json

The cost of a sequence does not change within one planning call, so each distinct sequence is rolled once.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import coreml_cache
from jepa import j3
from jepa.j2 import export
from jepa.model import Predictor
from jepa.train import CHUNK, CONTEXT, ROLL, TOKENS

ROOT = Path(__file__).resolve().parents[1]
SAMPLES, ITERATIONS, ELITE = 320, 30, 32
BATCH = 64
PER_SOURCE = 10


class StepCosts(torch.nn.Module):
    """RolloutCost with the latent cost of every step: -> [samples, steps]."""

    def __init__(self, predictor, steps):
        super().__init__()
        self.predictor, self.steps = predictor, steps

    def forward(self, z, actions, goal):
        z = z.expand(actions.shape[0], -1, -1, -1)
        out = []
        for s in range(self.steps):
            z = torch.cat([z[:, 1:], self.predictor(z, actions[:, s]).unsqueeze(1)], 1)
            out.append(((z[:, -1] - goal) ** 2).mean((1, 2)))
        return torch.stack(out, 1)


def step_costs_graph():
    ck = torch.load(j3.RUN / 'model_last.pt', map_location='cpu', weights_only=True)
    predictor = Predictor(TOKENS, 384, CONTEXT, CHUNK); predictor.load_state_dict(ck['model'])
    shapes = {'z': (1, CONTEXT, TOKENS, 384), 'actions': (BATCH, ROLL, CHUNK * 8), 'goal': (1, TOKENS, 384)}
    path = export(StepCosts(predictor.eval(), ROLL).eval(), shapes, 'cost', j3.RUN / 'coreml/rollout_steps_fp16.mlpackage', 'fp16')
    return coreml_cache.load(path, 'CPU_AND_GPU')


class BigCem(j3.Cem):
    """j3.Cem with its own budget."""

    def __init__(self, rng, samples=SAMPLES, iterations=ITERATIONS, elite=ELITE):
        super().__init__(rng)
        self.samples, self.iterations, self.elite = samples, iterations, elite

    def plan(self, cost_fn):
        best_cost, P = np.inf, j3.P
        for _ in range(self.iterations):
            seqs = np.stack([self.rng.choice(P, self.samples, p=self.probs[s]) for s in range(ROLL)], 1)
            if self.best is not None:
                seqs[0] = self.best
            costs = np.asarray(cost_fn(seqs), np.float64)
            order = np.argsort(costs)
            if costs[order[0]] < best_cost or self.best is None:
                best_cost, self.best = costs[order[0]], seqs[order[0]].copy()
            freq = np.stack([np.bincount(seqs[order[:self.elite], s], minlength=P) for s in range(ROLL)]) / self.elite
            self.probs = (1 - j3.SMOOTH) * freq + j3.SMOOTH / P
        plan = self.best.copy()
        self.probs = np.concatenate([self.probs[j3.EXECUTE:], np.full((j3.EXECUTE, P), 1.0 / P)])
        self.best = np.concatenate([plan[j3.EXECUTE:], np.zeros(j3.EXECUTE, plan.dtype)])
        return plan


def cached(batch_cost):
    """cost_fn over distinct sequences only; batch_cost takes [n, ROLL] and returns [n]."""
    seen = {}

    def cost_fn(seqs):
        keys = [tuple(int(v) for v in s) for s in seqs]
        new = list(dict.fromkeys(k for k in keys if k not in seen))
        if new:
            for k, c in zip(new, batch_cost(np.asarray(new))):
                seen[k] = float(c)
        return np.asarray([seen[k] for k in keys])
    return cost_fn, seen


def run_model(env, pair, models, graph, rng, read):
    goal = models.encode(j3.setup(env, pair)).astype(np.float32)
    track = j3.Track(env, pair['goal'])
    frames = [env.frame()]
    for _ in range(j3.FILL_TICS):
        env.step(j3.IDLE); frames.append(env.frame())
    cem, plan_ms, rolled, alive = BigCem(rng), [], [], True
    while alive:
        t0 = time.perf_counter()
        z = np.stack([models.encode(frames[-1 - (CONTEXT - 1 - i) * CHUNK])[0] for i in range(CONTEXT)])[None].astype(np.float32)

        def batch_cost(seqs):
            out = []
            for i in range(0, len(seqs), BATCH):
                part = seqs[i:i + BATCH]
                pad = np.concatenate([part, np.repeat(part[-1:], BATCH - len(part), 0)])
                c = graph.predict({'z': z, 'actions': j3.ACTION_TABLE[pad], 'goal': goal})['cost'][:len(part)]
                out.append(c[:, -1] if read == 'last' else c.mean(1))
            return np.concatenate(out)
        cost_fn, seen = cached(batch_cost)
        plan = cem.plan(cost_fn)
        plan_ms.append((time.perf_counter() - t0) * 1e3); rolled.append(len(seen))
        for prim in plan[:j3.EXECUTE]:
            for _ in range(CHUNK):
                alive = track.step(j3.buttons(prim))
                if not alive:
                    break
                frames.append(env.frame())
            if not alive:
                break
    return {**track.result(), 'plan_ms_median': float(np.median(plan_ms)), 'distinct_sequences_median': float(np.median(rolled))}


def run_engine(env, pair, models, rng, iterations):
    goal = models.encode(j3.setup(env, pair))
    track, cem, rolled, alive = j3.Track(env, pair['goal']), BigCem(rng, iterations=iterations), [], True

    def batch_cost(seqs):
        out = []
        for seq in seqs:
            env.restore()
            for prim in seq:
                env.game.make_action(j3.buttons(prim), CHUNK)
            out.append(float('inf') if env.finished() else float(((models.encode(env.frame()) - goal) ** 2).mean()))
        return out
    while alive:
        env.save()
        cost_fn, seen = cached(batch_cost)
        plan = cem.plan(cost_fn)
        rolled.append(len(seen))
        env.restore()
        alive = track.step(j3.IDLE, 2)
        for prim in plan[:j3.EXECUTE]:
            if not alive:
                break
            alive = track.step(j3.buttons(prim), CHUNK)
    return {**track.result(), 'distinct_sequences_median': float(np.median(rolled))}


class Lewm:
    """The trained LeWM exported by jepa/j8_export.py: one 192-number latent a frame, history of 3 frames.
    Runs on the CPU: the traced graph holds CPU constants and the model is small."""
    HISTORY = 3

    def __init__(self, run):
        folder = j3.RUN.parent / 'j8/export' / run
        self.encoder = torch.jit.load(str(folder / 'encoder.pt'), map_location='cpu').eval()
        self.rollout = torch.jit.load(str(folder / 'rollout.pt'), map_location='cpu').eval()
        stats = np.load(folder / 'action_stats.npz')
        assert stats['mean'].shape == stats['std'].shape == (1, 8)
        self.table = np.stack([np.tile((j3.encoded(i) - stats['mean'][0]) / stats['std'][0], CHUNK) for i in range(j3.P)]).astype(np.float32)
        self.idle = np.tile((np.zeros(8, np.float32) - stats['mean'][0]) / stats['std'][0], CHUNK).astype(np.float32)

    @torch.no_grad()
    def encode(self, frames):
        return self.encoder(torch.from_numpy(np.ascontiguousarray(frames)))

    @torch.no_grad()
    def cost(self, z, past, seqs, goal):
        out = []
        for i in range(0, len(seqs), BATCH):
            part = seqs[i:i + BATCH]
            pad = np.concatenate([part, np.repeat(part[-1:], BATCH - len(part), 0)])
            out.append(self.rollout(z, past, torch.from_numpy(self.table[pad]), goal)[:len(part)].cpu().numpy())
        return np.concatenate(out)


def run_lewm(env, pair, model, rng, big):
    goal = model.encode(j3.setup(env, pair)[None])
    track = j3.Track(env, pair['goal'])
    frames, chunks = [env.frame()], []                       # chunks[i]: the action chunk executed after frame 4 i
    for _ in range(j3.FILL_TICS):
        env.step(j3.IDLE); frames.append(env.frame())
    chunks += [model.idle] * (j3.FILL_TICS // CHUNK)
    cem = BigCem(rng) if big else j3.Cem(rng)
    plan_ms, rolled, alive = [], [], True
    while alive:
        t0 = time.perf_counter()
        z = model.encode(np.stack([frames[-1 - (model.HISTORY - 1 - i) * CHUNK] for i in range(model.HISTORY)]))[None]
        past = torch.from_numpy(np.stack(chunks[-(model.HISTORY - 1):])[None])
        cost_fn, seen = cached(lambda seqs: model.cost(z, past, seqs, goal))
        plan = cem.plan(cost_fn)
        plan_ms.append((time.perf_counter() - t0) * 1e3); rolled.append(len(seen))
        for prim in plan[:j3.EXECUTE]:
            for _ in range(CHUNK):
                alive = track.step(j3.buttons(prim))
                if not alive:
                    break
                frames.append(env.frame())
            if not alive:
                break
            chunks.append(model.table[prim])
    return {**track.result(), 'plan_ms_median': float(np.median(plan_ms)), 'distinct_sequences_median': float(np.median(rolled))}


def run4(a):
    pairs = first(json.loads((ROOT / 'results/j3_pairs_deva.json').read_text()), PER_SOURCE)
    pairs = pairs[:a.limit] if a.limit else pairs
    tag = a.tag or f'{a.run}_{a.search}'
    out_path, model, rows, envs, t0 = ROOT / f'results/j8_t4_{tag}.json', Lewm(a.run), [], {}, time.time()
    for i, pair in enumerate(pairs):
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], f'j8_{tag}')
        rng, t1 = np.random.default_rng([7, pair['t'], pair['k']]), time.time()
        row = run_lewm(envs[pair['map']], pair, model, rng, a.search == 'big')
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row, 'seconds': round(time.time() - t1, 1)})
        if (i + 1) % 5 == 0 or i + 1 == len(pairs):
            print(f'{tag}: {i + 1}/{len(pairs)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, '
                  f'ever {np.mean([r["ever"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
            out_path.write_text(json.dumps({'what': 'J8 T4', 'config': {'run': a.run, 'search': a.search}, 'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


def summary4():
    rng, out = np.random.default_rng(0), {'what': 'J8 T4 (docs/PREREG.md): this repo\'s planner on the trained LeWM, beside arm A on the same 60 pairs', 'runs': {}, 'paired': {}}

    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(path.read_text())['episodes']}
    base = load(ROOT / 'results/j3_deva_A.json')
    for path in sorted((ROOT / 'results').glob('j8_t4_doom_*.json')):
        tag, big = path.stem[6:], load(path)
        keys = [k for k in big if k in base]
        b, s = np.array([big[k]['success'] for k in keys], float), np.array([base[k]['success'] for k in keys], float)
        d = (b - s)[rng.integers(0, len(keys), (10000, len(keys)))].mean(1)
        bands = {n: round(float(np.mean([big[k]['success'] for k in keys if lo <= big[k]['start_distance'] < hi] or [np.nan])), 3)
                 for n, lo, hi in (('under_256', 0, 256), ('256_to_512', 256, 512), ('over_512', 512, 1e9))}
        out['runs'][tag] = {'episodes': len(keys), 'success': round(float(b.mean()), 3), 'ever_within': round(float(np.mean([big[k]['ever'] for k in keys])), 3), **bands,
                            'arm_A_success': round(float(s.mean()), 3), 'plan_ms_median': float(np.median([big[k]['plan_ms_median'] for k in keys]))}
        out['paired'][f'{tag} minus arm A'] = {'difference': round(float((b - s).mean()), 3), 'interval': [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]}
    (ROOT / 'results/j8_t4.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def first(pairs, n):
    count, keep = {}, []
    for p in pairs:
        count[p['source']] = count.get(p['source'], 0) + 1
        if count[p['source']] <= n:
            keep.append(p)
    return keep


def run(a):
    engine = a.cmd == 'engine'
    pairs = first(json.loads((ROOT / f'results/j3_pairs_{"test" if engine else "deva"}.json').read_text()), PER_SOURCE)
    if engine:
        pairs = [p for p in pairs if not p['cross']]
    pairs = pairs[:a.limit] if a.limit else pairs
    tag = a.tag or (f'engine_last' if engine else f'model_{a.read}')
    out_path = ROOT / f'results/j8_t1_{tag}.json'
    models = j3.Models('oracle_latent')
    graph = None if engine else step_costs_graph()
    rows, envs, t0 = [], {}, time.time()
    if a.resume and out_path.exists():
        rows = json.loads(out_path.read_text())['episodes']
    for i, pair in enumerate(pairs):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], f'j8_{tag}')
        rng, t1 = np.random.default_rng([7, pair['t'], pair['k']]), time.time()
        row = run_engine(envs[pair['map']], pair, models, rng, a.iterations) if engine else run_model(envs[pair['map']], pair, models, graph, rng, a.read)
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row, 'seconds': round(time.time() - t1, 1)})
        if (i + 1) % 5 == 0 or i + 1 == len(pairs):
            print(f'{tag}: {i + 1}/{len(pairs)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, '
                  f'ever {np.mean([r["ever"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
            out_path.write_text(json.dumps({'what': 'J8 T1', 'config': {'samples': SAMPLES, 'iterations': a.iterations, 'elite': ELITE, 'read': 'last' if engine else a.read},
                                            'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


def summary():
    rng, out = np.random.default_rng(0), {'what': 'J8 T1 (docs/PREREG.md): the 320-sample search beside the 64 x 3 search on the same pairs', 'runs': {}, 'paired': {}}

    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads((ROOT / path).read_text())['episodes']}
    small = {'model': load('results/j3_deva_A.json'), 'engine': load('results/j3_test_oracle_latent.json')}
    for tag in ('model_last', 'model_mean', 'engine_last'):
        path = ROOT / f'results/j8_t1_{tag}.json'
        if not path.exists():
            continue
        big, base = load(f'results/j8_t1_{tag}.json'), small[tag.split('_')[0]]
        keys = [k for k in big if k in base]
        b, s = np.array([big[k]['success'] for k in keys], float), np.array([base[k]['success'] for k in keys], float)
        idx = rng.integers(0, len(keys), (10000, len(keys)))
        d = (b - s)[idx].mean(1)
        out['runs'][tag] = {'episodes': len(keys), 'success': round(float(b.mean()), 3), 'ever_within': round(float(np.mean([big[k]['ever'] for k in keys])), 3),
                            'small_search_success': round(float(s.mean()), 3), 'small_search_ever_within': round(float(np.mean([base[k]['ever'] for k in keys])), 3),
                            'distinct_sequences_median': float(np.median([big[k]['distinct_sequences_median'] for k in keys]))}
        out['paired'][f'{tag} minus small search'] = {'difference': round(float((b - s).mean()), 3), 'interval': [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]}
    (ROOT / 'results/j8_t1.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['model', 'engine', 'summary', 'lewm', 'summary4'])
    p.add_argument('--run', default='doom_lewm')
    p.add_argument('--search', choices=['small', 'big'], default='small')
    p.add_argument('--read', choices=['last', 'mean'], default='last')
    p.add_argument('--iterations', type=int, default=ITERATIONS)
    p.add_argument('--limit', type=int)
    p.add_argument('--tag')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    {'summary': summary, 'summary4': summary4}[a.cmd]() if a.cmd.startswith('summary') else (run4(a) if a.cmd == 'lewm' else run(a))


if __name__ == '__main__':
    main()
