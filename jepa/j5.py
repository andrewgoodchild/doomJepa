"""J5: a hierarchy (docs/PREREG.md).

    ext/venv/bin/python -m jepa.j5 ceiling --cost B --read min --steps 8 --tag B_min_8      # gate 1, one setting
    ext/venv/bin/python -m jepa.j5 gate1                                                    # -> results/j5_gate1.json

Gate 1 uses the engine as the model of both levels: sequences of 16-tic macro steps are rolled from a save state.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from jepa.j3 import IDLE, N, RUN, Env, Models, Track, pose_distance, setup
from jepa.model import load_dinov2
from jepa.train import CHUNK, CONTEXT, TOKENS

ROOT = Path(__file__).resolve().parents[1]
MACRO_TICS = 16
TURNS = [0.0, -22.5, 22.5, -45.0, 45.0, -90.0, 90.0]          # degrees over one macro step; positive is to the left
MOVES = [('forward', 1, 0, 0, 0, 0), ('idle', 0, 0, 0, 0, 0), ('back', 0, 1, 0, 0, 0), ('strafe_left', 0, 0, 1, 0, 0),
         ('strafe_right', 0, 0, 0, 1, 0), ('forward_use', 1, 0, 0, 0, 1)]
STAY = (0, 1)                                                  # no turn, idle
DEVICE = 'mps'


class Batch:
    """The encoder and the heads in torch on the GPU, for scoring many real frames at once."""

    def __init__(self, models):
        self.enc = load_dinov2(pool=2).to(DEVICE)
        self.mean, self.std = torch.from_numpy(models.mean).to(DEVICE), torch.from_numpy(models.std).to(DEVICE)
        self.heads = {'B': models.head.to(DEVICE), 'arrive': models.arrive.to(DEVICE)}

    @torch.no_grad()
    def encode(self, frames):
        """frames [n, 96, 128, 3] uint8 -> normalised latents [n, 48, 384] on the GPU"""
        out = []
        for j in range(0, len(frames), 256):
            x = torch.from_numpy(np.ascontiguousarray(frames[j:j + 256])).to(DEVICE).permute(0, 3, 1, 2).float() / 255
            out.append((self.enc(x) - self.mean) / self.std)
        return torch.cat(out)

    @torch.no_grad()
    def cost(self, kind, z, goal):
        if kind == 'A':
            return ((z - goal) ** 2).mean((1, 2)).cpu().numpy()
        return torch.cat([self.heads[kind](z[j:j + 256], goal.expand(len(z[j:j + 256]), -1, -1)) for j in range(0, len(z), 256)]).cpu().numpy()


def macro_buttons(turn, move):
    _, f, b, l, r, use = MOVES[move]
    out = [0] * N
    out[0], out[1], out[2], out[3], out[6] = f, b, l, r, use
    out[4] = -TURNS[turn] / MACRO_TICS                         # the turn button is positive to the right
    return out


def macro_table(chunk):
    """[turns, moves, chunk*8]: the recorder's 8-channel action for one predictor step (chunk tics) of each macro action."""
    def one(turn, move):
        _, f, b, l, r, use = MOVES[move]
        return np.tile(np.array([f, b, l, r, 0, use, TURNS[turn] / MACRO_TICS / 10.0, 0], np.float32), chunk)
    return np.stack([np.stack([one(t, m) for m in range(len(MOVES))]) for t in range(len(TURNS))])


class MacroRollout(torch.nn.Module):
    """Gate 2 as one graph: the predictor rolled over macro steps, the cost head read at the end of each."""

    def __init__(self, predictor, head, steps, per_macro):
        super().__init__()
        self.predictor, self.head, self.steps, self.per_macro = predictor, head, steps, per_macro

    def forward(self, z, actions, goal):
        z = z.expand(actions.shape[0], -1, -1, -1)
        goal = goal.expand(actions.shape[0], -1, -1)
        out = []
        for s in range(self.steps):
            for _ in range(self.per_macro):
                z = torch.cat([z[:, 1:], self.predictor(z, actions[:, s]).unsqueeze(1)], 1)
            out.append(self.head(z[:, -1], goal))
        return torch.stack(out, 1)                              # [samples, steps]


def macro_rollout(steps, samples, run=RUN):
    """(the torch module, the fp16 Core ML graph on the GPU, the predictor's step in tics). Head B is pred2's."""
    import coreml_cache
    from jepa.j2 import export
    from jepa.j3 import head_rollout_module
    from jepa.model import Predictor
    base = torch.load(RUN / 'model_last.pt', map_location='cpu', weights_only=True)
    ck = torch.load(run / 'model_last.pt', map_location='cpu', weights_only=True)
    assert torch.allclose(ck['mean'], base['mean']) and torch.allclose(ck['std'], base['std']), 'latent statistics differ from pred2'
    chunk = ck['config']['chunk']
    predictor = Predictor(TOKENS, 384, CONTEXT, chunk); predictor.load_state_dict(ck['model'])
    module = MacroRollout(predictor.eval(), head_rollout_module(base, 'B').head, steps, MACRO_TICS // chunk).eval()
    shapes = {'z': (1, CONTEXT, TOKENS, 384), 'actions': (samples, steps, chunk * 8), 'goal': (1, TOKENS, 384)}
    (run / 'coreml').mkdir(exist_ok=True)
    path = export(module, shapes, 'cost', run / 'coreml' / f'macro_rollout_B_{steps}x{samples}_step{ck["step"]}_fp16.mlpackage', 'fp16')
    return module, coreml_cache.load(path, 'CPU_AND_GPU'), chunk


class MacroCem:
    """Cross-entropy search over sequences of (turn, move); the two are sampled independently at every step."""

    def __init__(self, rng, steps, samples, iterations, smooth=0.1):
        self.rng, self.steps, self.samples, self.iterations, self.smooth = rng, steps, samples, iterations, smooth
        self.elite = max(4, samples // 8)
        self.pt = np.full((steps, len(TURNS)), 1.0 / len(TURNS))
        self.pm = np.full((steps, len(MOVES)), 1.0 / len(MOVES))
        self.best = None

    def plan(self, cost_fn):
        best_cost = np.inf
        for _ in range(self.iterations):
            seqs = np.stack([np.stack([self.rng.choice(len(TURNS), self.samples, p=self.pt[s]),
                                       self.rng.choice(len(MOVES), self.samples, p=self.pm[s])], 1) for s in range(self.steps)], 1)   # [S, steps, 2]
            seqs[0] = STAY                                     # standing still is always a candidate
            if self.best is not None:
                seqs[1] = self.best
            costs = np.asarray(cost_fn(seqs), np.float64)
            order = np.argsort(costs, kind='stable')
            if costs[order[0]] < best_cost or self.best is None:
                best_cost, self.best = costs[order[0]], seqs[order[0]].copy()
            top = seqs[order[:self.elite]]
            for s in range(self.steps):
                self.pt[s] = (1 - self.smooth) * np.bincount(top[:, s, 0], minlength=len(TURNS)) / self.elite + self.smooth / len(TURNS)
                self.pm[s] = (1 - self.smooth) * np.bincount(top[:, s, 1], minlength=len(MOVES)) / self.elite + self.smooth / len(MOVES)
        plan = self.best.copy()
        self.pt = np.concatenate([self.pt[1:], np.full((1, len(TURNS)), 1.0 / len(TURNS))])
        self.pm = np.concatenate([self.pm[1:], np.full((1, len(MOVES)), 1.0 / len(MOVES))])
        self.best = np.concatenate([plan[1:], np.array([STAY])])
        return plan, best_cost


def run_ceiling(env, pair, models, rng, cfg):
    """The engine as the model. Each sequence is scored at every macro step; `read` takes the last, the lowest or the mean."""
    goal_frame = setup(env, pair)
    goal = models.encode(goal_frame[None]) if cfg['cost'] != 'pose' else None
    track = Track(env, pair['goal'])
    cem = MacroCem(rng, cfg['steps'], cfg['samples'], cfg['iterations'])
    rolled = 0

    def cost_fn(seqs):
        nonlocal rolled
        per_step = np.full((len(seqs), cfg['steps']), np.inf)
        lat, where, seen = [], [], {}
        for i, seq in enumerate(seqs):
            key = seq.tobytes()
            if key in seen:
                per_step[i] = per_step[seen[key]]
                continue
            seen[key] = i
            env.restore()
            for s, (turn, move) in enumerate(seq):
                env.game.make_action(macro_buttons(turn, move), MACRO_TICS)
                rolled += MACRO_TICS
                if env.finished():                              # the sequence leaves the level: this step and the rest stay infinite
                    break
                if cfg['read'] == 'last' and s < cfg['steps'] - 1:
                    continue
                if cfg['cost'] == 'pose':
                    per_step[i, s] = pose_distance(env.pose(), pair['goal'])
                else:
                    lat.append(env.frame()); where.append((i, s))
        if lat:
            for (i, s), v in zip(where, models.cost(cfg['cost'], models.encode(np.stack(lat)), goal)):
                per_step[i, s] = v
        for i, seq in enumerate(seqs):                          # copies of a repeated sequence, filled after scoring
            per_step[i] = per_step[seen[seq.tobytes()]]
        if cfg['read'] == 'mean':                               # a sequence that leaves the level is infinite at any reading
            return per_step.mean(1)
        return per_step[:, -1] if cfg['read'] == 'last' else np.where(np.isinf(per_step[:, -1]), np.inf, per_step.min(1))

    alive, plans, t0 = True, 0, time.time()
    while alive:
        env.save()
        plan, _ = cem.plan(cost_fn)
        plans += 1
        env.restore()
        alive = track.step(IDLE, 2)                            # the two idle tics every restore costs, counted in the episode
        if alive:
            alive = track.step(macro_buttons(*plan[0]), MACRO_TICS)
    return {**track.result(), 'plans': plans, 'tics_rolled': rolled, 'seconds': round(time.time() - t0, 1)}


def run_model(env, pair, models, rng, cfg):
    """Gate 2: the learned predictor as the model. A macro step is MACRO_TICS / CHUNK predictor steps."""
    goal_frame = setup(env, pair)
    goal = models.encode(goal_frame[None])
    track = Track(env, pair['goal'])
    frames = [env.frame()]
    chunk, fill = cfg['chunk'], (CONTEXT - 1) * cfg['chunk']
    table = macro_table(chunk)
    for _ in range(fill):                                      # idle tics to fill the context, not counted, as J3
        env.step(IDLE); frames.append(env.frame())
    cem = MacroCem(rng, cfg['steps'], cfg['samples'], cfg['iterations'])
    z0, goal_np = None, goal.cpu().numpy().astype(np.float32)

    def cost_fn(seqs):
        per = cfg['graph'].predict({'z': z0, 'actions': table[seqs[..., 0], seqs[..., 1]], 'goal': goal_np})['cost']
        return {'mean': per.mean(1), 'min': per.min(1), 'last': per[:, -1]}[cfg['read']]

    alive, plans, plan_ms, t0 = True, 0, [], time.time()
    while alive:
        t1 = time.perf_counter()
        z0 = models.encode(np.stack([frames[-1 - (CONTEXT - 1 - i) * chunk] for i in range(CONTEXT)]))[None].cpu().numpy().astype(np.float32)
        plan, _ = cem.plan(cost_fn)
        plan_ms.append((time.perf_counter() - t1) * 1e3)
        plans += 1
        b = macro_buttons(*plan[0])
        for _ in range(MACRO_TICS):
            alive = track.step(b)
            if not alive:
                break
            frames.append(env.frame())
        frames = frames[-(fill + 1):]
    return {**track.result(), 'plans': plans, 'plan_ms_median': round(float(np.median(plan_ms)), 1), 'seconds': round(time.time() - t0, 1)}


def run_handoff(env, pair, models, rng, cfg):
    """J7: the top level plans macro steps and hands the low level a subgoal latent `k` macro steps ahead; the low
    level is arm B's planner (pred2 and head B over 16 tics) aimed at the subgoal, replanned every 8 tics."""
    from jepa import j3
    goal_frame = setup(env, pair)
    goal = models.encode(goal_frame[None])
    track = Track(env, pair['goal'])
    engine = cfg['top'] == 'engine'
    spacing = j3.CHUNK if engine else cfg['chunk']
    fill = (CONTEXT - 1) * max(spacing, j3.CHUNK)
    frames = [env.frame()]
    for _ in range(fill):                                      # idle tics to fill the context, not counted, as J3
        env.step(IDLE); frames.append(env.frame())
    top, low = MacroCem(rng, cfg['steps'], cfg['samples'], cfg['iterations']), j3.Cem(rng)
    goal_np = goal.cpu().numpy().astype(np.float32)
    table = None if engine else macro_table(cfg['chunk'])

    def context(step):
        return models.encode(np.stack([frames[-1 - (CONTEXT - 1 - i) * step] for i in range(CONTEXT)]))[None]

    def engine_cost(seqs):                                     # head B on the engine's frames, mean over the steps
        per_step, lat, where, seen = np.full((len(seqs), cfg['steps']), np.inf), [], [], {}
        for i, seq in enumerate(seqs):
            key = seq.tobytes()
            if key in seen:
                continue
            seen[key] = i
            env.restore()
            for s, (turn, move) in enumerate(seq):
                env.game.make_action(macro_buttons(turn, move), MACRO_TICS)
                if env.finished():
                    break
                lat.append(env.frame()); where.append((i, s))
        if lat:
            for (i, s), v in zip(where, models.cost('B', models.encode(np.stack(lat)), goal)):
                per_step[i, s] = v
        for i, seq in enumerate(seqs):
            per_step[i] = per_step[seen[seq.tobytes()]]
        return per_step.mean(1)

    def step_tics(b, n):
        alive = True
        for _ in range(n):
            alive = track.step(b)
            if not alive:
                break
            frames.append(env.frame())
        return alive

    alive, plans, t0 = True, 0, time.time()
    while alive:
        sub = goal
        if engine:
            env.save()
            plan, _ = top.plan(engine_cost)
            env.restore()
            for s in range(cfg['k']):
                env.game.make_action(macro_buttons(*plan[s]), MACRO_TICS)
                if env.finished():
                    break
            if not env.finished():
                sub = models.encode(env.frame()[None])
            env.restore()
            alive = step_tics(IDLE, 2)                         # the two idle tics every restore costs, counted
        else:
            z0 = context(cfg['chunk'])
            z0_np = z0.cpu().numpy().astype(np.float32)
            plan, _ = top.plan(lambda seqs: cfg['graph'].predict({'z': z0_np, 'actions': table[seqs[..., 0], seqs[..., 1]], 'goal': goal_np})['cost'].mean(1))
            with torch.no_grad():                              # the top model's own prediction k macro steps along its plan
                z = z0.cpu()
                for s in range(cfg['k']):
                    for _ in range(MACRO_TICS // cfg['chunk']):
                        z = torch.cat([z[:, 1:], cfg['module'].predictor(z, torch.from_numpy(table[plan[s][0], plan[s][1]])[None]).unsqueeze(1)], 1)
                sub = z[:, -1]
        plans += 1
        sub_np = sub.cpu().numpy().astype(np.float32)
        for _ in range(MACRO_TICS // (j3.EXECUTE * j3.CHUNK)):
            if not alive:
                break
            z = context(j3.CHUNK).cpu().numpy().astype(np.float32)
            p = low.plan(lambda seqs: cfg['low'].predict({'z': z, 'actions': j3.ACTION_TABLE[seqs], 'goal': sub_np})['cost'])
            for prim in p[:j3.EXECUTE]:
                alive = alive and step_tics(j3.buttons(prim), j3.CHUNK)
        frames = frames[-(fill + 1):]
    return {**track.result(), 'plans': plans, 'seconds': round(time.time() - t0, 1)}


def subset(pairs, per_source):
    count, keep = {}, []
    for p in pairs:
        count[p['source']] = count.get(p['source'], 0) + 1
        if count[p['source']] <= per_source:
            keep.append(p)
    return keep


def ceiling(a):
    cfg = {'cost': a.cost, 'read': a.read, 'steps': a.steps, 'samples': a.samples, 'iterations': a.iterations}
    pairs = subset(json.loads((ROOT / 'results/j3_pairs_deva.json').read_text()), a.per_source)[:a.limit]
    models = Batch(Models('oracle_latent', head=True)) if a.cost != 'pose' else None
    runner, kind = {'model': (run_model, 'model'), 'handoff': (run_handoff, 'handoff')}.get(a.cmd, (run_ceiling, 'ceiling'))
    out_path = ROOT / f'results/j5_{kind}_{a.tag}.json'
    rows = json.loads(out_path.read_text())['episodes'] if a.resume and out_path.exists() else []
    saved = dict(cfg)
    if a.cmd == 'handoff':
        from jepa import j3
        cfg.update(top=a.top, k=a.k, low=j3.Models('B').rollout)
        saved.update(top=a.top, k=a.k)
        if a.top != 'engine':
            cfg['module'], cfg['graph'], cfg['chunk'] = macro_rollout(a.steps, a.samples, ROOT / 'ext/runs' / a.top)
            saved['chunk'] = cfg['chunk']
    if a.cmd == 'model':
        assert a.cost == 'B', 'the exported graph carries head B'
        _, cfg['graph'], cfg['chunk'] = macro_rollout(a.steps, a.samples, a.run)
        saved['run'], saved['chunk'] = a.run.name, cfg['chunk']
    envs, t0 = {}, time.time()
    for i, pair in enumerate(pairs):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = Env(pair['map'], f'j5_{a.tag}')
        row = runner(envs[pair['map']], pair, models, np.random.default_rng([11, pair['t'], pair['k']]), cfg)
        rows.append({**{k: pair[k] for k in ('source', 't', 'k', 'start_distance')}, **row})
        torch.mps.empty_cache()
        if (i + 1) % 5 == 0 or i + 1 == len(pairs):
            print(f'{a.tag}: {i + 1}/{len(pairs)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, '
                  f'ever {np.mean([r["ever"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
            out_path.write_text(json.dumps({'config': saved, 'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


def gate(kind='ceiling', name='j5_gate1', only=None):
    """Every ceiling run beside arms A and D on the same pairs."""
    def bands(rows):
        cut = lambda lo, hi: [r['success'] for r in rows if lo <= r['start_distance'] < hi]
        f = lambda v: round(float(np.mean(v)), 3) if v else None
        return {'episodes': len(rows), 'success': f([r['success'] for r in rows]), 'ever_within': f([r['ever'] for r in rows]),
                'under_256': f(cut(0, 256)), '256_to_512': f(cut(256, 512)), 'over_512': f(cut(512, 1e9)),
                'left_level': int(sum(r.get('left_level', False) for r in rows))}
    out = {'what': f'J5 {name[3:]} (docs/PREREG.md): the {"engine" if kind == "ceiling" else "learned predictor"} as the model, development pairs of part a', 'runs': {}}
    keys = None
    for path in sorted((ROOT / 'results').glob(f'j5_{kind}_*.json')):
        d = json.loads(path.read_text())
        if only is not None and d['config'].get('run', 'pred2') != only:
            continue
        keys = keys or {(r['source'], r['t']) for r in d['episodes']}
        out['runs'][path.stem[len(f'j5_{kind}_'):]] = {**d['config'], **bands(d['episodes']),
                                                       'seconds_an_episode': round(float(np.mean([r['seconds'] for r in d['episodes']])), 1)}
    for arm, file in (('A', 'j3_deva_A.json'), ('D', 'j3_deva_D_B_24_h8.json')):
        rows = [r for r in json.loads((ROOT / 'results' / file).read_text())['episodes'] if (r['source'], r['t']) in keys]
        out['runs'][f'arm_{arm}_same_pairs'] = bands(rows)
    (ROOT / f'results/{name}.json').write_text(json.dumps(out, indent=1))
    for k, v in out['runs'].items():
        print(k, json.dumps(v))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for cmd in ('ceiling', 'model', 'handoff'):
        c = sub.add_parser(cmd)
        add_args(c)
    sub.add_parser('gate1'); sub.add_parser('gate2'); sub.add_parser('gate3'); sub.add_parser('handoffs'); sub.add_parser('top2')
    a = p.parse_args()
    if a.cmd in ('ceiling', 'model', 'handoff'):
        ceiling(a)
    elif a.cmd == 'handoffs':
        gate('handoff', 'j7_handoff')
    elif a.cmd == 'top2':
        gate('model', 'j7_top2', 'top2')
    else:
        gate() if a.cmd == 'gate1' else gate('model', 'j5_gate2', 'pred2') if a.cmd == 'gate2' else gate('model', 'j5_gate3', 'top1')


def add_args(c):
    c.add_argument('--cost', choices=['A', 'B', 'arrive', 'pose'], required=True)
    c.add_argument('--read', choices=['last', 'min', 'mean'], default='mean')
    c.add_argument('--steps', type=int, default=8)
    c.add_argument('--samples', type=int, default=64)
    c.add_argument('--iterations', type=int, default=3)
    c.add_argument('--per-source', type=int, default=10)
    c.add_argument('--limit', type=int, default=None)
    c.add_argument('--tag', required=True)
    c.add_argument('--resume', action='store_true')
    c.add_argument('--run', type=Path, default=RUN, help='model: the predictor run (default pred2)')
    c.add_argument('--top', default='engine', help='handoff: engine, or the name of a predictor run under ext/runs')
    c.add_argument('--k', type=int, default=2, help='handoff: the subgoal is this many macro steps along the top plan')


if __name__ == '__main__':
    main()
