"""J9 (docs/PREREG.md): H-JEPA's own gradient planners on Doom, flat and two-level.

Runs in the H-JEPA environment, from its h_jepa folder, with this repo on the path:

    cd ext/runs/j8/H-JEPA/h_jepa && PYTHONPATH=..:.:<this repo> <H-JEPA venv>/bin/python <this repo>/jepa/j9.py \
        run --model doom_lewm --pairs tune --tag flat_t1 [--set horizon=22 samples=200 ...]
    ... jepa/j9.py summary                                   # -> results/j9.json

The model, GradientSolver and HierarchicalSolver are H-JEPA's. The episode (j3.Env, j3.Track) is this repo's.
A model with two levels is planned hierarchically unless --flat, which plans with its level 1 alone.
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.modules.setdefault('coreml_cache', types.ModuleType('coreml_cache'))     # j3 imports it; nothing here uses Core ML
from jepa import j3                                                           # noqa: E402
from jepa.train import CHUNK                                                  # noqa: E402
from hierarchical_solver import HierarchicalSolver, LevelCostModel            # noqa: E402  (H-JEPA)
from stable_worldmodel.policy import HierarchicalPlanConfig, PlanConfig       # noqa: E402
from stable_worldmodel.solver import GradientSolver                           # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / 'ext/runs/j8/home'
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BUDGET, RECEDE = j3.EPISODE_TICS, 2
TURN_RANGE = 1.0                           # the turn channel in the recordings spans -1 to 1 (10 degrees a tic)
FLAT = {'horizon': 22, 'samples': 200, 'steps': 90, 'lr': 0.1, 'cost_last_n': 2, 'clip_sigma': None, 'threshold': 0.5}
TWO = {'horizon2': 12, 'samples2': 800, 'lr2': 0.1, 'horizon1': 2, 'samples1': 100, 'lr1': 0.08, 'cost_last_n': 2, 'steps': 90,
       'clip_sigma': None, 'threshold': 0.5}


def solver_for(model, s, level, device):
    return GradientSolver(model=model, n_steps=int(s['steps']), batch_size=1, var_scale=1.0, num_samples=int(s[f'samples{level}' if f'samples{level}' in s else 'samples']),
                          action_noise=0, action_clip_sigma=s['clip_sigma'], device=device, seed=42,
                          optimizer_cls=torch.optim.AdamW, optimizer_kwargs={'lr': float(s[f'lr{level}' if f'lr{level}' in s else 'lr'])})


class Planner:
    def __init__(self, run, flat, settings, device, epoch=None, seed=42):
        folder = HOME / f'ckpts/doom/{run}/seed{seed}'
        name = f'{run}_epoch_{epoch}_object.ckpt' if epoch else f'{run}_object.ckpt'
        self.model = torch.load(folder / name, map_location='cpu', weights_only=False).to(device).eval()
        self.model.interpolate_pos_encoding = True
        stats = torch.load(folder / 'normalizer.pt', weights_only=False)['stats']['action']
        self.mean, self.std = stats['mean'][0], stats['std'][0]
        self.device, self.s = device, settings
        self.two = self.model.num_levels > 1 and not flat
        space = gym.spaces.Box(-np.inf, np.inf, (1, 8), np.float32)
        if self.two:
            levels = [self.model.get_level(i) for i in (1, 2)]
            self.solver = HierarchicalSolver(
                level_solvers={i + 1: solver_for(LevelCostModel(model=levels[i], upper_models=levels[i + 1:]), settings, i + 1, device) for i in range(2)},
                level_models=levels)
            cfg = HierarchicalPlanConfig(receding_horizon=RECEDE, levels=(
                PlanConfig(horizon=int(settings['horizon1']), receding_horizon=RECEDE, action_block=CHUNK, pre_decay_horizon=int(settings['horizon1']),
                           cost_last_n=int(settings['cost_last_n']), action_cost_weight=0.0),
                PlanConfig(horizon=int(settings['horizon2']), receding_horizon=RECEDE, action_block=1, action_dim=4, num_subgoals=1, cost_last_n=1,
                           horizon_one_goal_cost_space='upper')))
        else:
            self.solver = solver_for(self.model.get_level(1), settings, 1, device)
            cfg = PlanConfig(horizon=int(settings['horizon']), receding_horizon=RECEDE, action_block=CHUNK, cost_last_n=int(settings['cost_last_n']))
        self.solver.configure(action_space=space, n_envs=1, config=cfg)
        self.m, self.sd = (torch.tensor(v).view(1, 1, 3, 1, 1) for v in (MEAN, STD))

    def pixels(self, frame):
        x = torch.from_numpy(np.ascontiguousarray(frame))[None, None].permute(0, 1, 4, 2, 3).float() / 255
        return (x - self.m) / self.sd                                           # [1, 1, 3, 96, 128]

    def plan(self, frame, goal, steps_taken):
        """-> per-tic button vectors for the next RECEDE blocks."""
        info = {'pixels': self.pixels(frame), 'goal': goal, 'action': torch.zeros(1, 1, CHUNK * 8)}
        with torch.enable_grad():
            actions = self.solver(info, steps_taken=steps_taken, eval_budget=BUDGET)['actions']       # [1, horizon, 32]
        blocks = actions[0, :RECEDE].detach().cpu().numpy().reshape(-1, 8) * self.std + self.mean     # per tic, recorder's channels
        out = []
        for a in blocks:
            b = [0] * j3.N
            b[0], b[1], b[2], b[3] = (int(a[i] > self.s['threshold']) for i in range(4))
            b[6] = int(a[5] > self.s['threshold'])
            b[4] = float(-10.0 * np.clip(a[6], -TURN_RANGE, TURN_RANGE))
            out.append(b)
        return out


def run_episode(env, pair, planner):
    goal = planner.pixels(j3.setup(env, pair))
    track, steps, solve_s, alive = j3.Track(env, pair['goal']), 0, [], True
    while alive and steps < BUDGET:
        t0 = time.perf_counter()
        plan = planner.plan(env.frame(), goal, steps)
        solve_s.append(time.perf_counter() - t0)
        for b in plan:
            alive = track.step(b)
            steps += 1
            if not alive:
                break
    return {**track.result(), 'plan_s_median': float(np.median(solve_s)), 'plans': len(solve_s)}


def pairs_for(name):
    pairs, count, out = json.loads((ROOT / 'results/j3_pairs_deva.json').read_text()), {}, []
    lo, hi = {'dev60': (1, 10), 'tune': (11, 15)}[name]
    for p in pairs:
        count[p['source']] = count.get(p['source'], 0) + 1
        if lo <= count[p['source']] <= hi:
            out.append(p)
    return out


def run(a):
    settings = dict(FLAT if a.flat or a.model in ('doom_lewm', 'doom_lewm_idm') else TWO)
    for kv in a.set or []:
        k, v = kv.split('=')
        assert k in settings, k
        settings[k] = None if v == 'none' else float(v)
    pairs = pairs_for(a.pairs)
    pairs = pairs[:a.limit] if a.limit else pairs
    if a.shard:                                                               # --shard i n: every n-th pair from the i-th, in its own process
        pairs, a.tag = pairs[a.shard[0]::a.shard[1]], f'{a.tag}_s{a.shard[0]}'
    if a.threads:
        torch.set_num_threads(a.threads)
    out_path = (ROOT / 'ext/runs/j9' if a.shard else ROOT / 'results') / f'j9_{a.tag}.json'
    out_path.parent.mkdir(exist_ok=True)
    planner = Planner(a.model, a.flat, settings, a.device, a.epoch, a.seed)
    rows, envs, t0 = [], {}, time.time()
    if a.resume and out_path.exists():
        rows = json.loads(out_path.read_text())['episodes']
    for i, pair in enumerate(pairs):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], f'j9_{a.tag}')
        t1 = time.time()
        torch.manual_seed(7 + pair['t'] + pair['k'])
        row = run_episode(envs[pair['map']], pair, planner)
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row, 'seconds': round(time.time() - t1, 1)})
        print(f'{a.tag}: {i + 1}/{len(pairs)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, '
              f'ever {np.mean([r["ever"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
        out_path.write_text(json.dumps({'what': 'J9', 'config': {'model': a.model, 'seed': a.seed, 'epoch': a.epoch, 'two_level': planner.two, 'pairs': a.pairs, 'settings': settings},
                                        'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


def summary():
    rng, out = np.random.default_rng(0), {'what': 'J9 (docs/PREREG.md): H-JEPA\'s planners on the 60 development pairs, beside arm A', 'runs': {}, 'paired': {}}

    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(Path(path).read_text())['episodes']}
    runs = {p.stem[3:]: load(p) for p in sorted((ROOT / 'results').glob('j9_reg_*.json'))}
    runs['arm_A'] = load(ROOT / 'results/j3_deva_A.json')
    keys = sorted(set.intersection(*(set(r) for r in runs.values())))
    idx = rng.integers(0, len(keys), (10000, len(keys)))
    for tag, r in runs.items():
        out['runs'][tag] = {'episodes': len(keys), 'success': round(float(np.mean([r[k]['success'] for k in keys])), 3),
                            'ever_within': round(float(np.mean([r[k]['ever'] for k in keys])), 3)}
    tags = [t for t in runs if t != 'arm_A']
    for x, y in [(t, 'arm_A') for t in tags] + [(x, y) for x in tags for y in tags if x < y]:
        d = np.array([float(runs[x][k]['success']) - float(runs[y][k]['success']) for k in keys])
        out['paired'][f'{x} minus {y}'] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
    (ROOT / 'results/j9.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def merge(tag):
    """Join the shards of one run (ext/runs/j9/j9_<tag>_s*.json) into results/j9_<tag>.json."""
    parts = [json.loads(p.read_text()) for p in sorted((ROOT / 'ext/runs/j9').glob(f'j9_{tag}_s*.json'))]
    rows = [r for part in parts for r in part['episodes']]
    out = {'what': 'J9', 'config': parts[0]['config'], 'episodes': rows, 'success': round(float(np.mean([r['success'] for r in rows])), 3),
           'ever_within': round(float(np.mean([r['ever'] for r in rows])), 3), 'plan_s_median': round(float(np.median([r['plan_s_median'] for r in rows])), 2)}
    (ROOT / f'results/j9_{tag}.json').write_text(json.dumps(out, indent=1))
    print(tag, len(rows), 'episodes, success', out['success'], 'ever', out['ever_within'], 'plan s', out['plan_s_median'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run', 'summary', 'merge'])
    p.add_argument('--model', default='doom_lewm')
    p.add_argument('--epoch')
    p.add_argument('--flat', action='store_true')
    p.add_argument('--pairs', choices=['tune', 'dev60'], default='tune')
    p.add_argument('--set', nargs='*')
    p.add_argument('--device', default='mps')
    p.add_argument('--limit', type=int)
    p.add_argument('--tag', required=False, default='scratch')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--shard', type=int, nargs=2)
    p.add_argument('--threads', type=int)
    p.add_argument('--seed', type=int, default=42, help='the model\'s training seed (J10)')
    a = p.parse_args()
    summary() if a.cmd == 'summary' else merge(a.tag) if a.cmd == 'merge' else run(a)


if __name__ == '__main__':
    main()
