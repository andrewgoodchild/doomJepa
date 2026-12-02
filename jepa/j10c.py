"""J10 part C (docs/PREREG.md): LeWM trained by its own repository, planned with stable-worldmodel's CEM solver.

Runs in the LeWM environment, from this repo:

    <venv_lewm>/bin/python -m jepa.j10c run --ckpt lewm_doom/weights_epoch_42.pt --img 96 --tag c_lewm [--shard i n]
    <venv_lewm>/bin/python -m jepa.j10c merge --tag c_lewm       # -> results/j10_c_lewm.json
    <venv_lewm>/bin/python -m jepa.j10c summary --tag c_lewm     # -> results/j10_c.json, paired with arm A

le-wm's model file is also called jepa.py, the name of this repo's package, and its checkpoint config builds
`jepa.JEPA`. So that file is loaded under another name and its class is attached to this package for the run.

The model and CEMSolver are theirs, with the settings of le-wm's two-room evaluation config (300 samples, 30
iterations, top 30, horizon 5 blocks, all 5 executed before planning again). The episode (j3.Env, j3.Track), the 60
pairs and the rule that turns a planned action into buttons are this repo's, the last as in J9.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.modules.setdefault('coreml_cache', types.ModuleType('coreml_cache'))     # j3 imports it; nothing here uses Core ML
from jepa import j3                                                           # noqa: E402
from stable_worldmodel.policy import PlanConfig                               # noqa: E402
from stable_worldmodel.solver import CEMSolver                                # noqa: E402
from stable_worldmodel.wm.utils import load_pretrained                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# J12 runs the same script on the Temporal-Distance-JEPA fork of le-wm: J10C_REPO=tdjepa in the environment
LEWM = ROOT / 'ext/cache/repos' / os.environ.get('J10C_REPO', 'le-wm')
sys.path.append(str(LEWM))                                                    # module.py (the predictor) for the checkpoint config
_spec = importlib.util.spec_from_file_location('lewm_jepa', LEWM / 'jepa.py')
_lewm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lewm)
import jepa as _package                                                       # noqa: E402
_package.JEPA = _lewm.JEPA                                                    # what `_target_: jepa.JEPA` resolves to
HOME = ROOT / 'ext/runs/j8/home'
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BLOCK = 4                                  # tics an action block, the frameskip of the training config
CEM = {'num_samples': 300, 'n_steps': 30, 'topk': 30, 'var_scale': 1.0}      # le-wm config/eval/solver/cem.yaml
PLAN = {'horizon': 5, 'receding_horizon': 5}                                  # le-wm config/eval/tworoom.yaml
THRESHOLD, TURN_RANGE = 0.5, 1.0           # J9's action rule


class Planner:
    def __init__(self, ckpt, img, device, cost=None):
        self.model = load_pretrained(ckpt, cache_dir=str(HOME)).to(device).eval()
        if cost:                                                               # J12: 'td_jepa' (the learned directed distance) or 'mse'
            self.model.set_planning_cost(mode=cost)
        self.model.requires_grad_(False)
        with h5py.File(HOME / os.environ.get('J10C_DATA', 'doom_train.h5')) as f:   # J13 trains on doom13_train.h5                          # the normaliser train.py fits: per channel, all rows
            a = torch.from_numpy(f['action'][:])
        self.mean, self.std = a.mean(0).numpy(), a.std(0).numpy()
        self.img, self.device = img, device
        self.solver = CEMSolver(model=self.model, batch_size=1, device=device, seed=42, **CEM)
        self.solver.configure(action_space=gym.spaces.Box(-np.inf, np.inf, (1, 8), np.float32), n_envs=1,
                              config=PlanConfig(action_block=BLOCK, **PLAN))
        self.m, self.sd = (torch.tensor(v).view(1, 3, 1, 1) for v in (MEAN, STD))

    def pixels(self, frame):
        """As le-wm's eval transform: scale, ImageNet normalise, resize the shorter side to img."""
        x = torch.from_numpy(np.ascontiguousarray(frame))[None].permute(0, 3, 1, 2).float() / 255
        x = (x - self.m) / self.sd
        h, w = x.shape[-2:]
        if self.img != h:
            x = F.interpolate(x, size=(self.img, round(w * self.img / h)), mode='bilinear', antialias=True, align_corners=False)
        return x[None]                                                         # [1, 1, 3, H, W]

    def plan(self, frame, goal):
        """-> per-tic button vectors for the whole plan (5 blocks of 4 tics)."""
        info = {'pixels': self.pixels(frame), 'goal': goal, 'action': torch.zeros(1, 1, BLOCK * 8)}
        actions = self.solver.solve(info)['actions']                           # [1, horizon, 32], normalised
        tics = actions[0].detach().cpu().numpy().reshape(-1, 8) * self.std + self.mean
        out = []
        for a in tics:
            b = [0] * j3.N
            b[0], b[1], b[2], b[3] = (int(a[i] > THRESHOLD) for i in range(4))
            b[6] = int(a[5] > THRESHOLD)
            b[4] = float(-10.0 * np.clip(a[6], -TURN_RANGE, TURN_RANGE))
            out.append(b)
        return out


def run_episode(env, pair, planner):
    goal = planner.pixels(j3.setup(env, pair))
    track, steps, solve_s, alive = j3.Track(env, pair['goal']), 0, [], True
    while alive and steps < j3.EPISODE_TICS:
        t0 = time.perf_counter()
        plan = planner.plan(env.frame(), goal)
        solve_s.append(time.perf_counter() - t0)
        for b in plan:
            if not alive or steps >= j3.EPISODE_TICS:
                break
            alive = track.step(b)
            steps += 1
    return {**track.result(), 'plan_s_median': float(np.median(solve_s)), 'plans': len(solve_s)}


def dev60():
    pairs, count, out = json.loads((ROOT / 'results/j3_pairs_deva.json').read_text()), {}, []
    for p in pairs:
        count[p['source']] = count.get(p['source'], 0) + 1
        if count[p['source']] <= 10:
            out.append(p)
    return out


def run(a):
    pairs = dev60()[:a.limit] if a.limit else dev60()
    tag = a.tag
    if a.shard:
        pairs, tag = pairs[a.shard[0]::a.shard[1]], f'{a.tag}_s{a.shard[0]}'
    if a.threads:
        torch.set_num_threads(a.threads)
    out_path = ROOT / 'ext/runs/j10' / f'{tag}.json'
    planner = Planner(a.ckpt, a.img, a.device, a.cost)
    rows, envs, t0 = [], {}, time.time()
    for i, pair in enumerate(pairs):
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], f'j10_{tag}')
        t1 = time.time()
        torch.manual_seed(7 + pair['t'] + pair['k'])
        row = run_episode(envs[pair['map']], pair, planner)
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row, 'seconds': round(time.time() - t1, 1)})
        print(f'{tag}: {i + 1}/{len(pairs)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, '
              f'ever {np.mean([r["ever"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
        out_path.write_text(json.dumps({'what': 'J10 part C', 'config': {'ckpt': a.ckpt, 'img': a.img, 'repo': LEWM.name, 'cost': a.cost, 'cem': CEM, 'plan': PLAN, 'block': BLOCK},
                                        'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


def merge(tag):
    parts = [json.loads(p.read_text()) for p in sorted((ROOT / 'ext/runs/j10').glob(f'{tag}_s*.json'))]
    rows = [r for part in parts for r in part['episodes']]
    out = {'what': 'J10 part C', 'config': parts[0]['config'], 'episodes': rows, 'success': round(float(np.mean([r['success'] for r in rows])), 3),
           'ever_within': round(float(np.mean([r['ever'] for r in rows])), 3), 'plan_s_median': round(float(np.median([r['plan_s_median'] for r in rows])), 2)}
    (ROOT / f'results/j10_{tag}.json').write_text(json.dumps(out, indent=1))
    print(tag, len(rows), 'episodes, success', out['success'], 'ever', out['ever_within'], 'plan s', out['plan_s_median'])


def summary(tag):
    def load(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(Path(path).read_text())['episodes']}
    c, arm = load(ROOT / f'results/j10_{tag}.json'), load(ROOT / 'results/j3_deva_A.json')
    keys = sorted(set(c) & set(arm))
    d = np.array([float(c[k]['success']) - float(arm[k]['success']) for k in keys])
    idx = np.random.default_rng(0).integers(0, len(keys), (10000, len(keys)))
    out = {'what': 'J10 part C (docs/PREREG.md): LeWM from its own repository on the 60 development pairs, beside arm A', 'episodes': len(keys),
           'success': round(float(np.mean([c[k]['success'] for k in keys])), 3), 'ever_within': round(float(np.mean([c[k]['ever'] for k in keys])), 3),
           'arm_A': round(float(np.mean([arm[k]['success'] for k in keys])), 3),
           'minus_arm_A': {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}}
    (ROOT / 'results/j10_c.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run', 'merge', 'summary'])
    p.add_argument('--ckpt')
    p.add_argument('--img', type=int, default=224)
    p.add_argument('--device', default='mps')
    p.add_argument('--limit', type=int)
    p.add_argument('--tag', default='c_lewm')
    p.add_argument('--shard', type=int, nargs=2)
    p.add_argument('--threads', type=int)
    p.add_argument('--cost', choices=['td_jepa', 'mse'], help='J12: the planning cost of a Temporal-Distance-JEPA model')
    a = p.parse_args()
    summary(a.tag) if a.cmd == 'summary' else merge(a.tag) if a.cmd == 'merge' else run(a)


if __name__ == '__main__':
    main()
