"""J4: a cost trained for the planner's choice (docs/PREREG.md).

    ext/venv/bin/python -m jepa.j4 make --source MAP01_random --part train --n 2000   # engine what-if situations
    ext/venv/bin/python -m jepa.j4 encode                                             # latents and pred2's predictions
    ext/venv/bin/python -m jepa.j4 train                                              # -> ext/runs/pred2/costhead_c.pt
    ext/venv/bin/python -m jepa.j4 gate                                               # -> results/j4_gate.json
    ext/venv/bin/python -m jepa.j4 summary                                            # -> results/j4_test_summary.json

A situation is a saved engine state with four context frames, a goal frame and 16 four-primitive branches from the
state, each with its final frame and pose. The head learns which branch ends nearest the goal.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from jepa import probe
from jepa.costhead import CostHead
from jepa.j3 import (ACTION_TABLE, ANG_OK, IDLE, POS_OK, RUN, WARP_ANG, WARP_POS, Env, Models, P, buttons, paired, rate)
from jepa.model import Predictor
from jepa.record import wrap
from jepa.stage1 import CROSS, TRAIN, Source
from jepa.train import CHUNK, CONTEXT, ROLL, TOKENS, rollout

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'ext/data_jepa/whatif'
BRANCHES, UNIFORM = 16, 12
K_RANGE, LEAD_MAX = (8, 175), 20
FRAMES = CONTEXT + 1 + BRANCHES            # four context frames, the goal, the branch ends
STEPS, LR, SITUATIONS = 30000, 3e-4, 32
P_PREDICTED, P_OWN_GOAL, RANK_MARGIN = 0.75, 0.70, 0.05
SEEDS = {'train': 1000, 'a': 2000, 'all': 3000}
SETS = {'train': [(n, 'train') for n in TRAIN], 'val': [(n, 'a') for n in TRAIN], 'cross': [(n, 'all') for n in CROSS]}
DEVICE = 'mps'


def distance(pose, goal):
    """Pose distance max(position / 64, angle / 30) between arrays [..., 3]."""
    pos = np.hypot(pose[..., 0] - goal[..., 0], pose[..., 1] - goal[..., 1])
    return np.maximum(pos / POS_OK, np.abs(wrap(pose[..., 2] - goal[..., 2])) / ANG_OK)


# ---------------------------------------------------------------- the what-if set
def make(name, part, n):
    cross = name in CROSS
    data_dir = CROSS.get(name, ROOT / 'ext/data')
    _, variables, episode = probe.load(name, data_dir)
    s = Source(name, data_dir, cross)
    lo, hi = (0, len(episode)) if cross else probe.split(len(episode), part)
    rng = np.random.default_rng(SEEDS[part] + sorted(list(TRAIN) + list(CROSS)).index(name))
    out = DATA / f'{name}_{part}'
    out.mkdir(parents=True, exist_ok=True)
    frames_out = np.lib.format.open_memmap(out / 'frames.npy', 'w+', np.uint8, (n, FRAMES, 96, 128, 3))
    meta = {k: [] for k in ('t', 'k', 'lead', 'now', 'goal', 'ends', 'seqs')}
    env = Env(name.split('_')[0], f'whatif_{name}_{part}')
    tried, t0 = 0, time.time()
    while len(meta['t']) < n:
        tried += 1
        t = int(rng.integers(lo, hi - K_RANGE[1])); k = int(rng.integers(K_RANGE[0], K_RANGE[1] + 1))
        lead = rng.integers(0, P, int(rng.integers(0, LEAD_MAX + 1)))
        seqs = np.concatenate([rng.integers(0, P, (UNIFORM, ROLL)),
                               np.repeat(rng.choice(P, BRANCHES - UNIFORM, replace=False)[:, None], ROLL, 1)])
        if episode[t] != episode[t + k] or not s.moving[t]:
            continue
        env.reset()
        miss_goal = env.goto(variables[t + k, :3]); goal_frame = env.frame()
        miss_start = env.goto(variables[t, :3])
        if max(miss_goal[0], miss_start[0]) > WARP_POS or max(miss_goal[1], miss_start[1]) > WARP_ANG:
            continue
        frames = [env.frame()]
        for _ in range(max(0, (CONTEXT - 1) * CHUNK - CHUNK * len(lead))):      # idle fill, as J3, when the lead-in is short
            env.step(IDLE); frames.append(env.frame())
        left = False
        for prim in lead:
            for _ in range(CHUNK):
                env.step(buttons(int(prim)))
                left = left or env.finished()
                if left:
                    break
                frames.append(env.frame())
            if left:
                break
        if left:
            continue
        env.save()
        env.restore()                       # "now" is the saved state plus the restore's two idle tics, as every branch starts
        now_frame, now = env.frame(), env.pose()
        ends, end_frames = [], []
        for seq in seqs:
            env.restore()
            for prim in seq:
                env.game.make_action(buttons(int(prim)), CHUNK)
            if env.finished():
                left = True
                break
            ends.append(env.pose()); end_frames.append(env.frame())
        if left:
            continue
        i = len(meta['t'])
        frames_out[i] = np.stack([frames[-11], frames[-7], frames[-3], now_frame, goal_frame] + end_frames)
        for key, v in (('t', t), ('k', k), ('lead', len(lead)), ('now', now), ('goal', variables[t + k, :3]), ('ends', np.stack(ends)), ('seqs', seqs)):
            meta[key].append(v)
        if (i + 1) % 200 == 0 or i + 1 == n:
            print(f'{name} {part}: {i + 1}/{n} situations from {tried} draws, {time.time() - t0:.0f} s', flush=True)
    env.close()
    frames_out.flush()
    np.savez(out / 'meta.npz', **{k: np.asarray(v) for k, v in meta.items()})


def encode():
    """Every frame through the encoder (as the planner's), every branch through pred2 from the context."""
    models = Models(None)
    ck = torch.load(RUN / 'model_last.pt', map_location=DEVICE, weights_only=True)
    model = Predictor(TOKENS, 384, CONTEXT, CHUNK).to(DEVICE); model.load_state_dict(ck['model']); model.eval()
    table = torch.from_numpy(ACTION_TABLE).to(DEVICE)
    for name, part in SETS['train'] + SETS['val'] + SETS['cross']:
        d = DATA / f'{name}_{part}'
        if (d / 'predicted.npy').exists():
            continue
        frames = np.load(d / 'frames.npy', mmap_mode='r'); seqs = np.load(d / 'meta.npz')['seqs']
        n, t0 = len(frames), time.time()
        made = (d / 'latents.npy').exists()         # one frame at a time through Core ML, so never scrambled: kept in the rebuild of 2026-12
        lat = np.load(d / 'latents.npy', mmap_mode='r') if made else np.lib.format.open_memmap(d / 'latents.npy', 'w+', np.float16, (n, FRAMES, TOKENS, 384))
        assert lat.shape == (n, FRAMES, TOKENS, 384)
        pred = np.lib.format.open_memmap(d / 'predicted.tmp.npy', 'w+', np.float16, (n, BRANCHES, TOKENS, 384))
        for i in range(0 if made else n):
            lat[i] = np.concatenate([models.encode(f) for f in frames[i]])
        with torch.no_grad():
            for i in range(0, n, 16):
                z = torch.from_numpy(np.asarray(lat[i:i + 16, :CONTEXT])).to(DEVICE).float()
                z = z[:, None].expand(-1, BRANCHES, -1, -1, -1).reshape(-1, CONTEXT, TOKENS, 384)
                a = table[torch.from_numpy(seqs[i:i + 16]).to(DEVICE)].reshape(-1, ROLL, CHUNK * 8)
                pred[i:i + 16] = rollout(model, z, a, ROLL)[:, -1].reshape(-1, BRANCHES, TOKENS, 384).cpu().numpy()
        pred.flush()
        if not made:
            lat.flush()
        (d / 'predicted.tmp.npy').rename(d / 'predicted.npy')
        print(f'{name} {part}: {n} situations encoded and predicted, {time.time() - t0:.0f} s', flush=True)


class Set:
    def __init__(self, name, part):
        d = DATA / f'{name}_{part}'
        self.name = name
        self.lat = np.load(d / 'latents.npy', mmap_mode='r'); self.pred = np.load(d / 'predicted.npy', mmap_mode='r')
        m = np.load(d / 'meta.npz')
        self.now, self.goal, self.ends, self.k = m['now'], m['goal'], m['ends'], m['k']
        self.n = len(self.goal)


# ---------------------------------------------------------------- arm C's head
def batch(sets, rng):
    """SITUATIONS x BRANCHES rows: final latents (predicted or true), goal latents, log(1 + pose distance)."""
    xs, gs, ys = [], [], []
    for _ in range(SITUATIONS):
        s = sets[rng.integers(len(sets))]; i = int(rng.integers(s.n))
        xs.append(s.pred[i] if rng.random() < P_PREDICTED else s.lat[i, CONTEXT + 1:])
        if rng.random() < P_OWN_GOAL:
            gs.append(s.lat[i, CONTEXT]); goal = s.goal[i]
        else:
            j = int(rng.integers(BRANCHES))
            gs.append(s.lat[i, CONTEXT + 1 + j]); goal = s.ends[i, j]
        ys.append(np.log1p(distance(s.ends[i], goal[None])))
    return np.stack(xs), np.stack(gs), np.stack(ys).astype(np.float32)


def loss_fn(c, y):
    """c, y [S, BRANCHES]: regression to the target plus a pairwise ranking loss within each situation."""
    dc, dy = c[:, :, None] - c[:, None, :], y[:, :, None] - y[:, None, :]
    mask = dy.abs() > RANK_MARGIN
    rank = nn.functional.softplus(-dc * torch.sign(dy))[mask].mean()
    return nn.functional.smooth_l1_loss(c, y), rank


def train():
    path = RUN / 'costhead_c.pt'
    sets = [Set(n, p) for n, p in SETS['train']]
    rng = np.random.default_rng(400); torch.manual_seed(400)
    head = CostHead().to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), LR)
    t0, run = time.time(), []
    for step in range(STEPS):
        x, g, y = batch(sets, rng)
        x = torch.from_numpy(x).to(DEVICE).float().reshape(-1, TOKENS, 384)
        g = torch.from_numpy(g).to(DEVICE).float()[:, None].expand(-1, BRANCHES, -1, -1).reshape(-1, TOKENS, 384)
        reg, rank = loss_fn(head(x, g).reshape(SITUATIONS, BRANCHES), torch.from_numpy(y).to(DEVICE))
        opt.zero_grad(); (reg + rank).backward(); opt.step()
        run.append((reg.item(), rank.item()))
        if step % 1000 == 0 or step == STEPS - 1:
            print(f'cost head C step {step} regression {np.mean([r[0] for r in run]):.4f} ranking {np.mean([r[1] for r in run]):.4f} '
                  f'{time.time() - t0:.0f} s', flush=True)
            run = []
    torch.save({'head': head.state_dict()}, path)


# ---------------------------------------------------------------- gate
def spearman_rows(c, d):
    rc, rd = np.argsort(np.argsort(c, 1), 1).astype(np.float64), np.argsort(np.argsort(d, 1), 1).astype(np.float64)
    rc -= rc.mean(1, keepdims=True); rd -= rd.mean(1, keepdims=True)
    return (rc * rd).sum(1) / np.sqrt((rc ** 2).sum(1) * (rd ** 2).sum(1))


def read_cost(c, d):
    """c, d [n, BRANCHES] -> per-situation rank correlation, whether the pick is among the 4 nearest, distance given up."""
    pick = c.argmin(1)
    rows = np.arange(len(c))
    return {'spearman': spearman_rows(c, d), 'top4': (np.argsort(np.argsort(d, 1), 1)[rows, pick] < 4).astype(np.float64),
            'given_up': d[rows, pick] - d.min(1)}


def interval(v, rng, n=10000):
    boot = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return {'mean': round(float(v.mean()), 3), 'low': round(float(np.percentile(boot, 2.5)), 3), 'high': round(float(np.percentile(boot, 97.5)), 3)}


@torch.no_grad()
def costs(sets, heads):
    """For each input kind (predicted / true final latents): {'A': [n, 16], 'B': .., 'C': ..}, and the true distances."""
    out = {'predicted': {k: [] for k in ['A'] + list(heads)}, 'true': {k: [] for k in ['A'] + list(heads)}}
    dist, start = [], []
    for s in sets:
        dist.append(distance(s.ends, s.goal[:, None])); start.append(distance(s.now, s.goal))
        for kind in out:
            for i in range(0, s.n, 32):
                x = torch.from_numpy(np.asarray(s.pred[i:i + 32] if kind == 'predicted' else s.lat[i:i + 32, CONTEXT + 1:])).to(DEVICE).float()
                g = torch.from_numpy(np.asarray(s.lat[i:i + 32, CONTEXT])).to(DEVICE).float()[:, None].expand(-1, BRANCHES, -1, -1)
                out[kind]['A'].append(((x - g) ** 2).mean((2, 3)).cpu().numpy())
                for name, head in heads.items():
                    out[kind][name].append(head(x.reshape(-1, TOKENS, 384), g.reshape(-1, TOKENS, 384)).reshape(-1, BRANCHES).cpu().numpy())
    return {kind: {k: np.concatenate(v) for k, v in d.items()} for kind, d in out.items()}, np.concatenate(dist), np.concatenate(start)


def gate():
    heads = {}
    for name, file in (('B', 'costhead.pt'), ('C', 'costhead_c.pt')):
        heads[name] = CostHead().to(DEVICE)
        heads[name].load_state_dict(torch.load(RUN / file, map_location=DEVICE, weights_only=True)['head']); heads[name].eval()
    rng = np.random.default_rng(0)
    result = {'what': 'J4 gate (docs/PREREG.md): each cost against true pose distance across the 16 branches of a what-if situation',
              'cells': 'spearman = mean rank correlation; top4 = the lowest-cost branch is among the 4 truly nearest (chance 0.25); '
                       'given_up = pose distance of the pick above the best branch (1 = 64 units or 30 degrees)'}
    for group in ('val', 'cross'):
        c, d, start = costs([Set(n, p) for n, p in SETS[group]], heads)
        g = {'situations': int(len(d))}
        reads = {kind: {arm: read_cost(c[kind][arm], d) for arm in c[kind]} for kind in c}
        for kind in reads:
            g[kind] = {arm: {m: round(float(v.mean()), 3) for m, v in r.items()} for arm, r in reads[kind].items()}
        for other in ('A', 'B'):
            g[f'C_minus_{other}_spearman_predicted'] = interval(reads['predicted']['C']['spearman'] - reads['predicted'][other]['spearman'], rng)
        g['by_start_distance_predicted'] = {
            label: {arm: {m: round(float(v[sel].mean()), 3) for m, v in reads['predicted'][arm].items()} | {'n': int(sel.sum())} for arm in reads['predicted']}
            for label, sel in (('within_goal_test', start <= 1), ('1_to_4', (start > 1) & (start <= 4)), ('over_4', start > 4))}
        if group == 'val':
            g['gate'] = 'pass' if g['C_minus_A_spearman_predicted']['low'] > 0 and g['C_minus_B_spearman_predicted']['low'] > 0 else 'fail'
        result['map01_03_part_a' if group == 'val' else 'map04_06'] = g
    print(json.dumps(result, indent=1), flush=True)
    (ROOT / 'results/j4_gate.json').write_text(json.dumps(result, indent=1))


# ---------------------------------------------------------------- closed-loop reading
def summary():
    arms = {}
    for arm in ('A', 'B', 'D', 'random', 'oracle_latent', 'oracle_pose', 'replay'):
        path = ROOT / f'results/j3_test_{arm}.json'
        if path.exists():
            arms[arm] = json.loads(path.read_text())['episodes']
    rng = np.random.default_rng(0)
    oracle_keys = {(r['source'], r['t']) for r in arms['oracle_pose']}
    out = {'what': 'J4, second design (docs/PREREG.md): arm D (subgoals from a memory of the map) on the J3 test pairs; the other arms are J3 results', 'groups': {}}
    for group, cross in (('map01_03', False), ('map04_06', True)):
        g = {}
        sel = lambda arm: [r for r in arms.get(arm, []) if r['cross'] == cross]
        for arm in arms:
            rows = sel(arm)
            g[arm] = {'episodes': len(rows), 'success': rate(rows), 'ever_within': rate(rows, 'ever'),
                      'median_final_position_error': round(float(np.median([r['final_position_error'] for r in rows])), 1),
                      'on_oracle_subset': rate([r for r in rows if (r['source'], r['t']) in oracle_keys]),
                      'by_start_distance': {label: rate([r for r in rows if lo <= r['start_distance'] < hi])
                                            for label, lo, hi in (('under_256', 0, 256), ('256_to_512', 256, 512), ('over_512', 512, 1e9))},
                      'by_source': {s: rate([r for r in rows if r['source'] == s]) for s in sorted({r['source'] for r in rows})}}
            if 'goal_found' in rows[0]:
                found = [r for r in rows if r['goal_found']]
                g[arm].update({'goal_place_found': rate(rows, 'goal_found'), 'success_when_found': rate(found), 'success_when_not': rate([r for r in rows if not r['goal_found']]),
                               'arrived_then_left': int(sum(r['ever'] and not r['success'] for r in rows))})
            if 'plan_ms_median' in rows[0]:
                g[arm]['plan_ms_median'] = round(float(np.median([r['plan_ms_median'] for r in rows])), 1)
                g[arm]['plan_ms_p95'] = round(float(np.median([r['plan_ms_p95'] for r in rows])), 1)
        for a, b in (('D', 'A'), ('D', 'B'), ('D', 'random')):
            if sel(a) and sel(b):
                g[f'{a}_minus_{b}'] = paired(sel(a), sel(b), rng)
        diff = g['D_minus_A']
        if not cross:
            g['reading'] = 'pass' if g['D']['success'] >= 0.50 and diff['low'] > 0 else 'fail' if diff['low'] <= 0 else 'weak'
        else:
            g['D_above_A'] = bool(diff['low'] > 0)
        out['groups'][group] = g
    print(json.dumps(out, indent=1), flush=True)
    (ROOT / 'results/j4_test_summary.json').write_text(json.dumps(out, indent=1))


def summary2():
    """J4, third design: arms A, D and E on the new test pairs."""
    load = lambda name: json.loads((ROOT / f'results/j3_test2_{name}.json').read_text())['episodes']
    arms = {'A': load('A'), 'D': load('D'), 'E': load('D_E')}
    rng = np.random.default_rng(0)
    out = {'what': 'J4, third design (docs/PREREG.md): arm E (subgoals, stop by sight) against A and D on new test pairs', 'groups': {}}
    for group, cross in (('map01_03', False), ('map04_06', True)):
        g = {}
        sel = lambda arm: [r for r in arms[arm] if r['cross'] == cross]
        for arm in arms:
            rows = sel(arm)
            g[arm] = {'episodes': len(rows), 'success': rate(rows), 'ever_within': rate(rows, 'ever'),
                      'by_start_distance': {label: rate([r for r in rows if lo <= r['start_distance'] < hi])
                                            for label, lo, hi in (('under_256', 0, 256), ('256_to_512', 256, 512), ('over_512', 512, 1e9))},
                      'by_source': {s: rate([r for r in rows if r['source'] == s]) for s in sorted({r['source'] for r in rows})},
                      'arrived_then_left': int(sum(r['ever'] and not r['success'] for r in rows)), 'left_level': int(sum(r.get('left_level', False) for r in rows)),
                      'plan_ms_median': round(float(np.median([r['plan_ms_median'] for r in rows])), 1), 'plan_ms_p95': round(float(np.median([r['plan_ms_p95'] for r in rows])), 1)}
            if 'goal_found' in rows[0]:
                g[arm].update({'goal_place_found': rate(rows, 'goal_found'), 'success_when_found': rate([r for r in rows if r['goal_found']]),
                               'success_when_not': rate([r for r in rows if not r['goal_found']])})
            if 'stops' in rows[0]:
                stopped = [r for r in rows if r['stops'] > 0]
                g[arm].update({'episodes_that_stopped': len(stopped), 'success_when_stopped': rate(stopped)})
        for a, b in (('E', 'A'), ('E', 'D'), ('D', 'A')):
            g[f'{a}_minus_{b}'] = paired(sel(a), sel(b), rng)
        diff = g['E_minus_A']
        if not cross:
            g['reading'] = 'pass' if g['E']['success'] >= 0.50 and diff['low'] > 0 else 'fail' if diff['low'] <= 0 else 'weak'
        out['groups'][group] = g
    print(json.dumps(out, indent=1), flush=True)
    (ROOT / 'results/j4_test2_summary.json').write_text(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['make', 'encode', 'train', 'gate', 'summary', 'summary2'])
    p.add_argument('--source')
    p.add_argument('--part', choices=['train', 'a', 'all'])
    p.add_argument('--n', type=int)
    a = p.parse_args()
    if a.command == 'make':
        make(a.source, a.part, a.n)
    else:
        {'encode': encode, 'train': train, 'gate': gate, 'summary': summary, 'summary2': summary2}[a.command]()


if __name__ == '__main__':
    main()
