"""J3: goal reaching in the real engine (docs/PREREG.md).

    ext/venv/bin/python -m jepa.j3 pairs --split test                      # -> results/j3_pairs_test.json
    ext/venv/bin/python -m jepa.j3 run --arm A --split test                # -> results/j3_test_A.json
    ext/venv/bin/python -m jepa.j3 summary --split test                    # -> results/j3_test_summary.json

Arms: A (pred2, latent distance), B (pred2, learned cost head), random (floor), oracle_latent and oracle_pose (the
engine as the model, from save states), replay (recorded actions, random sources). `--split dev` draws pairs from the
training split of MAP01-03 and is the only split used before the registered run.
"""
import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import vizdoom as vzd

import coreml_cache
from jepa import probe
from jepa.costhead import CostHead
from jepa.model import Predictor
from jepa.record import AGENT_BUTTONS, downscale, make_game, random_pattern, wrap
from jepa.stage1 import CROSS, TRAIN, Source
from jepa.train import CHUNK, CONTEXT, ROLL, TOKENS

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'ext/runs/pred2'
SAVE = ROOT / 'ext/runs/j3'
N = len(AGENT_BUTTONS)
IDLE = [0] * N
SAMPLES, ITERATIONS, ELITE, SMOOTH = 64, 3, 8, 0.1
EXECUTE = 2                       # steps (of CHUNK tics) executed before replanning
EPISODE_TICS, FILL_TICS = 350, (CONTEXT - 1) * CHUNK
K_RANGE = (70, 175)
POS_OK, ANG_OK = 64.0, 30.0
WARP_POS, WARP_ANG = 4.0, 2.0
PER_SOURCE = {'train': 50, 'cross': 100}
ORACLE_PER_SOURCE = 20
V = vzd.GameVariable

# (forward, back, left, right, turn button, use); the turn button is positive to the right (the angle falls)
PRIMITIVES = [('idle', 0, 0, 0, 0, 0, 0), ('forward', 1, 0, 0, 0, 0, 0), ('back', 0, 1, 0, 0, 0, 0),
              ('strafe_left', 0, 0, 1, 0, 0, 0), ('strafe_right', 0, 0, 0, 1, 0, 0),
              ('turn_left', 0, 0, 0, 0, -9, 0), ('turn_right', 0, 0, 0, 0, 9, 0),
              ('forward_left', 1, 0, 0, 0, -6, 0), ('forward_right', 1, 0, 0, 0, 6, 0),
              ('forward_left_small', 1, 0, 0, 0, -3, 0), ('forward_right_small', 1, 0, 0, 0, 3, 0),
              ('forward_use', 1, 0, 0, 0, 0, 1), ('use', 0, 0, 0, 0, 0, 1)]
P = len(PRIMITIVES)


def buttons(prim):
    _, f, b, l, r, turn, use = PRIMITIVES[prim]
    out = [0] * N
    out[0], out[1], out[2], out[3], out[4], out[6] = f, b, l, r, turn, use
    return out


def encoded(prim):
    """The recorder's 8-channel action for one tic of this primitive (turn channel = angle change / 10)."""
    _, f, b, l, r, turn, use = PRIMITIVES[prim]
    return np.array([f, b, l, r, 0, use, -turn / 10.0, 0], np.float32)


ACTION_TABLE = np.stack([np.tile(encoded(i), CHUNK) for i in range(P)])      # [P, CHUNK*8]


def pose_distance(pose, goal):
    return max(np.hypot(pose[0] - goal[0], pose[1] - goal[1]) / POS_OK, abs(wrap(pose[2] - goal[2])) / ANG_OK)


# -savedir: after each save the engine lists its save folder, by default under ~/Documents, which can block (J11, 2026-11-24)
ENGINE_ARGS = ('-nomonsters', f'-savedir {SAVE}')


class Env:
    """A no-monsters game on one map, with warps to recorded poses and exact state restores."""

    def __init__(self, doom_map, tag):
        self.game = make_game(doom_map, 1, extra_args=ENGINE_ARGS)
        self.path = str(SAVE / f'{doom_map}_{tag}.zds')
        self.tics = 0

    def reset(self):
        self.game.new_episode()
        self.game.make_action(IDLE, 12)
        self.game.send_game_command('god')
        self.game.make_action(IDLE, 2)

    def pose(self):
        g = self.game
        return np.array([g.get_game_variable(V.POSITION_X), g.get_game_variable(V.POSITION_Y), g.get_game_variable(V.ANGLE)])

    def frame(self):
        return downscale(self.game.get_state().screen_buffer)

    def goto(self, pose):
        """Warp to a recorded pose; returns (position error, angle error)."""
        g = self.game
        g.send_game_command(f'warp {pose[0]:.0f} {pose[1]:.0f}')
        g.make_action(IDLE, 2)
        for _ in range(60):
            err = wrap(pose[2] - g.get_game_variable(V.ANGLE))
            if abs(err) < 1:
                break
            b = [0] * N; b[4] = -max(-9, min(9, err))
            g.make_action(b, 1)
        g.make_action(IDLE, 3)
        now = self.pose()
        return float(np.hypot(now[0] - pose[0], now[1] - pose[1])), float(abs(wrap(now[2] - pose[2])))

    def step(self, b, tics=1):
        self.game.make_action(b, tics)
        self.tics += tics

    def save(self):
        self.game.save(self.path)

    def finished(self):
        """True once the level has been left (a use press on an exit switch ends the engine's episode)."""
        return self.game.is_episode_finished()

    def restore(self):
        """Back to the saved state. The engine repeats the last action for two tics on a load and ignores movement
        keys held across it, so an idle tic is issued first: the restored state is the saved one plus two idle tics."""
        if self.finished():                         # a simulated rollout left the level
            self.game.new_episode()
        self.game.make_action(IDLE, 1)
        self.game.load(self.path)

    def close(self):
        self.game.close()


# ---------------------------------------------------------------- pairs
def draw_pairs(split):
    """Start and goal poses k tics apart in one episode, each checked by warping in the no-monsters game."""
    out = []
    sources = [(n, d, False) for n, d in TRAIN.items()] + ([] if split.startswith('dev') else [(n, d, True) for n, d in CROSS.items()])
    for i, (name, data_dir, cross) in enumerate(sources):
        actions, variables, episode = probe.load(name, data_dir)
        s = Source(name, data_dir, cross)
        lo, hi = (0, len(episode)) if cross else probe.split(len(episode), {'dev': 'train', 'deva': 'a', 'test': 'b', 'test2': 'b'}[split])
        rng = np.random.default_rng({'dev': 500, 'deva': 700, 'test': 900, 'test2': 1100}[split] + i)
        want = 20 if split.startswith('dev') else PER_SOURCE['cross' if cross else 'train']
        env = Env(name.split('_')[0], 'pairs')
        used = {p['t'] for p in json.loads((ROOT / 'results/j3_pairs_test.json').read_text()) if p['source'] == name} if split == 'test2' else set()
        got = tried = 0
        while got < want and tried < want * 40:
            tried += 1
            t = int(rng.integers(lo, hi - K_RANGE[1])); k = int(rng.integers(K_RANGE[0], K_RANGE[1] + 1))
            if t in used or episode[t] != episode[t + k] or not s.moving[t] or pose_distance(variables[t, :3], variables[t + k, :3]) <= 1:
                continue
            env.reset()
            miss_goal = env.goto(variables[t + k, :3]); miss_start = env.goto(variables[t, :3])
            if max(miss_goal[0], miss_start[0]) > WARP_POS or max(miss_goal[1], miss_start[1]) > WARP_ANG:
                continue
            out.append({'source': name, 'map': name.split('_')[0], 'cross': cross, 't': t, 'k': k, 'episode': int(episode[t]),
                        'start': [float(v) for v in variables[t, :3]], 'goal': [float(v) for v in variables[t + k, :3]],
                        'start_distance': float(np.hypot(*(variables[t + k, :2] - variables[t, :2])))})
            got += 1
        env.close()
        print(f'{name}: {got} pairs from {tried} draws', flush=True)
    return out


# ---------------------------------------------------------------- models
class Models:
    """The encoder and the two rollout graphs (fp16 Core ML on the GPU), built once."""

    def __init__(self, arm, head=False):
        ck = torch.load(RUN / 'model_last.pt', map_location='cpu', weights_only=True)
        self.mean, self.std = ck['mean'].numpy(), ck['std'].numpy()
        self.encoder = coreml_cache.load(RUN / 'coreml/encoder_fp16.mlpackage', 'CPU_AND_GPU')
        self.rollout = None
        if arm == 'A':
            self.rollout = coreml_cache.load(RUN / 'coreml/rollout_fp16.mlpackage', 'CPU_AND_GPU')
        elif arm in ('B', 'C', 'arrive'):
            self.rollout = coreml_cache.load(export_head_rollout(ck, arm), 'CPU_AND_GPU')
        elif arm == 'oracle_C':                     # J4's ceiling: the head on encoded real frames
            self.head = head_rollout_module(ck, 'C').head
        if head:                                    # B's head in torch, for comparing the current frame with the goal frame
            self.head = head_rollout_module(ck, 'B').head
            self.arrive = head_rollout_module(ck, 'arrive').head if (RUN / 'arrivehead.pt').exists() else None

    def encode(self, frame):
        x = np.ascontiguousarray(frame.transpose(2, 0, 1)[None]).astype(np.float32) / 255
        return (self.encoder.predict({'frame': x})['tokens'] - self.mean) / self.std        # [1, 48, 384]


class HeadRollout(torch.nn.Module):
    """Arm B as one graph: roll the predictor, then the cost head on (final predicted tokens, goal tokens)."""

    def __init__(self, predictor, head, steps):
        super().__init__()
        self.predictor, self.head, self.steps = predictor, head, steps

    def forward(self, z, actions, goal):
        z = z.expand(actions.shape[0], -1, -1, -1)
        for s in range(self.steps):
            nxt = self.predictor(z, actions[:, s])
            z = torch.cat([z[:, 1:], nxt.unsqueeze(1)], 1)
        return self.head(z[:, -1], goal.expand(actions.shape[0], -1, -1))


class PlainHead(torch.nn.Module):
    """The cost head's forward pass in plain operations (Core ML cannot convert nn.TransformerEncoder's fast path);
    the same weights, checked against the original in export_head_rollout."""

    def __init__(self, head):
        super().__init__()
        self.h = head

    def forward(self, frame, goal):
        x = self.h.token(torch.cat([frame, goal], 1)) + self.h.pos
        for layer in self.h.body.layers:
            y = layer.norm1(x)
            b, n, d = y.shape
            heads = layer.self_attn.num_heads
            q, k, v = torch.nn.functional.linear(y, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, -1)
            q, k, v = (t.reshape(b, n, heads, d // heads).transpose(1, 2) for t in (q, k, v))
            att = torch.softmax(q @ k.transpose(-1, -2) / (d // heads) ** 0.5, -1)
            x = x + layer.self_attn.out_proj((att @ v).transpose(1, 2).reshape(b, n, d))
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return self.h.out(x.mean(1))[:, 0]


HEADS = {'B': ('costhead.pt', 'rollout_head_fp16.mlpackage'), 'C': ('costhead_c.pt', 'rollout_head_c_fp16.mlpackage'),
         'arrive': ('arrivehead.pt', 'rollout_head_arrive_fp16.mlpackage')}


def head_rollout_module(ck, arm='B'):
    predictor = Predictor(TOKENS, 384, CONTEXT, CHUNK); predictor.load_state_dict(ck['model'])
    head = CostHead(); head.load_state_dict(torch.load(RUN / HEADS[arm][0], map_location='cpu', weights_only=True)['head'])
    plain = PlainHead(head.eval())
    with torch.no_grad():
        a, b = torch.randn(8, TOKENS, 384), torch.randn(8, TOKENS, 384)
        assert torch.allclose(plain(a, b), head(a, b), atol=1e-4), 'plain head differs from the trained head'
    return HeadRollout(predictor.eval(), plain, ROLL).eval()


def export_head_rollout(ck, arm='B'):
    from jepa.j2 import export
    shapes = {'z': (1, CONTEXT, TOKENS, 384), 'actions': (SAMPLES, ROLL, CHUNK * 8), 'goal': (1, TOKENS, 384)}
    return export(head_rollout_module(ck, arm), shapes, 'cost', RUN / 'coreml' / HEADS[arm][1], 'fp16')


# ---------------------------------------------------------------- planner
class Cem:
    """Cross-entropy search over ROLL primitives; the best sequence so far is always one of the samples."""

    def __init__(self, rng):
        self.rng = rng
        self.probs = np.full((ROLL, P), 1.0 / P)
        self.best = None

    def plan(self, cost_fn):
        best_cost = np.inf
        for _ in range(ITERATIONS):
            seqs = np.stack([self.rng.choice(P, SAMPLES, p=self.probs[s]) for s in range(ROLL)], 1)     # [SAMPLES, ROLL]
            if self.best is not None:
                seqs[0] = self.best
            costs = np.asarray(cost_fn(seqs), np.float64)
            order = np.argsort(costs)
            if costs[order[0]] < best_cost or self.best is None:
                best_cost, self.best = costs[order[0]], seqs[order[0]].copy()
            freq = np.stack([np.bincount(seqs[order[:ELITE], s], minlength=P) for s in range(ROLL)]) / ELITE
            self.probs = (1 - SMOOTH) * freq + SMOOTH / P
        plan = self.best.copy()
        # warm start for the next call: shift by the executed steps, pad with uniform / idle
        self.probs = np.concatenate([self.probs[EXECUTE:], np.full((EXECUTE, P), 1.0 / P)])
        self.best = np.concatenate([plan[EXECUTE:], np.zeros(EXECUTE, plan.dtype)])
        return plan


# ---------------------------------------------------------------- episodes
class Track:
    def __init__(self, env, goal):
        self.env, self.goal, self.ever, self.tics = env, goal, False, 0
        self.pose, self.left = env.pose(), False    # the last pose inside the level; left = the agent ended the level

    def step(self, b, tics=1):
        for _ in range(tics):
            if self.tics >= EPISODE_TICS:
                return False
            self.env.step(b)
            self.tics += 1
            if self.env.finished():                 # leaving the level ends the episode as a failure
                self.left = True
                return False
            self.pose = self.env.pose()
            self.ever = self.ever or pose_distance(self.pose, self.goal) <= 1
        return self.tics < EPISODE_TICS

    def result(self):
        pose = self.pose
        return {'success': bool(not self.left and pose_distance(pose, self.goal) <= 1), 'ever': bool(self.ever), 'left_level': self.left,
                'final_position_error': float(np.hypot(pose[0] - self.goal[0], pose[1] - self.goal[1])),
                'final_angle_error': float(abs(wrap(pose[2] - self.goal[2]))), 'tics': self.tics}


def setup(env, pair):
    env.reset()
    env.goto(pair['goal'])
    goal_frame = env.frame()
    env.goto(pair['start'])
    return goal_frame


def run_model(env, pair, models, rng):
    goal_frame = setup(env, pair)
    goal = models.encode(goal_frame)
    track = Track(env, pair['goal'])
    frames = [env.frame()]
    for _ in range(FILL_TICS):                      # idle tics to fill the context (not counted in the episode)
        env.step(IDLE); frames.append(env.frame())
    cem, plan_ms = Cem(rng), []
    alive = True
    while alive:
        t0 = time.perf_counter()
        z = np.stack([models.encode(frames[-1 - (CONTEXT - 1 - i) * CHUNK])[0] for i in range(CONTEXT)])[None].astype(np.float32)
        plan = cem.plan(lambda seqs: models.rollout.predict({'z': z, 'actions': ACTION_TABLE[seqs], 'goal': goal.astype(np.float32)})['cost'])
        plan_ms.append((time.perf_counter() - t0) * 1e3)
        for prim in plan[:EXECUTE]:
            for _ in range(CHUNK):
                alive = track.step(buttons(prim))
                if not alive:
                    break
                frames.append(env.frame())
            if not alive:
                break
    return {**track.result(), 'plan_ms_median': float(np.median(plan_ms)), 'plan_ms_p95': float(np.percentile(plan_ms, 95))}


def goal_candidates(memory, z, n, apart=128.0):
    """The memory nodes most like the frame, best first, no two within `apart` units of each other."""
    out = []
    for node in np.argsort(memory.distance_to(z))[:2000]:
        if all(np.hypot(*(memory.pose[node, :2] - memory.pose[o, :2])) > apart for o in out):
            out.append(int(node))
            if len(out) == n:
                break
    return out


def run_subgoal(env, pair, models, rng, memory, cfg):
    """Arm D (J4, second design): plan towards a memory frame a short way along the route to the goal's place."""
    goal_frame = setup(env, pair)
    goal = models.encode(goal_frame).astype(np.float32)
    candidates = goal_candidates(memory, goal[0], 5)
    goal_node = candidates[0]
    to_goal, nxt = memory.routes_to(goal_node)
    track = Track(env, pair['goal'])
    frames = [env.frame()]
    for _ in range(FILL_TICS):
        env.step(IDLE); frames.append(env.frame())
    cem, plan_ms, here, used_goal, jumps, lost, holds = Cem(rng), [], None, 0, 0, 0, 0
    trace, stopped, stops = [], False, 0
    goal_t = torch.from_numpy(goal)
    alive = True
    while alive:
        t0 = time.perf_counter()
        z = np.stack([models.encode(frames[-1 - (CONTEXT - 1 - i) * CHUNK])[0] for i in range(CONTEXT)])[None].astype(np.float32)
        d = memory.distance_to(z[0, -1])
        best = int(d.argmin())
        if here is not None:                        # track: stay near the last place unless a node elsewhere is clearly better
            local = memory.near(memory.pose[here, :2], cfg['radius'])
            near_best = int(local[d[local].argmin()])
            if d[best] < cfg['jump'] * d[near_best]:
                jumps += best not in local
            else:
                best = near_best
        here = best
        target = goal
        if not np.isfinite(to_goal[here]):
            lost += 1
        elif to_goal[here] > cfg['ahead']:
            node = here
            while to_goal[here] - to_goal[node] < cfg['ahead'] and node != goal_node:
                node = int(nxt[node])
            target = memory.lat[node].float().cpu().numpy()[None]
        used_goal += target is goal
        hold = bool(to_goal[here] <= cfg.get('hold', -1))      # arrived, by the memory: idle until the next replan
        if cfg.get('stop') is not None:             # arrived, by sight: the frame matches the goal frame; stay until it clearly does not
            with torch.no_grad():
                sight = float(models.arrive(torch.from_numpy(z[0, -1:]), goal_t)[0])
            stopped = sight <= cfg['stop'] or (stopped and sight <= cfg.get('release', float('inf')))
            stops += stopped
            hold = hold or stopped
        holds += hold
        if cfg.get('trace'):                        # for analysis only: the true pose is never used by the agent
            now = env.pose()
            with torch.no_grad():
                head = float(models.head(torch.from_numpy(z[0, -1:]), goal_t)[0])
                arrive = float(models.arrive(torch.from_numpy(z[0, -1:]), goal_t)[0])
            trace.append({'tic': track.tics, 'pose_distance': float(pose_distance(now, pair['goal'])), 'mse_goal': float(((z[0, -1] - goal[0]) ** 2).mean()),
                          'head_goal': head, 'arrive_goal': arrive, 'route': float(to_goal[here]), 'place_error': float(pose_distance(memory.pose[here], now)), 'hold': hold})
        plan = cem.plan(lambda seqs: models.rollout.predict({'z': z, 'actions': ACTION_TABLE[seqs], 'goal': target})['cost'])
        plan_ms.append((time.perf_counter() - t0) * 1e3)
        for prim in plan[:EXECUTE]:
            for _ in range(CHUNK):
                alive = track.step(IDLE if hold else buttons(prim))
                if not alive:
                    break
                frames.append(env.frame())
            if not alive:
                break
    found = memory.pose[goal_node]
    return {**track.result(), 'plan_ms_median': float(np.median(plan_ms)), 'plan_ms_p95': float(np.percentile(plan_ms, 95)),
            'goal_found': bool(pose_distance(found, pair['goal']) <= 1), 'goal_place_error': float(np.hypot(found[0] - pair['goal'][0], found[1] - pair['goal'][1])),
            'replans': len(plan_ms), 'replans_on_goal_frame': int(used_goal), 'jumps': int(jumps), 'holds': int(holds), 'stops': int(stops), 'replans_off_the_graph': int(lost),
            'candidates_found': [bool(pose_distance(memory.pose[c], pair['goal']) <= 1) for c in candidates], **({'trace': trace} if trace else {})}


def run_oracle(env, pair, models, rng, cost_kind):
    goal_frame = setup(env, pair)
    goal = models.encode(goal_frame) if cost_kind in ('latent', 'C', 'model') else None
    track = Track(env, pair['goal'])
    cem = Cem(rng)

    def cost_fn(seqs):
        costs, seen = np.empty(len(seqs)), {}
        for i, seq in enumerate(seqs):
            key = tuple(int(v) for v in seq)
            if key not in seen:
                env.restore()
                for prim in seq:
                    env.game.make_action(buttons(prim), CHUNK)
                if env.finished():                  # this sequence leaves the level
                    seen[key] = float('inf')
                elif cost_kind == 'pose':
                    seen[key] = pose_distance(env.pose(), pair['goal'])
                elif cost_kind == 'model':            # J12: the model's own cost between two of its latents
                    seen[key] = float(models.cost(models.encode(env.frame()), goal))
                elif cost_kind == 'C':
                    with torch.no_grad():
                        seen[key] = float(models.head(torch.from_numpy(models.encode(env.frame())).float(), torch.from_numpy(goal).float())[0])
                else:
                    seen[key] = float(((models.encode(env.frame()) - goal) ** 2).mean())
            costs[i] = seen[key]
        return costs
    alive = True
    while alive:
        env.save()
        plan = cem.plan(cost_fn)
        env.restore()
        alive = track.step(IDLE, 2)                 # the two idle tics every restore costs, counted in the episode
        for prim in plan[:EXECUTE]:
            if not alive:
                break
            alive = track.step(buttons(prim), CHUNK)
    return track.result()


def run_random(env, pair, rng):
    setup(env, pair)
    track = Track(env, pair['goal'])
    py = random.Random(int(rng.integers(1 << 30)))
    alive = True
    while alive:
        b = random_pattern(py)
        b[5] = 0                                    # no attack
        for i in range(7, N):
            b[i] = 0                                # no weapon change
        alive = track.step(b, py.randint(3, 20))
    return track.result()


def run_replay(env, pair, actions):
    """The recorded actions from the start pose for k tics, open loop; read at the end of the replay."""
    setup(env, pair)
    track = Track(env, pair['goal'])
    for a in actions[pair['t']:pair['t'] + pair['k']]:
        b = [0] * N
        b[0], b[1], b[2], b[3], b[6] = (int(a[0] > 0), int(a[1] > 0), int(a[2] > 0), int(a[3] > 0), int(a[5] > 0))
        b[4] = float(-a[6] * 10)
        track.step(b)
    return track.result()


def run(arm, split, limit=None, resume=False, cfg=None, tag=None):
    pairs = json.loads((ROOT / f'results/j3_pairs_{split}.json').read_text())
    if arm.startswith('oracle'):                    # the first ORACLE_PER_SOURCE pairs of every source
        count, keep = {}, []
        for p in pairs:
            count[p['source']] = count.get(p['source'], 0) + 1
            if count[p['source']] <= ORACLE_PER_SOURCE:
                keep.append(p)
        pairs = keep
    if arm == 'replay':
        pairs = [p for p in pairs if p['source'].endswith('random')]
    if limit:
        pairs = pairs[:limit]
    models = Models(cfg['cost'] if arm == 'D' else arm, head=arm == 'D') if arm in ('A', 'B', 'C', 'D', 'oracle_latent', 'oracle_C') else None
    out_path = ROOT / f'results/j3_{split}_{arm}{"_" + tag if tag else ""}.json'
    memories = {}
    envs, recorded, rows, t0 = {}, {}, [], time.time()
    if resume and out_path.exists():                # episodes are independent and seeded per pair
        rows = json.loads(out_path.read_text())['episodes']
    for i, pair in enumerate(pairs):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = Env(pair['map'], f'{split}_{arm}')
        env = envs[pair['map']]
        rng = np.random.default_rng([7, pair['t'], pair['k']])
        if arm in ('A', 'B', 'C'):
            row = run_model(env, pair, models, rng)
        elif arm == 'D':
            from jepa.memory import Memory
            if 'episode' not in pair:               # J3's test pairs were drawn before the field was written
                if pair['source'] not in recorded:
                    recorded[pair['source']] = probe.load(pair['source'], CROSS.get(pair['source'], ROOT / 'ext/data'))[2]
                pair['episode'] = int(recorded[pair['source']][pair['t']])
            key = (pair['map'], pair['source'], pair['episode']) if pair['cross'] else (pair['map'],)
            if key not in memories:
                if pair['cross']:                   # one at a time on MAP04/06: the pair's own episode is left out
                    memories.clear(); gc.collect(); torch.mps.empty_cache()
                memories[key] = Memory(pair['map'], exclude=key[1:] if pair['cross'] else None)
            row = run_subgoal(env, pair, models, rng, memories[key], cfg)
            torch.mps.empty_cache()                 # without this the process grew to 34 GB over 80 episodes
        elif arm.startswith('oracle'):
            row = run_oracle(env, pair, models, rng, arm.split('_')[1])
        elif arm == 'random':
            row = run_random(env, pair, rng)
        else:
            if pair['source'] not in recorded:
                recorded[pair['source']] = probe.load(pair['source'], CROSS.get(pair['source'], ROOT / 'ext/data'))[0]
            row = run_replay(env, pair, recorded[pair['source']])
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row})
        if (i + 1) % 10 == 0 or i + 1 == len(pairs):
            done = [r['success'] for r in rows]
            print(f'{arm} {split}: {i + 1}/{len(pairs)} episodes, success {np.mean(done):.3f}, ever {np.mean([r["ever"] for r in rows]):.3f}, '
                  f'{time.time() - t0:.0f} s', flush=True)
            out_path.write_text(json.dumps({'arm': arm, 'split': split, 'config': cfg, 'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


# ---------------------------------------------------------------- summary
def rate(rows, key='success'):
    return round(float(np.mean([r[key] for r in rows])), 3) if rows else None


def paired(a, b, rng, n=10000):
    """Mean difference in success a - b over shared pairs, with a bootstrap 95 % interval."""
    kb = {(r['source'], r['t']): r['success'] for r in b}
    d = np.array([float(r['success']) - float(kb[(r['source'], r['t'])]) for r in a if (r['source'], r['t']) in kb])
    boot = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {'n': int(len(d)), 'difference': round(float(d.mean()), 3), 'low': round(float(np.percentile(boot, 2.5)), 3),
            'high': round(float(np.percentile(boot, 97.5)), 3)}


def summary(split):
    arms = {}
    for arm in ('A', 'B', 'random', 'oracle_latent', 'oracle_pose', 'replay'):
        path = ROOT / f'results/j3_{split}_{arm}.json'
        if path.exists():
            arms[arm] = json.loads(path.read_text())['episodes']
    rng = np.random.default_rng(0)
    out = {'what': f'J3 (docs/PREREG.md), split {split}: success = within 64 units and 30 degrees of the goal at the last tic', 'groups': {}}
    oracle_keys = {(r['source'], r['t']) for r in arms.get('oracle_pose', arms.get('oracle_latent', []))}
    for group, cross in (('map01_03', False), ('map04_06', True)):
        g = {}
        for arm, rows in arms.items():
            rows = [r for r in rows if r['cross'] == cross]
            if not rows:
                continue
            g[arm] = {'episodes': len(rows), 'success': rate(rows), 'ever_within': rate(rows, 'ever'),
                      'median_final_position_error': round(float(np.median([r['final_position_error'] for r in rows])), 1),
                      'on_oracle_subset': rate([r for r in rows if (r['source'], r['t']) in oracle_keys]),
                      'by_start_distance': {label: rate([r for r in rows if lo <= r['start_distance'] < hi])
                                            for label, lo, hi in (('under_256', 0, 256), ('256_to_512', 256, 512), ('over_512', 512, 1e9))},
                      'by_k': {label: rate([r for r in rows if lo <= r['k'] < hi]) for label, lo, hi in (('70_to_104', 70, 105), ('105_to_139', 105, 140), ('140_to_175', 140, 176))},
                      'by_source': {s: rate([r for r in rows if r['source'] == s]) for s in sorted({r['source'] for r in rows})}}
            if 'plan_ms_median' in rows[0]:
                g[arm]['plan_ms_median'] = round(float(np.median([r['plan_ms_median'] for r in rows])), 1)
                g[arm]['plan_ms_p95'] = round(float(np.median([r['plan_ms_p95'] for r in rows])), 1)
        sel = lambda arm: [r for r in arms.get(arm, []) if r['cross'] == cross]
        for a, b in (('A', 'random'), ('B', 'random'), ('B', 'A'), ('oracle_pose', 'random'), ('oracle_latent', 'random')):
            if sel(a) and sel(b):
                g[f'{a}_minus_{b}'] = paired(sel(a), sel(b), rng)
        model_arms = [a for a in ('A', 'B') if a in g]
        if model_arms and 'random' in g:
            best = max(model_arms, key=lambda a: g[a]['success'])
            diff = g[f'{best}_minus_random']
            passed = g[best]['success'] >= 0.25 and g[best]['success'] >= 2 * g['random']['success'] and diff['low'] > 0
            g['better_arm'] = best
            g['reading'] = 'pass' if passed else 'fail' if diff['low'] <= 0 else 'weak'
        out['groups'][group] = g
    print(json.dumps(out, indent=1), flush=True)
    (ROOT / f'results/j3_{split}_summary.json').write_text(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['pairs', 'run', 'summary'])
    p.add_argument('--split', default='dev', choices=['dev', 'deva', 'test', 'test2'])
    p.add_argument('--arm', choices=['A', 'B', 'C', 'D', 'random', 'oracle_latent', 'oracle_pose', 'oracle_C', 'replay'])
    p.add_argument('--limit', type=int)
    p.add_argument('--config', type=Path)
    p.add_argument('--cost', default='A', choices=['A', 'B', 'C', 'arrive'])
    p.add_argument('--stop', type=float)
    p.add_argument('--release', type=float, default=float('inf'))
    p.add_argument('--ahead', type=float, default=24)
    p.add_argument('--radius', type=float, default=192)
    p.add_argument('--jump', type=float, default=0.7)
    p.add_argument('--hold', type=float, default=-1)
    p.add_argument('--trace', action='store_true')
    p.add_argument('--tag')
    p.add_argument('--resume', action='store_true', help='continue an interrupted arm from its results file')
    a = p.parse_args()
    SAVE.mkdir(parents=True, exist_ok=True)
    if a.command == 'pairs':
        (ROOT / f'results/j3_pairs_{a.split}.json').write_text(json.dumps(draw_pairs(a.split), indent=1))
    elif a.command == 'run':
        cfg = None
        if a.arm == 'D':                            # frozen settings come from results/j4_subgoal_config.json; flags are for development
            cfg = json.loads(a.config.read_text())['settings'] if a.config else {'cost': a.cost, 'ahead': a.ahead, 'radius': a.radius, 'jump': a.jump, 'hold': a.hold, 'trace': a.trace, 'stop': a.stop, 'release': a.release}
        run(a.arm, a.split, a.limit, a.resume, cfg, a.tag)
    else:
        summary(a.split)


if __name__ == '__main__':
    main()
