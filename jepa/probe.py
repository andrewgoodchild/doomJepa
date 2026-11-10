"""J1 targets and model-free baselines: displacement in the player's frame, copy-last and dead reckoning.

The J1 probe reads (forward, sideways, turn) between a frame and the one `k` tics later. This file has the targets
and the two baselines that need no model, so their errors are known before any pass line is written:

  copy-last       predicts zero displacement.
  dead reckoning  a per-tic step in the player's frame, fitted by least squares from the last `history` actions
                  (Doom has momentum, so one action is not enough), integrated along the heading given by the turn
                  channel. It knows the actions and nothing about walls.
  physics         Doom's own rule with fitted constants: this tic's step is the last step (turned into the new
                  heading) times a friction factor, plus a thrust that is linear in the action. It starts from the
                  true last step, which the model can also see in its context frames, and then runs blind.

    ext/venv/bin/python -m jepa.probe          # baselines on test part a -> results/j1_baselines.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [f'MAP0{m}_{s}' for m in (1, 2, 3) for s in ('random', 'replay')]
HORIZONS = (1, 8, 35)
HISTORY = 8
WRONG = 32.0   # units: dead reckoning counts as wrong beyond this (a wall, a door or a lift got in the way)


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def load(name, data_dir=ROOT / 'ext/data'):
    meta = np.load(Path(data_dir) / f'meta_{name}.npz')
    return meta['actions'], meta['variables'], meta['episode']


def split(n, part, holdout=0.1):
    """Index range of 'train', 'a' or 'b', as jepa/data.py."""
    cut = int(n * (1 - holdout))
    mid = (cut + n) // 2
    return {'train': (0, cut), 'a': (cut, mid), 'b': (mid, n)}[part]


def ego(dx, dy, angle_deg):
    """World displacement -> (forward, left) in the frame of a player facing angle_deg."""
    r = np.deg2rad(angle_deg)
    return dx * np.cos(r) + dy * np.sin(r), -dx * np.sin(r) + dy * np.cos(r)


def displacement(variables, t, k):
    """Target [len(t), 3]: forward, left (map units) and turn (degrees) from frame t to frame t+k, in t's frame."""
    a, b = variables[t], variables[t + k]
    fwd, left = ego(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1], a[:, 2])
    return np.stack([fwd, left, wrap(b[:, 2] - a[:, 2])], 1)


def starts(episode, lo, hi, k, history=HISTORY):
    """Frames t in [lo, hi) with `history` tics before and k tics after in the same episode and range."""
    t = np.arange(lo + history, hi - k)
    return t[(episode[t - history] == episode[t]) & (episode[t + k] == episode[t])]


def step_features(actions, t, history=HISTORY):
    """The actions of tics t-history+1 .. t (the last is the action taken at t), flattened, plus a constant."""
    rows = np.stack([actions[t - h] for h in range(history - 1, -1, -1)], 1).reshape(len(t), -1)
    return np.concatenate([rows, np.ones((len(t), 1), np.float32)], 1).astype(np.float64)


def fit_dead_reckoning(sources, data_dir=ROOT / 'ext/data'):
    """Least squares from the action history to the next tic's (forward, left, turn), on the training split."""
    xs, ys = [], []
    for name in sources:
        actions, variables, episode = load(name, data_dir)
        t = starts(episode, *split(len(episode), 'train'), 1)
        xs.append(step_features(actions, t)); ys.append(displacement(variables, t, 1))
    w, *_ = np.linalg.lstsq(np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(np.float64), rcond=None)
    return w


def dead_reckon(w, actions, t, k):
    """Integrate the fitted per-tic step over k tics: [len(t), 3] in the frame of t."""
    pos = np.zeros((len(t), 2)); heading = np.zeros(len(t))
    for s in range(k):
        step = step_features(actions, t + s) @ w
        r = np.deg2rad(heading)
        pos[:, 0] += step[:, 0] * np.cos(r) - step[:, 1] * np.sin(r)
        pos[:, 1] += step[:, 0] * np.sin(r) + step[:, 1] * np.cos(r)
        heading += step[:, 2]
    return np.stack([pos[:, 0], pos[:, 1], wrap(heading)], 1)


def rot(v, deg):
    r = np.deg2rad(deg)
    return np.stack([v[:, 0] * np.cos(r) - v[:, 1] * np.sin(r), v[:, 0] * np.sin(r) + v[:, 1] * np.cos(r)], 1)


def physics_features(prev_step, turn_deg, action):
    """The previous tic's step turned into this tic's heading, this tic's action and a constant."""
    return np.concatenate([rot(prev_step, -turn_deg), action, np.ones((len(action), 1))], 1)


def fit_physics(sources, data_dir=ROOT / 'ext/data'):
    xs, ys = [], []
    for name in sources:
        actions, variables, episode = load(name, data_dir)
        t = starts(episode, *split(len(episode), 'train'), 1)
        prev = displacement(variables, t - 1, 1)
        xs.append(physics_features(prev[:, :2], prev[:, 2], actions[t])); ys.append(displacement(variables, t, 1)[:, :2])
    w, *_ = np.linalg.lstsq(np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(np.float64), rcond=None)
    return w


def physics_reckon(w, actions, variables, t, k):
    prev = displacement(variables, t - 1, 1)
    step, turn = prev[:, :2].astype(np.float64), prev[:, 2].astype(np.float64)
    pos = np.zeros((len(t), 2)); heading = np.zeros(len(t))
    for s in range(k):
        step = physics_features(step, turn, actions[t + s].astype(np.float64)) @ w
        pos += rot(step, heading)
        turn = actions[t + s, 6].astype(np.float64) * 10.0
        heading += turn
    return np.stack([pos[:, 0], pos[:, 1], wrap(heading)], 1)


def errors(pred, target):
    pos = np.hypot(pred[:, 0] - target[:, 0], pred[:, 1] - target[:, 1])
    return pos, np.abs(wrap(pred[:, 2] - target[:, 2]))


def summarise(pos, ang):
    return {'n': int(len(pos)), 'pos_mean': round(float(pos.mean()), 2), 'pos_median': round(float(np.median(pos)), 2),
            'angle_mean': round(float(ang.mean()), 2)}


def main(part='a'):
    w = fit_dead_reckoning(SOURCES)
    wp = fit_physics(SOURCES)
    print('physics: friction', np.round(wp[:2], 3).tolist(), 'forward thrust', round(float(wp[2, 0]), 2), flush=True)
    out = {'what': f'J1 model-free baselines on test part {part}: displacement error in map units and degrees',
           'history_tics': HISTORY, 'wrong_beyond_units': WRONG, 'sources': {}}
    for name in SOURCES:
        actions, variables, episode = load(name)
        out['sources'][name] = {}
        for k in HORIZONS:
            t = starts(episode, *split(len(episode), part), k)
            target = displacement(variables, t, k)
            copy = errors(np.zeros_like(target), target)
            dr = errors(dead_reckon(w, actions, t, k), target)
            ph = errors(physics_reckon(wp, actions, variables, t, k), target)
            wrong = ph[0] > WRONG
            row = {'copy_last': summarise(*copy), 'dead_reckoning': summarise(*dr), 'physics': summarise(*ph),
                   'physics_wrong_share': round(float(wrong.mean()), 3)}
            if wrong.any():
                row['where_physics_wrong'] = {'copy_last': summarise(copy[0][wrong], copy[1][wrong]),
                                              'physics': summarise(ph[0][wrong], ph[1][wrong])}
            out['sources'][name][f'{k}_tics'] = row
            print(f"{name:13s} {k:2d} tics  copy-last {row['copy_last']['pos_mean']:7.1f} u {row['copy_last']['angle_mean']:5.1f} deg | "
                  f"dead reckoning {row['dead_reckoning']['pos_mean']:6.1f} u | physics {row['physics']['pos_mean']:6.1f} u "
                  f"(median {row['physics']['pos_median']:5.1f}) {row['physics']['angle_mean']:5.2f} deg | "
                  f"physics wrong by >{WRONG:.0f} u: {row['physics_wrong_share']:.1%}", flush=True)
    (ROOT / 'results/j1_baselines.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
