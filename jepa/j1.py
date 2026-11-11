"""J1 (stage 2): read the displacement probe on the predictor's latents (docs/PREREG.md).

    ext/venv/bin/python -m jepa.j1 --run ext/runs/pred1            # part b and MAP04/06 -> results/j1_pred1.json

The two readouts (4 and 8 tics) are trained on true latent pairs from the training split and kept beside the
checkpoint; the predictor is then rolled nine steps from true context on each window.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from jepa import probe
from jepa.model import Predictor
from jepa.stage1 import CROSS, TRAIN, AttnHead, Source
from jepa.train import CHUNK, CONTEXT, DEVICE, TOKENS, rollout

ROOT = Path(__file__).resolve().parents[1]
STEPS_AHEAD = 9          # 36 tics
N_WINDOWS = 5000
READOUT_STEPS, READOUT_LR, READOUT_BATCH = 15000, 3e-4, 512


def norm(z, mean, std):
    return (torch.from_numpy(z).to(DEVICE).float() - mean) / std


def train_readout(k, sources, mean, std, path, log):
    if path.exists():
        ck = torch.load(path, map_location=DEVICE, weights_only=True)
        head = AttnHead().to(DEVICE); head.load_state_dict(ck['head'])
        return head.eval(), ck['scale'].to(DEVICE)
    rng = np.random.default_rng(100 + k)
    torch.manual_seed(100 + k)
    pools = [s.starts('train', k) for s in sources]
    weights = np.array([len(p) for p in pools], np.float64); weights /= weights.sum()
    scale = torch.from_numpy(np.concatenate([probe.displacement(s.variables, p[::50], k) for s, p in zip(sources, pools)])
                             .std(0).astype(np.float32)).to(DEVICE)
    head = AttnHead().to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), READOUT_LR)
    t0 = time.time()
    for step in range(READOUT_STEPS):
        za, zb, ys = [], [], []
        for s, p, c in zip(sources, pools, rng.multinomial(READOUT_BATCH, weights)):
            if c:
                t = p[rng.integers(0, len(p), c)]
                za.append(s.z(t)); zb.append(s.z(t + k)); ys.append(probe.displacement(s.variables, t, k))
        y = torch.from_numpy(np.concatenate(ys).astype(np.float32)).to(DEVICE) / scale
        loss = nn.functional.smooth_l1_loss(head(norm(np.concatenate(za), mean, std), norm(np.concatenate(zb), mean, std)), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 3000 == 0 or step == READOUT_STEPS - 1:
            log(f'  readout k={k} step {step} loss {loss.item():.4f} {time.time() - t0:.0f} s')
    torch.save({'head': head.state_dict(), 'scale': scale.cpu(), 'k': k}, path)
    return head.eval(), scale


def chain(steps):
    """Compose per-step (forward, left, turn) readings [n, B, 3] into one displacement in the first frame's heading."""
    pos = np.zeros((steps.shape[1], 2)); heading = np.zeros(steps.shape[1])
    for d in steps:
        pos += probe.rot(d[:, :2], heading)
        heading += d[:, 2]
    return np.concatenate([pos, probe.wrap(heading)[:, None]], 1)


def summarise(pred, target):
    pos, ang = probe.errors(pred, target)
    return {'pos_mean': round(float(pos.mean()), 2), 'pos_median': round(float(np.median(pos)), 2), 'angle_mean': round(float(ang.mean()), 2)}


@torch.no_grad()
def read_source(s, part, model, heads, mean, std, w_dr, w_ph, rng):
    lo, hi = (0, len(s.episode)) if s.cross else probe.split(len(s.episode), part)
    t = probe.starts(s.episode, lo, hi, STEPS_AHEAD * CHUNK, history=(CONTEXT - 1) * CHUNK)
    t = t[s.moving[t]]
    t = np.sort(rng.choice(t, min(N_WINDOWS, len(t)), replace=False))
    offsets = np.arange(-(CONTEXT - 1), STEPS_AHEAD + 1) * CHUNK
    acts = np.stack([s.actions[t + i] for i in range(STEPS_AHEAD * CHUNK)], 1).reshape(len(t), STEPS_AHEAD, CHUNK * 8).astype(np.float32)
    perm = rng.permutation(len(t))
    (h4, s4), (h8, s8) = heads[4], heads[8]
    out = {name: [] for name in ('pred4', 'true4', 'shuf4', 'pred8', 'true8', 'shuf8', 'mse_model', 'mse_copy', 'mse_shuf')}
    for i in range(0, len(t), 250):
        idx = (t[i:i + 250, None] + offsets[None]).reshape(-1)
        z = norm(s.z(idx).reshape(-1, len(offsets), TOKENS, 384), mean, std)
        true = z[:, CONTEXT - 1:]                                   # true latents at t, t+4, .. t+36
        # float32: by step 12,000 of pred1 the half-precision forward pass overflowed to NaN on some windows
        pred = rollout(model, z, torch.from_numpy(acts[i:i + 250]).to(DEVICE), STEPS_AHEAD)
        shuf = rollout(model, z, torch.from_numpy(acts[perm[i:i + 250]]).to(DEVICE), STEPS_AHEAD)
        for name, seq in (('pred', pred), ('shuf', shuf), ('true', true[:, 1:])):
            frames = torch.cat([true[:, :1], seq], 1)             # the first frame is always the true one
            out[name + '4'].append(torch.stack([h4(frames[:, j], frames[:, j + 1]) * s4 for j in range(STEPS_AHEAD)]).cpu().numpy())
            out[name + '8'].append((h8(frames[:, 0], frames[:, 2]) * s8).cpu().numpy())
        out['mse_model'].append(((pred - true[:, 1:]) ** 2).mean((2, 3)).cpu().numpy())
        out['mse_shuf'].append(((shuf - true[:, 1:]) ** 2).mean((2, 3)).cpu().numpy())
        out['mse_copy'].append(((true[:, :1] - true[:, 1:]) ** 2).mean((2, 3)).cpu().numpy())
    steps4 = {name: np.concatenate(out[name + '4'], 1) for name in ('pred', 'true', 'shuf')}
    row = {'windows': int(len(t))}
    for label, n in (('8_tics', None), ('16_tics_chained', 4), ('36_tics_chained', 9)):
        k = 8 if n is None else n * CHUNK
        target = probe.displacement(s.variables, t, k)
        methods = {'copy_last': np.zeros_like(target), 'dead_reckoning': probe.dead_reckon(w_dr, s.actions, t, k),
                   'physics': probe.physics_reckon(w_ph, s.actions, s.variables, t, k)}
        for name, key in (('predictor', 'pred'), ('ceiling_true_latents', 'true'), ('predictor_shuffled_actions', 'shuf')):
            methods[name] = np.concatenate(out[key + '8']) if n is None else chain(steps4[key][:n])
        row[label] = {m: summarise(p, target) for m, p in methods.items()}
    for name in ('mse_model', 'mse_copy', 'mse_shuf'):
        row[name + '_per_step'] = [round(float(v), 4) for v in np.concatenate(out[name]).mean(0)]
    return row


def verdict(rows):
    """The pre-registered lines on the average of the given sources."""
    def avg(label, method):
        return float(np.mean([r[label][method]['pos_mean'] for r in rows.values()]))
    r8 = avg('8_tics', 'predictor') / avg('8_tics', 'copy_last')
    beats = sum(r['8_tics']['predictor']['pos_mean'] < r['8_tics']['physics']['pos_mean'] for r in rows.values())
    r16 = avg('16_tics_chained', 'predictor') / avg('16_tics_chained', 'copy_last')
    r16_phys = avg('16_tics_chained', 'predictor') / avg('16_tics_chained', 'physics')
    shuffled = avg('8_tics', 'predictor_shuffled_actions') / avg('8_tics', 'predictor')
    lines = {'8_tics_ratio_to_copy_last': round(r8, 3), '8_tics_sources_below_physics': f'{beats}/{len(rows)}',
             '16_tics_ratio_to_copy_last': round(r16, 3), '16_tics_ratio_to_physics': round(r16_phys, 3),
             'shuffled_action_ratio': round(shuffled, 3)}
    need = max(1, round(len(rows) * 4 / 6))
    passed = r8 <= 0.65 and beats >= need and r16 <= 0.75 and r16_phys <= 1.0 and shuffled >= 1.5
    failed = r8 >= 1.0 or shuffled < 1.1
    lines['reading'] = 'pass' if passed else 'fail' if failed else 'weak'
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--part', default='b', choices=['a', 'b'])
    a = p.parse_args()

    def log(msg):
        print(msg, flush=True)
    ck = torch.load(a.run / 'model_last.pt', map_location=DEVICE, weights_only=True)
    mean, std = ck['mean'].to(DEVICE), ck['std'].to(DEVICE)
    model = Predictor(TOKENS, 384, CONTEXT, CHUNK).to(DEVICE); model.load_state_dict(ck['model']); model.eval()
    train = [Source(n, d, False) for n, d in TRAIN.items()]
    cross = [Source(n, d, True) for n, d in CROSS.items()]
    heads = {k: train_readout(k, train, mean, std, a.run / f'readout_k{k}.pt', log) for k in (4, 8)}
    w_dr, w_ph = probe.fit_dead_reckoning(probe.SOURCES), probe.fit_physics(probe.SOURCES)
    rng = np.random.default_rng(7)
    rows = {}
    for s in train + cross:
        rows[s.name] = read_source(s, a.part, model, heads, mean, std, w_dr, w_ph, rng)
        for label in ('8_tics', '16_tics_chained', '36_tics_chained'):
            log(f"{s.name:13s} {label:16s} " + ' '.join(f"{m} {v['pos_mean']:.1f}/{v['angle_mean']:.1f}" for m, v in rows[s.name][label].items()))
        log(f"{s.name:13s} latent mse per step: model {rows[s.name]['mse_model_per_step']} copy {rows[s.name]['mse_copy_per_step']}")
    result = {'what': f'J1 (docs/PREREG.md): probe on predicted latents, run {a.run.name}, step {ck["step"]}, part {a.part} and MAP04/06',
              'cells': 'mean position error (map units) / mean angle error (degrees)',
              'map01_03': verdict({n: rows[n] for n in TRAIN}), 'map04_06': verdict({n: rows[n] for n in CROSS}), 'sources': rows}
    log(json.dumps({'map01_03': result['map01_03'], 'map04_06': result['map04_06']}, indent=1))
    name = f'j1_{a.run.name}.json' if a.part == 'b' else f'j1_{a.run.name}_part_a.json'
    (ROOT / 'results' / name).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
