"""Train the action-conditioned predictor on frozen DINOv2 latents (stage 2).

One sample is eight latents 4 tics apart from one episode: four context frames (t-12 .. t) and four targets
(t+4 .. t+16), with the four action chunks in between. The predictor is rolled four steps from the true context,
feeding its own predictions back, and the loss is the mean squared error to the true latents at every step, in
per-channel normalised latent space. Training uses the training split of MAP01-03 only; part a is watched.

    ext/venv/bin/python -m jepa.train --out ext/runs/pred1 --steps 20000
"""
import argparse
import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from jepa import probe
from jepa.model import Predictor, n_params
from jepa.stage1 import TRAIN, Source

ROOT = Path(__file__).resolve().parents[1]
CONTEXT, CHUNK, ROLL, TOKENS = 4, 4, 4, 48
DEVICE = 'mps'


def window_starts(source, part):
    """Frames t with CONTEXT-1 steps of history and ROLL steps of future inside one moving episode of this part."""
    t = probe.starts(source.episode, *source.ranges[part], ROLL * CHUNK, history=(CONTEXT - 1) * CHUNK)
    return t[source.moving[t]]


def gather(source, t):
    """z [B, CONTEXT+ROLL, 48, 384] float16 at t-12 .. t+16 and action chunks [B, ROLL, CHUNK*8] float32."""
    offsets = np.arange(-(CONTEXT - 1), ROLL + 1) * CHUNK
    idx = (t[:, None] + offsets[None]).reshape(-1)
    z = source.z(idx).reshape(len(t), len(offsets), TOKENS, 384)
    a = np.stack([source.actions[t + i] for i in range(ROLL * CHUNK)], 1).reshape(len(t), ROLL, CHUNK * 8)
    return z, a.astype(np.float32)


class Batches:
    """Random training batches gathered in background threads."""

    def __init__(self, sources, batch, seed, threads=3):
        self.sources, self.batch = sources, batch
        self.pools = [window_starts(s, 'train') for s in sources]
        self.weights = np.array([len(p) for p in self.pools], np.float64); self.weights /= self.weights.sum()
        self.q = queue.Queue(maxsize=8)
        for i in range(threads):
            threading.Thread(target=self._run, args=(np.random.default_rng(seed + i),), daemon=True).start()

    def _run(self, rng):
        while True:
            zs, acts = [], []
            for s, p, c in zip(self.sources, self.pools, rng.multinomial(self.batch, self.weights)):
                if c:
                    z, a = gather(s, p[rng.integers(0, len(p), c)])
                    zs.append(z); acts.append(a)
            self.q.put((np.concatenate(zs), np.concatenate(acts)))

    def next(self):
        return self.q.get()


def fixed_set(sources, part, n, seed):
    rng = np.random.default_rng(seed)
    zs, acts = [], []
    for s in sources:
        p = window_starts(s, part)
        z, a = gather(s, np.sort(rng.choice(p, min(n // len(sources), len(p)), replace=False)))
        zs.append(z); acts.append(a)
    return np.concatenate(zs), np.concatenate(acts)


def rollout(model, z, a, steps=None):
    """z [B, CONTEXT+steps, T, D] normalised (only the context is read), a [B, steps, CHUNK*8] -> [B, steps, T, D]."""
    ctx = z[:, :CONTEXT]
    preds = []
    for i in range(steps or a.shape[1]):
        nxt = model(ctx, a[:, i])
        preds.append(nxt)
        ctx = torch.cat([ctx[:, 1:], nxt.unsqueeze(1)], 1)
    return torch.stack(preds, 1)


def to_norm(z, mean, std):
    return (torch.from_numpy(z).to(DEVICE).float() - mean) / std


@torch.no_grad()
def evaluate(model, z, a, mean, std, batch=256):
    """Per-step normalised MSE of the model, of copy-last and of the model with actions shuffled across the batch."""
    rows = {'model': [], 'copy_last': [], 'shuffled': []}
    perm = torch.from_numpy(np.random.default_rng(0).permutation(len(z)))
    a_all = torch.from_numpy(a)
    for i in range(0, len(z), batch):
        zn = to_norm(z[i:i + batch], mean, std)
        target = zn[:, CONTEXT:]
        rows['model'].append(((rollout(model, zn, a_all[i:i + batch].to(DEVICE)) - target) ** 2).mean((2, 3)).cpu())
        rows['shuffled'].append(((rollout(model, zn, a_all[perm[i:i + batch]].to(DEVICE)) - target) ** 2).mean((2, 3)).cpu())
        rows['copy_last'].append(((zn[:, CONTEXT - 1:CONTEXT] - target) ** 2).mean((2, 3)).cpu())
    return {k: [round(float(x), 4) for x in torch.cat(v).mean(0)] for k, v in rows.items()}


def main():
    global CHUNK, ROLL
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--float32', action='store_true', help='no half precision (pred1 overflowed float16)')
    p.add_argument('--chunk', type=int, default=CHUNK, help='tics a step (J5 top predictor: 16)')
    p.add_argument('--roll', type=int, default=ROLL, help='steps rolled in training')
    p.add_argument('--idm', type=float, default=0.0, help='weight of an inverse-dynamics loss on the predictions (J7)')
    p.add_argument('--stats-from', type=Path, default=None, help='take the latent mean and std from this checkpoint (the rebuild of 2026-12)')
    p.add_argument('--stop-at', type=int, default=None, help='end early at this step, keeping the schedule of --steps')
    a = p.parse_args()
    CHUNK, ROLL = a.chunk, a.roll
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    sources = [Source(n, d, False) for n, d in TRAIN.items()]
    rng = np.random.default_rng(a.seed)
    sample = np.concatenate([s.z(np.sort(rng.choice(s.ranges['train'][1], 4000, replace=False))) for s in sources]).astype(np.float32)
    mean = torch.from_numpy(sample.mean((0, 1))).to(DEVICE)
    std = torch.from_numpy(sample.std((0, 1))).to(DEVICE) + 1e-6
    del sample
    if a.stats_from:                                # so that stored pictures and heads normalised with the old numbers still fit
        old = torch.load(a.stats_from, map_location='cpu', weights_only=True)
        print(f'statistics from {a.stats_from}: mean differs from this sample by at most {float(((old["mean"] - mean.cpu()).abs() / std.cpu()).max()):.3f} std, '
              f'std ratio {float((old["std"] / std.cpu()).min()):.3f} to {float((old["std"] / std.cpu()).max()):.3f}', flush=True)
        mean, std = old['mean'].to(DEVICE), old['std'].to(DEVICE)
    eval_z, eval_a = fixed_set(sources, 'a', 3000, 1)
    model = Predictor(TOKENS, 384, CONTEXT, CHUNK).to(DEVICE)
    idm = None
    if a.idm:                                       # reads (the frame before, the predicted frame) -> the step's mean action
        from jepa.stage1 import AttnHead
        idm = AttnHead()
        idm.out = torch.nn.Sequential(torch.nn.LayerNorm(128), torch.nn.Linear(128, 8))
        idm = idm.to(DEVICE)
    opt = torch.optim.AdamW(list(model.parameters()) + (list(idm.parameters()) if idm else []), a.lr, weight_decay=0.05)
    batches = Batches(sources, a.batch, a.seed + 100)
    print(f'predictor {n_params(model) / 1e6:.1f}M, {sum(len(p) for p in batches.pools)} training windows, '
          f'{len(eval_z)} part-a windows', flush=True)
    curve, t0, running, skipped, idm_running = [], time.time(), [], 0, []
    for step in range(a.steps + 1):
        lr = a.lr * min(1, (step + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * step / a.steps)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g['lr'] = lr
        z, act = batches.next()
        zn = to_norm(z, mean, std)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=not a.float32):   # 0.66 s a step against 0.93 in float32
            pred = rollout(model, zn, torch.from_numpy(act).to(DEVICE))
        loss = ((pred.float() - zn[:, CONTEXT:]) ** 2).mean()
        if idm is not None:
            act_t = torch.from_numpy(act).to(DEVICE)
            before = torch.cat([zn[:, CONTEXT - 1:CONTEXT], pred[:, :-1].float()], 1)
            guess = idm(before.flatten(0, 1), pred.float().flatten(0, 1))
            idm_loss = ((guess - act_t.reshape(-1, CHUNK, 8).mean(1)) ** 2).mean()
            idm_running.append(idm_loss.item())
            loss_total = loss + a.idm * idm_loss
        else:
            loss_total = loss
        if not torch.isfinite(loss):
            skipped += 1
            continue
        opt.zero_grad(); loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(loss.item())
        last = step == (a.steps if a.stop_at is None else a.stop_at)
        if step % a.eval_every == 0 or last:
            model.eval()
            row = {'step': step, 'train_loss': round(float(np.mean(running or [float('nan')])), 4), 'skipped': skipped, 'minutes': round((time.time() - t0) / 60, 1),
                   **evaluate(model, eval_z, eval_a, mean, std)}
            if idm is not None:
                row['idm_loss'] = round(float(np.mean(idm_running or [float('nan')])), 4); idm_running = []
            model.train(); running = []
            curve.append(row)
            print(json.dumps(row), flush=True)
            torch.save({'model': model.state_dict(), 'mean': mean.cpu(), 'std': std.cpu(), 'step': step,
                        'config': {'tokens': TOKENS, 'context': CONTEXT, 'chunk': CHUNK, 'roll': ROLL, 'float32': a.float32, 'idm': a.idm}}, a.out / 'model_last.pt')
            (a.out / 'curve.json').write_text(json.dumps(curve, indent=1))
            if last:
                break


if __name__ == '__main__':
    main()
