"""J19 (docs/PREREG.md): a goal-conditioned proposer with an inverse model, in place of search on a picture cost.

    ext/venv/bin/python -m jepa.j19 encode                     # navigator walks -> ext/runs/j19/latents_<map>_nav.npy (DINOv2, 48 tokens)
    ext/venv/bin/python -m jepa.j19 train [--steps n]          # -> ext/runs/j19/model.pt
    ext/venv/bin/python -m jepa.j19 check                      # held-out walks -> results/j19_check.json
    ext/venv/bin/python -m jepa.j19 run [--limit n]            # J3's 500 test pairs -> ext/runs/j19/test.json (resumes)
    ext/venv/bin/python -m jepa.j19 summary                    # -> results/j19_test.json, results/j19.json

After InJePA (arXiv 2610.23896), reduced: no search and no forward model.
  proposer   (current latents, goal latents) -> the latents 8 tics on, trained on J13's navigator walks with the goal
             drawn from later in the same walk. Past the goal the target is the goal frame itself.
  inverse    (current latents, latents 8 tics on) -> the buttons of those 8 tics as two 4-tic chunks (four movement
             keys and USE as probabilities, the turn as degrees a tic). Past the goal the buttons are idle.
  agent      every 8 tics: propose, invert, press. Frozen DINOv2 as everywhere else; no positions are read.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa import j3
from jepa.model import load_dinov2
from jepa.record import ROOT

OUT, DATA = ROOT / 'ext/runs/j19', ROOT / 'ext/data_jepa'
MAPS, DEVICE = ('MAP01', 'MAP02', 'MAP03'), 'mps'
AHEAD, CHUNKS, CHUNK = 8, 2, 4
STEPS, BATCH, LR, NEAR_SHARE, NEAR_TICS, HOLDOUT, SEED = 20000, 256, 3e-4, 0.25, 16, 0.1, 19
TURN_WEIGHT = 10.0


class Proposer(nn.Module):
    def __init__(self, dim=256, depth=6, heads=8):
        super().__init__()
        self.token = nn.Linear(384, dim)
        self.pos = nn.Parameter(torch.randn(1, 96, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, depth)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 384))

    def forward(self, z, goal):
        x = self.body(self.token(torch.cat([z, goal], 1)) + self.pos)
        return z + self.out(x[:, :48])


class Inverse(nn.Module):
    def __init__(self, dim=192, depth=3, heads=6):
        super().__init__()
        self.token = nn.Linear(384, dim)
        self.pos = nn.Parameter(torch.randn(1, 96, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, depth)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, CHUNKS * 6))

    def forward(self, z, nxt):
        return self.out(self.body(self.token(torch.cat([z, nxt], 1)) + self.pos).mean(1)).reshape(-1, CHUNKS, 6)      # 5 logits and the turn


class Walks:
    """The latents, actions and walk ends of the three maps; `part` is 'train' or 'held' (the last tenth of each map's walks)."""

    def __init__(self, part):
        ck = torch.load(j3.RUN / 'model_last.pt', map_location='cpu', weights_only=True)
        self.mean, self.std = ck['mean'].numpy(), ck['std'].numpy()
        self.lat, self.act, self.end, self.t = [], [], [], []
        for m in MAPS:
            meta = np.load(DATA / f'meta_{m}_nav.npz')
            ep = meta['episode']
            cuts = np.flatnonzero(np.diff(ep)) + 1
            first, last = np.r_[0, cuts], np.r_[cuts, len(ep)] - 1
            end = np.repeat(last, last - first + 1)                                  # each frame's last frame of its walk
            split = first[int(len(first) * (1 - HOLDOUT))]
            lo, hi = (0, split) if part == 'train' else (split, len(ep))
            self.lat.append(np.load(OUT / f'latents_{m}_nav.npy', mmap_mode='r')); self.act.append(meta['actions']); self.end.append(end)
            self.t.append(np.stack([np.full(hi - lo, len(self.lat) - 1), np.arange(lo, hi)], 1))
        self.t = np.concatenate(self.t)

    def batch(self, rng, n):
        """-> z, goal, target [n, 48, 384] normalised, buttons [n, CHUNKS, 6] (chunk means; the turn in degrees a tic over 10)."""
        pick = self.t[rng.integers(0, len(self.t), n)]
        z, g, u, a = [], [], [], np.zeros((n, AHEAD, 8), np.float32)
        for i, (m, t) in enumerate(pick):
            e = self.end[m][t]
            goal = int(rng.integers(t, min(e, t + NEAR_TICS) + 1)) if rng.random() < NEAR_SHARE else int(rng.integers(t, e + 1))
            k = min(AHEAD, goal - t)
            a[i, :k] = self.act[m][t:t + k]
            z.append(self.lat[m][t]); g.append(self.lat[m][goal]); u.append(self.lat[m][t + k])
        norm = lambda v: (np.stack(v).astype(np.float32) - self.mean) / self.std
        a = a.reshape(n, CHUNKS, CHUNK, 8).mean(2)
        return norm(z), norm(g), norm(u), a[:, :, [0, 1, 2, 3, 5, 6]]


def encode(a):
    OUT.mkdir(parents=True, exist_ok=True)
    net = load_dinov2(pool=2).to(DEVICE).eval()
    for m in MAPS:
        if (OUT / f'latents_{m}_nav.npy').exists():                                   # kept only after passing the check below
            continue
        frames = np.load(DATA / f'frames_{m}_nav.npy', mmap_mode='r')
        lat = np.lib.format.open_memmap(OUT / f'latents_{m}_nav.tmp.npy', 'w+', np.float16, (len(frames), 48, 384))
        t0 = time.time()
        for i in range(0, len(frames), 256):
            x = torch.from_numpy(np.ascontiguousarray(frames[i:i + 256])).to(DEVICE).permute(0, 3, 1, 2).float() / 255
            with torch.no_grad():
                lat[i:i + 256] = net(x).cpu().numpy()
            if i % 25600 == 0:
                print(f'{m}: {i}/{len(frames)} frames, {time.time() - t0:.0f} s', flush=True)
        lat.flush(); del lat
        from jepa.encode import check
        check(net, frames, np.load(OUT / f'latents_{m}_nav.tmp.npy', mmap_mode='r'), f'{m}_nav')     # against single-frame CPU encoding
        (OUT / f'latents_{m}_nav.tmp.npy').rename(OUT / f'latents_{m}_nav.npy')


def losses(prop, inv, z, g, u, a):
    pred = prop(z, g)
    out = inv(z, u)
    keys = F.binary_cross_entropy_with_logits(out[..., :5], a[..., :5])
    turn = ((out[..., 5] - a[..., 5]) ** 2).mean()
    return ((pred - u) ** 2).mean(), keys + TURN_WEIGHT * turn, pred, out


def train(a):
    torch.manual_seed(SEED)
    rng, walks = np.random.default_rng(SEED), Walks('train')
    prop, inv = Proposer().to(DEVICE), Inverse().to(DEVICE)
    opt = torch.optim.AdamW(list(prop.parameters()) + list(inv.parameters()), LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=a.steps, pct_start=0.05)
    t0, run = time.time(), []
    for step in range(a.steps):
        z, g, u, act = (torch.from_numpy(v).to(DEVICE) for v in walks.batch(rng, BATCH))
        lp, li, _, _ = losses(prop, inv, z, g, u, act)
        opt.zero_grad(); (lp + li).backward(); opt.step(); sched.step()
        run.append((float(lp), float(li)))
        if (step + 1) % 500 == 0 or step + 1 == a.steps:
            print(f'step {step + 1}/{a.steps}: proposer {np.mean([r[0] for r in run]):.4f}, inverse {np.mean([r[1] for r in run]):.4f}, {time.time() - t0:.0f} s', flush=True)
            run = []
            torch.save({'proposer': prop.state_dict(), 'inverse': inv.state_dict(), 'steps': step + 1}, a.out or OUT / 'model.pt')


def load(path=None):
    ck = torch.load(path or OUT / 'model.pt', map_location=DEVICE, weights_only=True)
    prop, inv = Proposer().to(DEVICE).eval(), Inverse().to(DEVICE).eval()
    prop.load_state_dict(ck['proposer']); inv.load_state_dict(ck['inverse'])
    return prop, inv


@torch.no_grad()
def check(a):
    rng, walks = np.random.default_rng(SEED + 1), Walks('held')
    prop, inv = load(a.out)
    rows = {k: [] for k in ('proposer', 'copy_current', 'wrong_goal', 'key_accuracy', 'forward_accuracy', 'turn_error', 'turn_error_zero', 'turn_error_from_proposed', 'forward_agreement_from_proposed')}
    for _ in range(40):
        z, g, u, act = (torch.from_numpy(v).to(DEVICE) for v in walks.batch(rng, 256))
        _, _, pred, out = losses(prop, inv, z, g, u, act)
        rows['proposer'].append(float(((pred - u) ** 2).mean())); rows['copy_current'].append(float(((z - u) ** 2).mean()))
        rows['wrong_goal'].append(float(((prop(z, g.roll(1, 0)) - u) ** 2).mean()))
        keys = (out[..., :5] > 0).float()
        rows['key_accuracy'].append(float((keys == (act[..., :5] > 0.5).float()).float().mean()))
        rows['forward_accuracy'].append(float((keys[..., 0] == (act[..., 0] > 0.5).float()).float().mean()))
        rows['turn_error'].append(float((out[..., 5] - act[..., 5]).abs().mean()) * 10); rows['turn_error_zero'].append(float(act[..., 5].abs().mean()) * 10)
        closed = inv(z, pred)                                                        # what the agent does: invert the proposed latents
        rows['turn_error_from_proposed'].append(float((closed[..., 5] - act[..., 5]).abs().mean()) * 10)
        rows['forward_agreement_from_proposed'].append(float(((closed[..., 0] > 0).float() == (act[..., 0] > 0.5).float()).float().mean()))
    out = {'what': 'J19 check on held-out walks (the last tenth of each map): latent errors are mean squared, normalised; turn errors in degrees a tic',
           **{k: round(float(np.mean(v)), 4) for k, v in rows.items()}}
    out['parts_work'] = bool(out['proposer'] < out['copy_current'] and out['proposer'] < out['wrong_goal'] and out['turn_error'] < 0.5 * out['turn_error_zero'])
    if not a.out:
        (ROOT / 'results/j19_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


@torch.no_grad()
def run_agent(env, pair, models, prop, inv, mean, std):
    goal = torch.from_numpy(models.encode(j3.setup(env, pair)).astype(np.float32)).to(DEVICE)
    track, alive, idle = j3.Track(env, pair['goal']), True, 0
    while alive:
        z = torch.from_numpy(models.encode(env.frame()).astype(np.float32)).to(DEVICE)
        out = inv(z, prop(z, goal))[0].cpu().numpy()                                 # [CHUNKS, 6]
        for c in out:
            b = [0] * j3.N
            b[0], b[1], b[2], b[3] = (int(v > 0) for v in c[:4])
            b[6] = int(c[4] > 0)
            b[4] = float(-10.0 * c[5])                                               # the turn button is positive to the right; the channel is the angle change / 10
            idle += not any(b[:4]) and abs(b[4]) < 0.5
            alive = track.step(b, CHUNK)
            if not alive:
                break
    return {**track.result(), 'idle_chunks': int(idle)}


def run(a):
    out_dir = OUT / 'smoke' if a.limit else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = json.loads((ROOT / 'results/j3_pairs_test.json').read_text())
    todo = todo[:a.limit] if a.limit else todo
    out, models, (prop, inv), envs, t0 = out_dir / 'test.json', j3.Models(None), load(a.out), {}, time.time()
    rows = json.loads(out.read_text())['episodes'] if out.exists() else []
    for i, pair in enumerate(todo):
        if i < len(rows):
            continue
        if pair['map'] not in envs:
            envs[pair['map']] = j3.Env(pair['map'], 'j19')
        row = run_agent(envs[pair['map']], pair, models, prop, inv, None, None)
        rows.append({**{k: pair[k] for k in ('source', 'cross', 't', 'k', 'start_distance')}, **row})
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f'proposer: {i + 1}/{len(todo)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, ever {np.mean([r["ever"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
            out.write_text(json.dumps({'arm': 'proposer and inverse model', 'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


def summary(a):
    def rows_of(path):
        return {(r['source'], r['t'], r['k']): r for r in json.loads(path.read_text())['episodes']}
    (ROOT / 'results/j19_test.json').write_text((OUT / 'test.json').read_text())
    arms = {'proposer': rows_of(OUT / 'test.json'), 'A': rows_of(ROOT / 'results/j3_test_A.json'), 'D': rows_of(ROOT / 'results/j3_test_D.json'),
            'random': rows_of(ROOT / 'results/j3_test_random.json')}
    out = {'what': 'J19 (docs/PREREG.md): a goal-conditioned proposer with an inverse model against the stored arms, J3 test pairs',
           'check': json.loads((ROOT / 'results/j19_check.json').read_text()), 'groups': {}}
    for name, keep in (('MAP01-03', lambda r: not r['cross']), ('MAP04/06', lambda r: r['cross']),
                       ('MAP01-03, start under 256 units', lambda r: not r['cross'] and r['start_distance'] < 256),
                       ('MAP01-03, start 256 units or more', lambda r: not r['cross'] and r['start_distance'] >= 256)):
        keys = sorted(k for k in set.intersection(*(set(v) for v in arms.values())) if keep(arms['proposer'][k]))
        idx = np.random.default_rng(0).integers(0, len(keys), (10000, len(keys)))
        g = {'pairs': len(keys)}
        for arm, v in arms.items():
            rows = [v[k] for k in keys]
            g[arm] = {'success': j3.rate(rows), 'ever_within': j3.rate(rows, 'ever'),
                      'ends_within_64_units_any_heading': round(float(np.mean([r['final_position_error'] <= j3.POS_OK and not r['left_level'] for r in rows])), 3)}
        for y in ('A', 'D', 'random'):
            d = np.array([float(arms['proposer'][k]['success']) - float(arms[y][k]['success']) for k in keys])
            g[f'proposer minus {y}'] = {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
        out['groups'][name] = g
    (ROOT / 'results/j19.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['encode', 'train', 'check', 'run', 'summary'])
    p.add_argument('--steps', type=int, default=STEPS)
    p.add_argument('--limit', type=int)
    p.add_argument('--out', help='another model file (smoke tests)')
    a = p.parse_args()
    {'encode': encode, 'train': train, 'check': check, 'run': run, 'summary': summary}[a.cmd](a)


if __name__ == '__main__':
    main()
