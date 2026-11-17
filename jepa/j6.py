"""J6: is the pose in the latents? (docs/PREREG.md)

    ext/venv/bin/python -m jepa.j6 train                       # -> ext/runs/pred2/poseprobe.pt, results/j6_probe.json
    ext/venv/bin/python -m jepa.j6 run --arm engine            # -> results/j6_engine.json
    ext/venv/bin/python -m jepa.j6 run --arm model             # -> results/j6_model.json
    ext/venv/bin/python -m jepa.j6 summary                     # -> results/j6_summary.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from jepa import probe as P
from jepa.model import VitBlock
from jepa.stage1 import TRAIN, Source

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'ext/runs/pred2'
MAPS = ['MAP01', 'MAP02', 'MAP03']
STEPS, BATCH, LR = 30000, 512, 3e-4
DEVICE = 'mps'


class PoseProbe(nn.Module):
    """48 latent tokens and a one-hot map -> (x, y in the map's standard units, sin, cos of the angle)."""

    def __init__(self, dim=128, depth=2):
        super().__init__()
        self.token = nn.Linear(384, dim)
        self.map = nn.Linear(len(MAPS), dim, bias=False)
        self.pos = nn.Parameter(torch.randn(1, 48, dim) * 0.02)
        self.blocks = nn.ModuleList(VitBlock(dim, 4) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4))

    def forward(self, z, which):
        x = self.token(z) + self.pos + self.map(which).unsqueeze(1)
        for block in self.blocks:
            x = block(x)
        return self.out(x.mean(1))


def decode(out, stats, m):
    """network output [n, 4] (numpy) -> x, y, angle in degrees"""
    mx, my, sx, sy = stats[m]
    return out[:, 0] * sx + mx, out[:, 1] * sy + my, np.degrees(np.arctan2(out[:, 2], out[:, 3]))


def pose_cost(out, stats, m, goal):
    x, y, ang = decode(out, stats, m)
    return np.maximum(np.hypot(x - goal[0], y - goal[1]) / 64.0, np.abs(P.wrap(ang - goal[2])) / 30.0)


def onehot(m, n=1):
    v = np.zeros((n, len(MAPS)), np.float32); v[:, MAPS.index(m)] = 1
    return v


def load_probe():
    ck = torch.load(RUN / 'poseprobe.pt', map_location='cpu', weights_only=False)
    net = PoseProbe(); net.load_state_dict(ck['probe'])
    return net.eval(), ck['stats']


def train():
    base = torch.load(RUN / 'model_last.pt', map_location=DEVICE, weights_only=True)
    mean, std = base['mean'], base['std']
    sources = [Source(n, d, False) for n, d in TRAIN.items()]
    stats = {}
    for m in MAPS:
        xy = np.concatenate([s.variables[:s.ranges['train'][1], :2] for s in sources if s.name.startswith(m)])
        stats[m] = (float(xy[:, 0].mean()), float(xy[:, 1].mean()), float(xy[:, 0].std()), float(xy[:, 1].std()))
    pools = [np.flatnonzero(s.moving[:s.ranges['train'][1]]) for s in sources]
    weights = np.array([len(p) for p in pools], np.float64); weights /= weights.sum()

    def batch(s, idx):
        m = s.name[:5]
        mx, my, sx, sy = stats[m]
        v = s.variables[idx]
        y = np.stack([(v[:, 0] - mx) / sx, (v[:, 1] - my) / sy, np.sin(np.radians(v[:, 2])), np.cos(np.radians(v[:, 2]))], 1).astype(np.float32)
        return (torch.from_numpy(s.z(idx)).to(DEVICE).float() - mean) / std, torch.from_numpy(onehot(m, len(idx))).to(DEVICE), torch.from_numpy(y).to(DEVICE)
    rng = np.random.default_rng(600); torch.manual_seed(600)
    net = PoseProbe().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), LR)
    t0, losses = time.time(), []
    for step in range(STEPS):
        parts = [batch(s, p[rng.integers(0, len(p), c)]) for s, p, c in zip(sources, pools, rng.multinomial(BATCH, weights)) if c]
        z, w, y = (torch.cat(v) for v in zip(*parts))
        loss = nn.functional.smooth_l1_loss(net(z, w), y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if step % 3000 == 0 or step == STEPS - 1:
            print(f'pose probe step {step} loss {np.mean(losses[-500:]):.4f} {time.time() - t0:.0f} s', flush=True)
    torch.save({'probe': net.state_dict(), 'stats': stats}, RUN / 'poseprobe.pt')
    net.eval()
    rows, erng = {}, np.random.default_rng(601)
    for s in sources:
        lo, hi = s.ranges['a']
        idx = np.sort(erng.choice(np.arange(lo, hi)[s.moving[lo:hi]], 3000, replace=False))
        with torch.no_grad():
            out = np.concatenate([net(*batch(s, idx[i:i + 500])[:2]).cpu().numpy() for i in range(0, len(idx), 500)])
        x, y, ang = decode(out, stats, s.name[:5])
        pos = np.hypot(x - s.variables[idx, 0], y - s.variables[idx, 1])
        da = np.abs(P.wrap(ang - s.variables[idx, 2]))
        rows[s.name] = {'position_median': round(float(np.median(pos)), 1), 'position_p90': round(float(np.percentile(pos, 90)), 1),
                        'angle_median': round(float(np.median(da)), 1), 'within_64_and_30': round(float(((pos <= 64) & (da <= 30)).mean()), 3),
                        'within_128_and_30': round(float(((pos <= 128) & (da <= 30)).mean()), 3)}
        print(s.name, rows[s.name], flush=True)
    out = {'what': 'J6 pose probe on part a (docs/PREREG.md): absolute pose from one frame\'s latents', 'final_loss': round(float(np.mean(losses[-500:])), 4),
           'mean': {k: round(float(np.mean([r[k] for r in rows.values()])), 3) for k in next(iter(rows.values()))}, 'sources': rows}
    (ROOT / 'results/j6_probe.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out['mean']), flush=True)


class ProbeRollout(nn.Module):
    """The predictor rolled ROLL steps, then the probe on the final predicted tokens."""

    def __init__(self, predictor, net, steps):
        super().__init__()
        self.predictor, self.net, self.steps = predictor, net, steps

    def forward(self, z, actions, which):
        z = z.expand(actions.shape[0], -1, -1, -1)
        for s in range(self.steps):
            z = torch.cat([z[:, 1:], self.predictor(z, actions[:, s]).unsqueeze(1)], 1)
        return self.net(z[:, -1], which.expand(actions.shape[0], -1))


def run(arm, limit=None, resume=False):
    import coreml_cache
    from jepa import j3
    from jepa.j2 import export
    from jepa.j5 import Batch
    from jepa.model import Predictor
    net, stats = load_probe()
    pairs, count = [], {}
    for p in json.loads((ROOT / 'results/j3_pairs_test.json').read_text()):      # J3's ceiling pairs
        count[p['source']] = count.get(p['source'], 0) + 1
        if not p['cross'] and count[p['source']] <= j3.ORACLE_PER_SOURCE:
            pairs.append(p)
    pairs = pairs[:limit]
    if arm == 'engine':
        enc, gpu = Batch(j3.Models('oracle_latent', head=True)), net.to(DEVICE)

        @torch.no_grad()
        def poses(frames, m):
            z = enc.encode(frames)
            return np.concatenate([gpu(z[i:i + 256], torch.from_numpy(onehot(m, len(z[i:i + 256]))).to(DEVICE)).cpu().numpy() for i in range(0, len(z), 256)])
    else:
        models = j3.Models('oracle_latent')
        ck = torch.load(RUN / 'model_last.pt', map_location='cpu', weights_only=True)
        predictor = Predictor(j3.TOKENS, 384, j3.CONTEXT, j3.CHUNK); predictor.load_state_dict(ck['model'])
        shapes = {'z': (1, j3.CONTEXT, j3.TOKENS, 384), 'actions': (j3.SAMPLES, j3.ROLL, j3.CHUNK * 8), 'which': (1, len(MAPS))}
        graph = coreml_cache.load(export(ProbeRollout(predictor.eval(), net, j3.ROLL).eval(), shapes, 'pose', RUN / 'coreml/rollout_poseprobe_fp16.mlpackage', 'fp16'), 'CPU_AND_GPU')
        single = net

    def episode(env, pair, rng):
        m = pair['map']
        goal_frame = j3.setup(env, pair)
        track, cem = j3.Track(env, pair['goal']), j3.Cem(rng)
        if arm == 'engine':
            gx, gy, ga = decode(poses(goal_frame[None], m), stats, m)
            goal = (float(gx[0]), float(gy[0]), float(ga[0]))

            def cost_fn(seqs):
                costs, seen, frames, keys = np.full(len(seqs), np.inf), {}, [], []
                for seq in seqs:
                    key = tuple(int(v) for v in seq)
                    if key in seen:
                        continue
                    seen[key] = np.inf
                    env.restore()
                    for prim in seq:
                        env.game.make_action(j3.buttons(prim), j3.CHUNK)
                    if not env.finished():                  # a sequence that leaves the level stays infinite
                        frames.append(env.frame()); keys.append(key)
                if frames:
                    for key, c in zip(keys, pose_cost(poses(np.stack(frames), m), stats, m, goal)):
                        seen[key] = float(c)
                for i, seq in enumerate(seqs):
                    costs[i] = seen[tuple(int(v) for v in seq)]
                return costs
            alive = True
            while alive:
                env.save()
                plan = cem.plan(cost_fn)
                env.restore()
                alive = track.step(j3.IDLE, 2)             # the two idle tics every restore costs, as J3's ceilings
                for prim in plan[:j3.EXECUTE]:
                    if not alive:
                        break
                    alive = track.step(j3.buttons(prim), j3.CHUNK)
        else:
            with torch.no_grad():
                g = single(torch.from_numpy(models.encode(goal_frame)).float(), torch.from_numpy(onehot(m))).numpy()
            gx, gy, ga = decode(g, stats, m)
            goal = (float(gx[0]), float(gy[0]), float(ga[0]))
            frames = [env.frame()]
            for _ in range(j3.FILL_TICS):                   # idle tics to fill the context, not counted, as arm A
                env.step(j3.IDLE); frames.append(env.frame())
            alive = True
            while alive:
                z = np.stack([models.encode(frames[-1 - (j3.CONTEXT - 1 - i) * j3.CHUNK])[0] for i in range(j3.CONTEXT)])[None].astype(np.float32)
                plan = cem.plan(lambda seqs: pose_cost(graph.predict({'z': z, 'actions': j3.ACTION_TABLE[seqs], 'which': onehot(m)})['pose'], stats, m, goal))
                for prim in plan[:j3.EXECUTE]:
                    for _ in range(j3.CHUNK):
                        alive = track.step(j3.buttons(prim))
                        if not alive:
                            break
                        frames.append(env.frame())
                    if not alive:
                        break
                frames = frames[-(j3.FILL_TICS + 1):]
        true = pair['goal']
        return {**track.result(), 'goal_probe_position_error': round(float(np.hypot(goal[0] - true[0], goal[1] - true[1])), 1),
                'goal_probe_angle_error': round(float(abs(P.wrap(goal[2] - true[2]))), 1)}

    out_path = ROOT / f'results/j6_{arm}.json'
    rows = json.loads(out_path.read_text())['episodes'] if resume and out_path.exists() else []
    envs, t0 = {}, time.time()
    for i, pair in enumerate(pairs):
        if i < len(rows):
            continue
        env = envs.setdefault(pair['map'], None) or envs.__setitem__(pair['map'], j3.Env(pair['map'], f'j6_{arm}')) or envs[pair['map']]
        row = episode(env, pair, np.random.default_rng([7, pair['t'], pair['k']]))
        rows.append({**{k: pair[k] for k in ('source', 't', 'k', 'start_distance')}, **row})
        if arm == 'engine':
            torch.mps.empty_cache()
        if (i + 1) % 5 == 0 or i + 1 == len(pairs):
            print(f'{arm}: {i + 1}/{len(pairs)} episodes, success {np.mean([r["success"] for r in rows]):.3f}, ever {np.mean([r["ever"] for r in rows]):.3f}, {time.time() - t0:.0f} s', flush=True)
            out_path.write_text(json.dumps({'arm': arm, 'episodes': rows}, indent=1))
    for env in envs.values():
        env.close()


def summary():
    def load(f):
        return {(r['source'], r['t']): r for r in json.loads((ROOT / 'results' / f).read_text())['episodes']}
    runs = {'probe_engine': load('j6_engine.json'), 'probe_predictor': load('j6_model.json'), 'latent_engine': load('j3_test_oracle_latent.json'),
            'pose_engine': load('j3_test_oracle_pose.json'), 'arm_A': load('j3_test_A.json'), 'arm_B': load('j3_test_B.json')}
    keys = sorted(runs['probe_engine'])
    rng = np.random.default_rng(0)

    def bands(rows):
        cut = lambda lo, hi: [r['success'] for r in rows if lo <= r['start_distance'] < hi]
        f = lambda v: round(float(np.mean(v)), 3) if v else None
        return {'episodes': len(rows), 'success': f([r['success'] for r in rows]), 'ever_within': f([r['ever'] for r in rows]),
                'under_256': f(cut(0, 256)), '256_to_512': f(cut(256, 512)), 'over_512': f(cut(512, 1e9))}

    def diff(a, b):
        d = np.array([float(runs[a][k]['success']) - float(runs[b][k]['success']) for k in keys])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        return {'difference': round(float(d.mean()), 3), 'interval': [round(float(v), 3) for v in np.percentile(bs, [2.5, 97.5])]}
    out = {'what': 'J6 (docs/PREREG.md): the probe pose cost beside J3\'s arms on the same 120 pairs',
           'runs': {n: bands([r[k] for k in keys]) for n, r in runs.items()},
           'paired': {f'{a} minus {b}': diff(a, b) for a, b in (('probe_engine', 'latent_engine'), ('pose_engine', 'probe_engine'), ('probe_predictor', 'arm_A'),
                                                                ('probe_predictor', 'arm_B'), ('probe_engine', 'probe_predictor'))}}
    e = out['runs']['probe_engine']['success']
    out['line'] = 'the latents hold the pose' if e >= 0.75 else 'the frozen features are the limit' if e <= 0.50 else 'between'
    out['predictor_share_of_engine'] = round(out['runs']['probe_predictor']['success'] / e, 3) if e else None
    g = [runs['probe_engine'][k] for k in keys]
    out['goal_probe'] = {'position_error_median': float(np.median([r['goal_probe_position_error'] for r in g])),
                         'within_64_and_30': round(float(np.mean([r['goal_probe_position_error'] <= 64 and r['goal_probe_angle_error'] <= 30 for r in g])), 3)}
    (ROOT / 'results/j6_summary.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('train'); sub.add_parser('summary')
    r = sub.add_parser('run')
    r.add_argument('--arm', choices=['engine', 'model'], required=True)
    r.add_argument('--limit', type=int, default=None)
    r.add_argument('--resume', action='store_true')
    a = p.parse_args()
    train() if a.cmd == 'train' else summary() if a.cmd == 'summary' else run(a.arm, a.limit, a.resume)


if __name__ == '__main__':
    main()
