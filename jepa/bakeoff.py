"""Encoder check (docs/PREREG.md, J5): do newer frozen encoders give a better cost than DINOv2 ViT-S/14?

    ext/venv/bin/python -m jepa.bakeoff                        # -> results/j5_encoders.json

Cost agreement uses J1a's triplet rule on part a; place recall asks whether a part-a frame's nearest training frame
is at the same place. Features are standardised per channel before the mean squared difference.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jepa import probe
from jepa.stage1 import REACH, TRAIN, Source, spearman

ROOT = Path(__file__).resolve().parents[1]
DEVICE = 'mps'
TRIPLETS, QUERIES, GALLERY = 2000, 500, 6000
CLIP = (-12, -8, -4, 0)


def frames_at(s, idx, offsets=(0,)):
    """uint8 [n, T, 96, 128, 3]; a clip frame before the episode's start repeats the first frame of the episode."""
    out = np.empty((len(idx), len(offsets), 96, 128, 3), np.uint8)
    for j, o in enumerate(offsets):
        t = np.maximum(idx + o, 0)
        while True:                                            # step forward until inside the episode
            bad = s.episode[t] != s.episode[idx]
            if not bad.any():
                break
            t[bad] += 1
        order = np.argsort(t)
        out[order, j] = s.frames[t[order]]
    return out


class Dinov2:
    name = 'dinov2_vits14'

    def features(self, s, idx):
        return torch.from_numpy(s.z(idx).astype(np.float32)).reshape(len(idx), -1, 384)


class Vjepa:
    """V-JEPA 2.1 ViT-B/16 at 192x256 (frames doubled), tokens averaged 2x2 to 8x6 a time step, as DINOv2's are."""

    def __init__(self, clip, scale=2):
        from jepa import vjepa21
        self.mod, self.model = vjepa21, vjepa21.load_vjepa21().to(DEVICE)
        self.offsets, self.scale = (CLIP if clip else (0,)), scale
        self.name = f'vjepa21_vitb16_{"clip4" if clip else "image"}' + ('' if scale == 2 else f'_x{scale}')

    @torch.no_grad()
    def features(self, s, idx, batch=32):
        out = []
        for i in range(0, len(idx), batch):
            f = torch.from_numpy(frames_at(s, idx[i:i + batch], self.offsets)).to(DEVICE)
            if self.scale != 1:
                b, t = f.shape[:2]
                f = F.interpolate(f.reshape(b * t, 96, 128, 3).permute(0, 3, 1, 2).float(), scale_factor=self.scale, mode='bilinear', align_corners=False)
                f = f.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).reshape(b, t, 96 * self.scale, 128 * self.scale, 3)
            z = self.mod.encode(self.model, f)                  # [b, T', h, w, D]
            b, tt, h, w, d = z.shape
            if self.scale != 1:
                z = F.avg_pool2d(z.reshape(b * tt, h, w, d).permute(0, 3, 1, 2), self.scale).permute(0, 2, 3, 1)
            out.append(z.reshape(b, -1, d).float().cpu())
        return torch.cat(out)


def standardise(*zs):
    allz = torch.cat([z.reshape(-1, z.shape[-1]) for z in zs])
    mean, std = allz.mean(0), allz.std(0) + 1e-6
    return [(z - mean) / std for z in zs]


def cost_agreement(s, enc, rng):
    lo, hi = s.ranges['a']
    g = rng.integers(lo, hi, TRIPLETS * 3)
    off = rng.integers(1, REACH + 1, (len(g), 2)) * rng.choice([-1, 1], (len(g), 2))
    a, b = g + off[:, 0], g + off[:, 1]
    ok = (a >= lo) & (a < hi) & (b >= lo) & (b < hi) & (a != b)
    g, a, b = g[ok], a[ok], b[ok]
    ok = (s.episode[a] == s.episode[g]) & (s.episode[b] == s.episode[g]) & s.moving[g]
    g, a, b = g[ok][:TRIPLETS], a[ok][:TRIPLETS], b[ok][:TRIPLETS]

    def pose(x):
        pos = np.hypot(s.variables[x, 0] - s.variables[g, 0], s.variables[x, 1] - s.variables[g, 1])
        return np.maximum(pos / 64.0, np.abs(probe.wrap(s.variables[x, 2] - s.variables[g, 2])) / 30.0)

    da, db = pose(a), pose(b)
    out = {}
    for label, (zg, za, zb) in (('raw', [enc.features(s, x) for x in (g, a, b)]),):
        for kind, (yg, ya, yb) in (('raw', (zg, za, zb)), ('standardised', standardise(zg, za, zb))):
            ca, cb = ((ya - yg) ** 2).mean((1, 2)).numpy(), ((yb - yg) ** 2).mean((1, 2)).numpy()
            agree = (ca < cb) == (da < db)
            clear = np.abs(da - db) >= 0.5
            near, far = clear & (np.maximum(da, db) < 4), clear & (np.minimum(da, db) >= 4)
            out[kind] = {'agreement': round(float(agree[clear].mean()), 3), 'agreement_near': round(float(agree[near].mean()), 3),
                         'agreement_far': round(float(agree[far].mean()), 3), 'far_triplets': int(far.sum()),
                         'spearman': round(spearman(np.r_[ca, cb], np.r_[da, db]), 3)}
    return out


def place_recall(sources, enc, rng):
    """Sources of one map. Gallery from the training split, queries from part a."""
    gal = [(s, np.sort(rng.choice(np.flatnonzero(s.moving[:s.ranges['train'][1]]), GALLERY // len(sources), replace=False))) for s in sources]
    qry = [(s, np.sort(rng.choice(np.arange(*s.ranges['a'])[s.moving[slice(*s.ranges['a'])]], QUERIES // len(sources), replace=False))) for s in sources]
    zg, zq = standardise(torch.cat([enc.features(s, i) for s, i in gal]), torch.cat([enc.features(s, i) for s, i in qry]))
    pg, pq = np.concatenate([s.variables[i, :3] for s, i in gal]), np.concatenate([s.variables[i, :3] for s, i in qry])
    zg, zq = zg.flatten(1).to(DEVICE), zq.flatten(1).to(DEVICE)
    nearest = torch.cat([torch.cdist(zq[i:i + 100], zg).argmin(1) for i in range(0, len(zq), 100)]).cpu().numpy()
    same = (np.hypot(pq[:, None, 0] - pg[None, :, 0], pq[:, None, 1] - pg[None, :, 1]) <= 64) & \
           (np.abs(probe.wrap(pq[:, None, 2] - pg[None, :, 2])) <= 30)
    has = same.any(1)
    hit = same[np.arange(len(pq)), nearest]
    return {'queries_with_a_match': int(has.sum()), 'recall': round(float(hit[has].mean()), 3)}


def main():
    sources = [Source(n, d, False) for n, d in TRAIN.items()]
    out_path = ROOT / 'results/j5_encoders.json'
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for make in (Dinov2, lambda: Vjepa(False), lambda: Vjepa(True), lambda: Vjepa(False, 1)):
        enc = make()
        if enc.name in out:
            continue
        t0 = time.time()
        row = {'cost': {s.name: cost_agreement(s, enc, np.random.default_rng(31)) for s in sources}, 'place': {}}
        for m in ('MAP01', 'MAP02', 'MAP03'):
            row['place'][m] = place_recall([s for s in sources if s.name.startswith(m)], enc, np.random.default_rng(37))
        for kind in ('raw', 'standardised'):
            row[f'mean_{kind}'] = {k: round(float(np.mean([row['cost'][s.name][kind][k] for s in sources])), 3)
                                   for k in ('agreement', 'agreement_near', 'agreement_far', 'spearman')}
        row['mean_place_recall'] = round(float(np.mean([v['recall'] for v in row['place'].values()])), 3)
        row['seconds'] = round(time.time() - t0)
        out[enc.name] = row
        out_path.write_text(json.dumps(out, indent=1))
        print(enc.name, json.dumps({k: row[k] for k in ('mean_raw', 'mean_standardised', 'mean_place_recall', 'seconds')}), flush=True)
        del enc
        torch.mps.empty_cache()


if __name__ == '__main__':
    main()
