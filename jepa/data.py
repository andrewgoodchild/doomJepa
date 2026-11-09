"""Recordings as uint8 memmaps, sampled as (8 context frames, 8 actions, target frame) windows inside one episode.

A source is a pair frames_<name>.npy [N,96,128,3] uint8 and meta_<name>.npz with actions [N,7] uint8 (the action taken
after frame i, leading to frame i+1), variables [N,4] float32 (x, y, angle, health) and episode [N] int32. The last 10 %
of every source is the test split, never trained on. Frames are returned in [0,1]; the model maps them to [-1,1]."""
import queue
import threading
from pathlib import Path

import numpy as np
import torch

H, W = 96, 128


class Windows:
    def __init__(self, data_dir, sources, split, context=8, holdout=0.1, part=None):
        """split 'train' or 'test'; part 'a' or 'b' halves the test region (a: model selection during training,
        b: the final pre-registered evaluation), so no evaluation window is seen before its experiment."""
        self.context = context
        self.frames, self.actions, self.episode, self.variables, index = [], [], [], [], []
        for k, name in enumerate(sources):
            f = np.load(Path(data_dir) / f'frames_{name}.npy', mmap_mode='r')
            meta = np.load(Path(data_dir) / f'meta_{name}.npz')
            ep = meta['episode']
            n = len(f)
            cut = int(n * (1 - holdout))
            lo, hi = (0, cut) if split == 'train' else (cut, n)
            if split == 'test' and part:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if part == 'a' else (mid, hi)
            t = np.arange(lo + context, hi)
            ok = ep[t] == ep[t - context]
            self.frames.append(f); self.actions.append(meta['actions']); self.episode.append(ep)
            self.variables.append(meta['variables'])
            index.append(np.stack([np.full(ok.sum(), k), t[ok]], 1))
        self.index = np.concatenate(index)
        self.sources = list(sources)

    def __len__(self):
        return len(self.index)

    def batch(self, rows):
        """rows: array of (source, t). Returns ctx [B,24,H,W] float in [0,1], actions [B,8,7] float, target [B,3,H,W]."""
        c = self.context
        xs, acts, ys = [], [], []
        for k, t in rows:
            clip = self.frames[k][t - c:t + 1]                 # (c+1) x H x W x 3
            xs.append(clip[:c]); ys.append(clip[c]); acts.append(self.actions[k][t - c:t])
        x = torch.from_numpy(np.stack(xs)).permute(0, 1, 4, 2, 3).reshape(len(rows), 3 * c, H, W)
        y = torch.from_numpy(np.stack(ys)).permute(0, 3, 1, 2)
        a = torch.from_numpy(np.stack(acts).astype(np.float32))
        return x, a, y

    def rollout_starts(self, n, steps, rng):
        """Starts (k, t) in this split whose next `steps` frames stay in one episode."""
        starts = []
        while len(starts) < n:
            k, t = self.index[rng.integers(0, len(self.index))]
            if t + steps < len(self.frames[k]) and self.episode[k][t + steps] == self.episode[k][t - self.context]:
                starts.append((int(k), int(t)))
        return starts


def to_float(x, device):
    return x.to(device, non_blocking=True).float() / 255


class Prefetcher:
    """Gathers batches in a background thread so the GPU never waits on the memmaps."""

    def __init__(self, data, batch, seed, depth=4):
        self.data, self.batch, self.rng = data, batch, np.random.default_rng(seed)
        self.q = queue.Queue(maxsize=depth)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            rows = self.data.index[self.rng.integers(0, len(self.data), self.batch)]
            self.q.put(self.data.batch(rows))

    def next(self):
        return self.q.get()
