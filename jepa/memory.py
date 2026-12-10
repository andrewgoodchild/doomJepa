"""J4, second design: a pose-labelled memory of each map (docs/PREREG.md).

    ext/venv/bin/python -m jepa.memory render --source MAP01_random     # -> ext/data_jepa/memory/MAP01_random/

Nodes are every 8th frame of the moving episodes of the training split (all frames on MAP04/06), re-rendered by
warping in the no-monsters game and encoded. `Memory` joins a map's sources into a graph and finds places and routes.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from jepa import probe
from jepa.record import wrap
from jepa.stage1 import CROSS, TRAIN, Source

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'ext/data_jepa/memory'
STRIDE = 8
NEAR_POS, NEAR_ANG, NEAR_MAX = 24.0, 30.0, 10
DEVICE = 'mps'


def render(name):
    from jepa.j3 import WARP_ANG, WARP_POS, Env, Models
    cross = name in CROSS
    data_dir = CROSS.get(name, ROOT / 'ext/data')
    _, variables, episode = probe.load(name, data_dir)
    s = Source(name, data_dir, cross)
    lo, hi = (0, len(episode)) if cross else probe.split(len(episode), 'train')
    t = np.arange(lo, hi, STRIDE)
    t = t[s.moving[t]]
    out = DATA / name
    out.mkdir(parents=True, exist_ok=True)
    models, env = Models(None), Env(name.split('_')[0], f'memory_{name}')
    lat = np.lib.format.open_memmap(out / 'latents.tmp.npy', 'w+', np.float16, (len(t), 48, 384))
    keep, poses, t0 = [], [], time.time()
    for i, ti in enumerate(t):
        if i % 200 == 0:
            env.reset()
        miss = env.goto(variables[ti, :3])
        if miss[0] > WARP_POS or miss[1] > WARP_ANG:
            continue
        lat[len(keep)] = models.encode(env.frame())[0]
        keep.append(ti); poses.append(env.pose())
        if (i + 1) % 2000 == 0:
            print(f'{name}: {i + 1}/{len(t)} poses, {len(keep)} kept, {time.time() - t0:.0f} s', flush=True)
    env.close()
    lat.flush()
    np.save(out / 'latents.npy', np.asarray(lat[:len(keep)]))
    (out / 'latents.tmp.npy').unlink()
    np.savez(out / 'meta.npz', t=np.asarray(keep), pose=np.asarray(poses), episode=episode[np.asarray(keep)])
    print(f'{name}: {len(keep)} nodes of {len(t)} poses, {time.time() - t0:.0f} s', flush=True)


class Memory:
    """The nodes of one map and the graph over them; `exclude` leaves out one (source, episode) on MAP04/06."""

    def __init__(self, doom_map, exclude=None):
        names = [n for n in list(TRAIN) + list(CROSS) if n.startswith(doom_map)]
        lat, pose, src, ep, t = [], [], [], [], []
        for i, n in enumerate(names):
            m = np.load(DATA / n / 'meta.npz')
            ok = np.ones(len(m['t']), bool) if exclude is None or exclude[0] != n else m['episode'] != exclude[1]
            lat.append(np.load(DATA / n / 'latents.npy', mmap_mode='r')[ok] if not ok.all() else np.load(DATA / n / 'latents.npy'))
            pose.append(m['pose'][ok]); ep.append(m['episode'][ok]); t.append(m['t'][ok]); src.append(np.full(ok.sum(), i))
        self.pose, self.src, self.ep, self.t = (np.concatenate(v) for v in (pose, src, ep, t))
        self.lat = torch.from_numpy(np.concatenate(lat)).to(DEVICE)                 # [n, 48, 384] float16
        self.n = len(self.pose)
        self.tree = cKDTree(self.pose[:, :2])
        self._graph()

    def distance_to(self, z, idx=None):
        """Mean squared latent difference of one frame [48, 384] (numpy) to the nodes (all, or idx)."""
        z = torch.from_numpy(np.asarray(z, np.float32)).to(DEVICE)
        nodes = self.lat if idx is None else self.lat[torch.from_numpy(idx).to(DEVICE)]
        out = []
        for i in range(0, len(nodes), 8192):
            out.append(((nodes[i:i + 8192].float() - z) ** 2).mean((1, 2)))
        return torch.cat(out).cpu().numpy()

    def _graph(self):
        nxt = np.flatnonzero((self.src[1:] == self.src[:-1]) & (self.ep[1:] == self.ep[:-1]) & (self.t[1:] - self.t[:-1] == STRIDE))
        a, b = self.lat[torch.from_numpy(nxt).to(DEVICE)], self.lat[torch.from_numpy(nxt + 1).to(DEVICE)]
        step = torch.cat([((a[i:i + 8192].float() - b[i:i + 8192].float()) ** 2).mean((1, 2)) for i in range(0, len(nxt), 8192)]).cpu().numpy()
        self.step_limit = float(np.percentile(step, 90))
        _, nb = self.tree.query(self.pose[:, :2], k=NEAR_MAX * 4 + 1, distance_upper_bound=NEAR_POS)
        i = np.repeat(np.arange(self.n), nb.shape[1]); j = nb.reshape(-1)
        ok = (j < self.n) & (j != i)
        i, j = i[ok], j[ok]
        ang = np.abs(wrap(self.pose[i, 2] - self.pose[j, 2]))
        ok = ang <= NEAR_ANG
        i, j, ang = i[ok], j[ok], ang[ok]
        d = np.empty(len(i), np.float32)
        for k in range(0, len(i), 8192):
            x, y = self.lat[torch.from_numpy(i[k:k + 8192]).to(DEVICE)], self.lat[torch.from_numpy(j[k:k + 8192]).to(DEVICE)]
            d[k:k + 8192] = ((x.float() - y.float()) ** 2).mean((1, 2)).cpu().numpy()
        ok = d <= self.step_limit
        i, j, ang, d = i[ok], j[ok], ang[ok], d[ok]
        order = np.lexsort((d, i))                                                   # at most NEAR_MAX per node, the most alike first
        i, j, ang = i[order], j[order], ang[order]
        rank = np.arange(len(i)) - np.searchsorted(i, i, 'left')
        ok = rank < NEAR_MAX
        i, j, ang = i[ok], j[ok], ang[ok]
        pos = np.hypot(*(self.pose[i, :2] - self.pose[j, :2]).T)
        rows = np.concatenate([nxt, i]); cols = np.concatenate([nxt + 1, j])
        length = np.concatenate([np.full(len(nxt), float(STRIDE)), np.maximum(pos / 8, ang / 9) + 1])
        self.edges = {'recorded': int(len(nxt)), 'near': int(len(i))}
        self.graph = csr_matrix((length, (rows, cols)), shape=(self.n, self.n))

    def routes_to(self, goal_node):
        """Tics from every node to the goal node, and each node's next node on its shortest route."""
        dist, pred = dijkstra(self.graph.T.tocsr(), directed=True, indices=goal_node, return_predecessors=True)
        return dist, pred                                                            # pred[i] = next node from i towards the goal

    def near(self, pose_xy, radius):
        return np.asarray(self.tree.query_ball_point(pose_xy, radius), np.int64)

    def around(self, node, radius):
        """The nodes near a node: here by recorded position (J18's memory overrides this with graph distance)."""
        return self.near(self.pose[node, :2], radius)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['render'])
    p.add_argument('--source', required=True)
    a = p.parse_args()
    render(a.source)


if __name__ == '__main__':
    main()
