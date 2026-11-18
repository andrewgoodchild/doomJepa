"""J8, T2: the MAP01-03 recordings as the HDF5 files H-JEPA's code trains from. Run in the H-JEPA environment:

    ext/venv_hjepa/bin/python jepa/j8_data.py        # -> ext/runs/j8/home/doom_train.h5, doom_val.h5

Train is the split pred2 was trained on (the first 90 % of each source); val is part a. Episodes that never leave
a 16-unit box are dropped, as everywhere in this repo. Columns: pixels uint8 [N, 96, 128, 3], action float32 [N, 8]
(the recorder's per-tic action), pose float32 [N, 3] (x, y, angle), source int64 [N, 1].
"""
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / 'ext/data', ROOT / 'ext/runs/j8/home'
SOURCES = [f'{m}_{k}' for m in ('MAP01', 'MAP02', 'MAP03') for k in ('random', 'replay')]
BLOCK = 4096


def write(part, path):
    with h5py.File(path, 'w') as f:
        cols = {'pixels': f.create_dataset('pixels', (0, 96, 128, 3), np.uint8, maxshape=(None, 96, 128, 3), chunks=(1, 96, 128, 3)),
                'action': f.create_dataset('action', (0, 8), np.float32, maxshape=(None, 8), chunks=(BLOCK, 8)),
                'pose': f.create_dataset('pose', (0, 3), np.float32, maxshape=(None, 3), chunks=(BLOCK, 3)),
                'source': f.create_dataset('source', (0, 1), np.int64, maxshape=(None, 1), chunks=(BLOCK, 1))}
        lengths, n = [], 0
        for si, name in enumerate(SOURCES):
            meta = np.load(DATA / f'meta_{name}.npz')
            actions, variables, episode = meta['actions'], meta['variables'], meta['episode']
            frames = np.load(DATA / f'frames_{name}.npy', mmap_mode='r')
            total = len(episode); cut = int(total * 0.9); mid = (cut + total) // 2
            lo, hi = (0, cut) if part == 'train' else (cut, mid)
            edges = np.flatnonzero(np.diff(episode[lo:hi])) + 1 + lo
            for a, b in zip(np.r_[lo, edges], np.r_[edges, hi]):
                xy = variables[a:b, :2]
                if np.hypot(*(xy.max(0) - xy.min(0))) < 16:
                    continue
                for c in cols.values():
                    c.resize(n + b - a, 0)
                for i in range(a, b, BLOCK):
                    j = min(i + BLOCK, b)
                    cols['pixels'][n + i - a:n + j - a] = frames[i:j]
                cols['action'][n:n + b - a] = actions[a:b].astype(np.float32)
                cols['pose'][n:n + b - a] = variables[a:b, :3].astype(np.float32)
                cols['source'][n:n + b - a] = si
                lengths.append(b - a); n += b - a
            print(part, name, 'frames so far', n, 'episodes', len(lengths), flush=True)
        f.create_dataset('ep_len', data=np.asarray(lengths, np.int32))
        f.create_dataset('ep_offset', data=np.r_[0, np.cumsum(lengths)[:-1]].astype(np.int64))


if __name__ == '__main__':
    assert Path('/Volumes/Scratch/doomJepa').is_dir(), 'Scratch is not mounted'
    OUT.mkdir(parents=True, exist_ok=True)
    for part in ('val', 'train'):
        write(part, OUT / f'doom_{part}.h5')
