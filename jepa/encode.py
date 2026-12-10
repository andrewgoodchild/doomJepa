"""Encode recorded frames to frozen DINOv2 latents once, so probes and the predictor train from a memmap.

Each frames_<name>.npy [N,96,128,3] becomes latents_<name>.npy [N,48,384] float16 (the 16x12 patch tokens averaged
2x2 to 8x6, the size J2a fixed) under ext/runs/latents/dinov2s14_p2/.

    ext/venv/bin/python -m jepa.encode --data ext/data --sources MAP01_random MAP01_replay ...
    ext/venv/bin/python -m jepa.encode --data ext/data_jepa --sources MAP04_random MAP06_random
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from jepa.model import load_dinov2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ext/runs/latents/dinov2s14_p2'
POOL = 2


def check(enc, frames, stored, name, n=64):
    """The stored rows against the same frames encoded one at a time on the CPU. The latents of 2026-11-11 failed
    this by 40 to 98 % (batched pooling on MPS, docs/LAB_NOTEBOOK.md 2026-12-11); float16 storage alone costs 1e-7."""
    cpu = load_dinov2(pool=POOL)
    worst = 0.0
    for i in np.sort(np.random.default_rng(0).choice(len(frames), n, replace=False)):
        x = torch.from_numpy(np.ascontiguousarray(frames[i])[None]).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            ref = cpu(x)[0].numpy()
        worst = max(worst, float(((stored[i].astype(np.float32) - ref) ** 2).mean() / (ref ** 2).mean()))
    print(f'{name} check: worst relative squared error of {n} rows against single-frame CPU encoding {worst:.2e}', flush=True)
    assert worst < 1e-4, f'{name}: stored latents differ from the single-frame CPU encoding'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=ROOT / 'ext/data')
    p.add_argument('--sources', nargs='+', required=True)
    p.add_argument('--batch', type=int, default=256)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    enc = load_dinov2(pool=POOL).to('mps')
    for name in a.sources:
        frames = np.load(a.data / f'frames_{name}.npy', mmap_mode='r')
        final = OUT / f'latents_{name}.npy'
        if final.exists():
            print(name, 'already encoded', flush=True)
            continue
        tmp = OUT / f'latents_{name}.partial.npy'
        out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=(len(frames), 48, 384))
        t0 = time.time()
        for i in range(0, len(frames), a.batch):
            x = torch.from_numpy(np.ascontiguousarray(frames[i:i + a.batch])).to('mps').permute(0, 3, 1, 2).float() / 255
            with torch.no_grad():
                out[i:i + a.batch] = enc(x).cpu().numpy().astype(np.float16)
            if (i // a.batch) % 100 == 0:
                print(f'{name} {i}/{len(frames)} {i / max(time.time() - t0, 1e-9):.0f} frames/s', flush=True)
        out.flush(); del out
        check(enc, frames, np.load(tmp, mmap_mode='r'), name)
        tmp.rename(final)
        print(name, 'done', f'{time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
