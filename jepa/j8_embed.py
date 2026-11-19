"""J8, T2/T3: the trained LeWM latent of every recorded frame. Run in the H-JEPA environment, from its h_jepa folder:

    cd ext/runs/j8/H-JEPA/h_jepa && PYTHONPATH=..:. <H-JEPA venv>/bin/python <this repo>/jepa/j8_embed.py doom_lewm [epoch]

(Use absolute paths for the interpreter and the script: `ext` is a symlink, so `../..` does not lead back here.)

-> ext/runs/j8/latents/<run>[_epochN]/latents_<source>.npy, float16 [frames, 192]. The model is the object H-JEPA
saved; frames are scaled and normalised as its training loop does.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA, HOME = ROOT / 'ext/data', ROOT / 'ext/runs/j8/home'
SOURCES = [f'{m}_{k}' for m in ('MAP01', 'MAP02', 'MAP03') for k in ('random', 'replay')]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def main():
    run, epoch = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    name = f'{run}_epoch_{epoch}_object.ckpt' if epoch else f'{run}_object.ckpt'
    model = torch.load(HOME / f'ckpts/doom/{run}/seed42/{name}', map_location='cpu', weights_only=False)
    encoder = model.get_level(1).encoder.to('mps').eval()
    mean, std = (torch.tensor(v, device='mps').view(1, 3, 1, 1) for v in (MEAN, STD))
    out_dir = ROOT / 'ext/runs/j8/latents' / (f'{run}_epoch{epoch}' if epoch else run)
    out_dir.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        frames = np.load(DATA / f'frames_{source}.npy', mmap_mode='r')
        out = np.lib.format.open_memmap(out_dir / f'latents_{source}.npy', 'w+', np.float16, (len(frames), 192))
        with torch.no_grad():
            for i in range(0, len(frames), 512):
                x = torch.from_numpy(np.ascontiguousarray(frames[i:i + 512])).to('mps').permute(0, 3, 1, 2).float().div(255)
                out[i:i + 512] = encoder((x - mean) / std).float().cpu().numpy()
        out.flush()
        print(source, len(frames), flush=True)


if __name__ == '__main__':
    main()
