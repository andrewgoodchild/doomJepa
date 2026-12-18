"""Collapse check (2026-12-18): is the output of a Doom-trained encoder spread over frames, or one shared vector?

For the encoder output H (CLS token) and the projector output Z of each checkpoint, on 2,400 recorded frames
(400 evenly spaced from each MAP01-03 recording), CPU, batches of 32:
  centred_energy_share = tr(Cov) / (d * mean(x^2)), the share of energy that varies from frame to frame
                         (SADL, arXiv 2611.21596, calls an encoder collapsed below 0.05 and degraded below 0.5);
  effective_rank       = exp(entropy of the covariance eigenvalues).

    PYTHONPATH=$PWD <venv_lewm>/bin/python jepa/collapse.py lewm lewm_doom_c/weights_epoch_42.pt ...
    cd ext/runs/j8/H-JEPA/h_jepa && PYTHONPATH=..:. <venv_hjepa>/bin/python <repo>/jepa/collapse.py hjepa doom_lewm ...

Each call merges its rows into results/collapse_check.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / 'ext/runs/j8/home'
OUT = ROOT / 'results/collapse_check.json'
SOURCES = [f'{m}_{k}' for m in ('MAP01', 'MAP02', 'MAP03') for k in ('random', 'replay')]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
N_PER, IMG = 400, 96


def frames():
    out = []
    for s in SOURCES:
        f = np.load(ROOT / f'ext/data/frames_{s}.npy', mmap_mode='r')
        out.append(np.stack([f[i] for i in np.linspace(0, len(f) - 1, N_PER).astype(int)]))
    x = torch.from_numpy(np.concatenate(out)).permute(0, 3, 1, 2).float() / 255
    return (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)


def stats(x):
    x = x.double()
    c = x - x.mean(0, keepdim=True)
    cov = c.T @ c / len(x)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
    p = ev / ev.sum()
    return {'centred_energy_share': round(float(cov.diagonal().mean() / x.square().mean()), 4),
            'effective_rank': round(float(torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum())), 1),
            'top_eigen_share': round(float(p[0]), 4), 'dims_for_99pct': int((p.cumsum(0) < 0.99).sum()) + 1,
            'dim': x.shape[1]}


def measure(encode, x):
    H, Z = [], []
    with torch.no_grad():
        for i in range(0, len(x), 32):
            h, z = encode(x[i:i + 32])
            H.append(h.float()), Z.append(z.float())
    return {'H': stats(torch.cat(H)), 'Z': stats(torch.cat(Z))}


def lewm(ckpts, x):
    """le-wm's own repository (J10 part C): frames resized as its eval transform."""
    sys.path.insert(0, str(ROOT))
    from jepa import j10c                                                      # registers le-wm's JEPA class
    from stable_worldmodel.wm.utils import load_pretrained
    h, w = x.shape[-2:]
    if h != IMG:
        x = F.interpolate(x, size=(IMG, round(w * IMG / h)), mode='bilinear', antialias=True, align_corners=False)
    rows = {}
    for ck in ckpts:
        model = load_pretrained(ck, cache_dir=str(HOME)).eval()

        def encode(b, model=model):
            hh = model.encoder(b, interpolate_pos_encoding=True).last_hidden_state[:, 0]
            return hh, model.projector(hh)
        rows[f'lewm_repo/{ck}'] = measure(encode, x)
    return rows


def hjepa(runs, x):
    """Checkpoints trained through H-JEPA's code (J8): loaded and scaled as jepa/j8_embed.py."""
    rows = {}
    for run in runs:
        model = torch.load(HOME / f'ckpts/doom/{run}/seed42/{run}_object.ckpt', map_location='cpu', weights_only=False)
        enc = model.get_level(1).encoder.eval()

        def encode(b, enc=enc):
            hh = enc.encoder(b)
            hh = hh.last_hidden_state[:, 0] if hasattr(hh, 'last_hidden_state') else hh
            hh = hh[:, 0] if hh.ndim == 3 else hh                              # taken to be the CLS token
            return hh, enc(b)
        rows[f'hjepa_code/{run}'] = measure(encode, x)
    return rows


def main():
    mode, names = sys.argv[1], sys.argv[2:]
    x = frames()
    rows = {'lewm': lewm, 'hjepa': hjepa}[mode](names, x)
    out = json.loads(OUT.read_text()) if OUT.exists() else {
        'what': 'Collapse check of the Doom-trained encoders (jepa/collapse.py): H = encoder output, Z = projector output',
        'frames': len(x), 'sources': SOURCES, 'runs': {}}
    out['runs'].update(rows)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    for k, v in rows.items():
        print(k, json.dumps(v), flush=True)


if __name__ == '__main__':
    main()
