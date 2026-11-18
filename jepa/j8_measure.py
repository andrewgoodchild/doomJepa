"""J8, T2/T3 (docs/PREREG.md): J5's encoder check on the trained LeWM latent.

    ext/venv/bin/python -m jepa.j8_measure doom_lewm doom_lewm_idm      # -> results/j8_encoders.json

Same triplets (seed 31) and place queries (seed 37) as jepa/bakeoff.py; the latents come from jepa/j8_embed.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from jepa import bakeoff
from jepa.stage1 import TRAIN, Source

ROOT = Path(__file__).resolve().parents[1]


class Lewm:
    def __init__(self, run):
        self.name, self.dir, self.maps = run, ROOT / 'ext/runs/j8/latents' / run, {}

    def features(self, s, idx):
        if s.name not in self.maps:
            self.maps[s.name] = np.load(self.dir / f'latents_{s.name}.npy', mmap_mode='r')
        order = np.argsort(idx)
        out = np.empty((len(idx), 1, 192), np.float32)
        out[order, 0] = self.maps[s.name][idx[order]]
        return torch.from_numpy(out)


def main():
    sources = [Source(n, d, False) for n, d in TRAIN.items()]
    path = ROOT / 'results/j8_encoders.json'
    out = json.loads(path.read_text()) if path.exists() else {}
    for run in sys.argv[1:]:
        enc = Lewm(run)
        row = {'cost': {s.name: bakeoff.cost_agreement(s, enc, np.random.default_rng(31)) for s in sources}, 'place': {}}
        for m in ('MAP01', 'MAP02', 'MAP03'):
            row['place'][m] = bakeoff.place_recall([s for s in sources if s.name.startswith(m)], enc, np.random.default_rng(37))
        for kind in ('raw', 'standardised'):
            row[f'mean_{kind}'] = {k: round(float(np.mean([row['cost'][s.name][kind][k] for s in sources])), 3)
                                   for k in ('agreement', 'agreement_near', 'agreement_far', 'spearman')}
        row['mean_place_recall'] = round(float(np.mean([v['recall'] for v in row['place'].values()])), 3)
        out[run] = row
        path.write_text(json.dumps(out, indent=1))
        print(run, json.dumps({k: row[k] for k in ('mean_raw', 'mean_standardised', 'mean_place_recall')}), flush=True)


if __name__ == '__main__':
    main()
