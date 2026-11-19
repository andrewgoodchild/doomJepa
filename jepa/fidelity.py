"""Encoder fidelity: this repo's DINOv2 ViT-S/14 against Meta's reference code, on real frames.

Meta's code is run from a local clone (ext/cache/repos/dinov2, commit 7764ea0), fetched with the author's permission on
2026-11-18.

    TORCH_HOME=ext/cache/torch ext/venv/bin/python -m jepa.fidelity      # -> results/j6_fidelity.json

Meta's model interpolates the position embedding with an offset of 0.1 (`interpolate_offset`); this repo's does not.
Each source is compared at Meta's default and with the offset set to 0.
Both models get the same weights file and the same 168x224 input; the patch tokens after the final norm are compared.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from jepa.model import DINOV2_S14, load_dinov2
from jepa.stage1 import TRAIN, Source

ROOT = Path(__file__).resolve().parents[1]


def main():
    ours = load_dinov2(pool=1).eval()
    ref = torch.hub.load(str(ROOT / 'ext/cache/repos/dinov2'), 'dinov2_vits14', source='local', pretrained=False).eval()
    ref.load_state_dict(torch.load(ROOT / DINOV2_S14, map_location='cpu', weights_only=True))
    rng, rows = np.random.default_rng(0), {}
    for name, d in TRAIN.items():
        s = Source(name, d, False)
        idx = np.sort(rng.choice(len(s.episode), 32, replace=False))
        x = torch.from_numpy(np.stack([s.frames[i] for i in idx])).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            a = ours(x)                                                     # [32, 192, 384]
            big = F.interpolate(x, size=ours.size, mode='bilinear', align_corners=False)
        rows[name] = {}
        for offset in (0.1, 0.0):
            ref.interpolate_offset = offset
            with torch.no_grad():
                b = ref.forward_features((big - ours.mean) / ours.std)['x_norm_patchtokens']
            cos = F.cosine_similarity(a, b, dim=-1)
            rows[name][f'offset_{offset}'] = {'max_abs_difference': round(float((a - b).abs().max()), 5), 'mean_abs_difference': round(float((a - b).abs().mean()), 5),
                                              'reference_mean_abs': round(float(b.abs().mean()), 4), 'min_cosine': round(float(cos.min()), 5), 'mean_cosine': round(float(cos.mean()), 5)}
        print(name, rows[name], flush=True)
    (ROOT / 'results/j6_fidelity.json').write_text(json.dumps({'what': 'this repo\'s DINOv2 ViT-S/14 against Meta\'s code, same weights, 32 frames a source', 'sources': rows}, indent=1))


if __name__ == '__main__':
    main()
