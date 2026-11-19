"""J8, T4: the trained LeWM as two TorchScript files this repo's planner can load without H-JEPA's packages.

    cd ext/runs/j8/H-JEPA/h_jepa && PYTHONPATH=..:. <H-JEPA venv>/bin/python <this repo>/jepa/j8_export.py doom_lewm

(Use absolute paths for the interpreter and the script: `ext` is a symlink, so `../..` does not lead back here.)

-> ext/runs/j8/export/<run>/encoder.pt   uint8 frames [n, 96, 128, 3] -> latents [n, 192]
   ext/runs/j8/export/<run>/rollout.pt   z [1, 3, 192], past [1, 2, 32], actions [64, 4, 32], goal [1, 192] -> cost [64]
   ext/runs/j8/export/<run>/check.json   one-step error on part a with the true, a shuffled and no action

Actions are the recorder's 8 channels a tic, standardised with the training normaliser and joined over 4 tics.
`past` holds the two chunks executed between the three context frames; `actions` are the four planned chunks.
The rollout is JEPA.rollout's loop with a history of 3; the cost is the mean squared difference of the last
predicted latent to the goal's, as JEPA.criterion with cost_last_n = 1 (up to a constant factor).
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / 'ext/runs/j8/home'
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HISTORY, STEPS, SAMPLES = 3, 4, 64


class Encoder(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, frames):
        return self.encoder((frames.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std)


class Rollout(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def latents(self, z, past, actions):
        n = actions.shape[0]
        emb = z.expand(n, -1, -1)
        act = self.model.action_embed(torch.cat([past.expand(n, -1, -1), actions], 1))       # [n, 2 + STEPS, D]
        for t in range(STEPS):
            nxt = self.model.predict(emb[:, -HISTORY:], act[:, t:t + HISTORY])[:, -1:]
            emb = torch.cat([emb, nxt], 1)
        return emb[:, HISTORY:]

    def forward(self, z, past, actions, goal):
        return ((self.latents(z, past, actions)[:, -1] - goal) ** 2).mean(1)


def check(model, enc, stats):
    """One-step prediction on part a (doom_val.h5): frames 4 tics apart inside one episode."""
    rng = np.random.default_rng(5)
    with h5py.File(HOME / 'doom_val.h5') as f:
        off, ln = f['ep_offset'][:], f['ep_len'][:]
        rows = []
        while len(rows) < 512:
            e = rng.integers(len(off))
            if ln[e] > 4 * (HISTORY + 1):
                rows.append(off[e] + rng.integers(0, ln[e] - 4 * HISTORY - 1))
        rows = np.sort(np.array(rows))
        px = np.stack([f['pixels'][r:r + 4 * HISTORY + 1:4] for r in rows])                 # [n, 4, 96, 128, 3]
        ac = np.stack([f['action'][r:r + 4 * HISTORY] for r in rows])                       # [n, 12, 8]
    ac = ((ac - stats['mean']) / stats['std']).reshape(len(rows), HISTORY, 32).astype(np.float32)
    with torch.no_grad():
        z = enc(torch.from_numpy(px.reshape(-1, 96, 128, 3))).reshape(len(rows), HISTORY + 1, -1)
        act = torch.from_numpy(ac)

        def err(a):
            return float(((model.predict(z[:, :HISTORY], model.action_embed(a))[:, -1] - z[:, -1]) ** 2).mean())
        return {'pairs': len(rows), 'true_action': err(act), 'shuffled_action': err(act[torch.randperm(len(act), generator=torch.Generator().manual_seed(0))]),
                'copy_last': float(((z[:, HISTORY - 1] - z[:, -1]) ** 2).mean()), 'latent_variance': float(z.var(0).mean())}


def main():
    run = sys.argv[1]
    folder = HOME / f'ckpts/doom/{run}/seed42'
    model = torch.load(folder / f'{run}_object.ckpt', map_location='cpu', weights_only=False).get_level(1).eval()
    stats = torch.load(folder / 'normalizer.pt', weights_only=False)['stats']['action']
    out = ROOT / 'ext/runs/j8/export' / run
    out.mkdir(parents=True, exist_ok=True)
    enc, roll = Encoder(model.encoder).eval(), Rollout(model).eval()
    report = check(model, enc, stats)
    with torch.no_grad():
        frames = torch.randint(0, 255, (8, 96, 128, 3), dtype=torch.uint8)
        te = torch.jit.trace(enc, frames, check_trace=False)
        args = tuple(torch.randn(*s) for s in ((1, HISTORY, 192), (1, HISTORY - 1, 32), (SAMPLES, STEPS, 32), (1, 192)))
        tr = torch.jit.trace(roll, args, check_trace=False)
        f2, a2 = torch.randint(0, 255, (3, 96, 128, 3), dtype=torch.uint8), tuple(torch.randn_like(a) for a in args)
        report['trace_encoder_max_diff'] = float((te(f2) - enc(f2)).abs().max())
        report['trace_rollout_max_diff'] = float((tr(*a2) - roll(*a2)).abs().max())
    te.save(str(out / 'encoder.pt')); tr.save(str(out / 'rollout.pt'))
    np.savez(out / 'action_stats.npz', mean=stats['mean'], std=stats['std'])
    (out / 'check.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
