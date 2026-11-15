"""J4, third design: a close-range comparator of a frame with a goal frame (docs/PREREG.md, "arrival by sight").

    ext/venv/bin/python -m jepa.arrive        # -> ext/runs/pred2/arrivehead.pt

B's head with new weights, trained only on pairs of memory nodes of MAP01-03 (training-split poses re-rendered in
the no-monsters game) that lie within 320 units of each other, to regress log(1 + pose distance), capped at 6.
"""
import time

import numpy as np
import torch
import torch.nn as nn

from jepa.costhead import CostHead
from jepa.j3 import RUN
from jepa.j4 import distance
from jepa.memory import Memory

STEPS, LR, BATCH, CAP = 15000, 3e-4, 256, 6.0
DEVICE = 'mps'


def main():
    rng = np.random.default_rng(600); torch.manual_seed(600)
    memories = [Memory(m) for m in ('MAP01', 'MAP02', 'MAP03')]
    head = CostHead().to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), LR)
    t0, run = time.time(), []
    for step in range(STEPS):
        m = memories[step % 3]
        i = rng.integers(0, m.n, BATCH)
        radius = rng.choice([64.0, 160.0, 320.0], BATCH, p=[0.5, 0.3, 0.2])
        j = np.array([rng.choice(nb) for nb in (m.tree.query_ball_point(m.pose[a, :2], r) for a, r in zip(i, radius))])
        y = torch.from_numpy(np.log1p(np.minimum(distance(m.pose[i], m.pose[j]), CAP)).astype(np.float32)).to(DEVICE)
        loss = nn.functional.smooth_l1_loss(head(m.lat[torch.from_numpy(i).to(DEVICE)].float(), m.lat[torch.from_numpy(j).to(DEVICE)].float()), y)
        opt.zero_grad(); loss.backward(); opt.step()
        run.append(loss.item())
        if step % 1000 == 0 or step == STEPS - 1:
            print(f'arrival head step {step} loss {np.mean(run):.4f} {time.time() - t0:.0f} s', flush=True)
            run = []
    torch.save({'head': head.state_dict()}, RUN / 'arrivehead.pt')


if __name__ == '__main__':
    main()
