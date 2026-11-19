"""J5 diagnostic after gate 3 (not registered): ext/venv/bin/python -m jepa.j5_actcheck -> results/j5_action_check.json"""
import json

import numpy as np
import torch
from jepa import j5
from jepa.j3 import IDLE, RUN, Env, Models, setup
from jepa.model import Predictor
from jepa.train import CONTEXT, TOKENS
ROOT = j5.ROOT
batch = j5.Batch(Models('oracle_latent', head=True))
preds = {}
for name, run in (('pred2', RUN), ('top1', ROOT / 'ext/runs/top1'), ('top2', ROOT / 'ext/runs/top2')):
    if not (run / 'model_last.pt').exists():
        continue
    ck = torch.load(run / 'model_last.pt', map_location='cpu', weights_only=True)
    p = Predictor(TOKENS, 384, CONTEXT, ck['config']['chunk']); p.load_state_dict(ck['model'])
    preds[name] = (p.eval().to('mps'), ck['config']['chunk'])
pairs = j5.subset(json.loads((ROOT / 'results/j3_pairs_deva.json').read_text()), 10)
rng = np.random.default_rng(5)
envs, rows = {}, {k: [] for k in preds}
allacts = [(t, m) for t in range(len(j5.TURNS)) for m in range(len(j5.MOVES))]
for pair in pairs:
    env = envs.setdefault(pair['map'], Env(pair['map'], 'j5_actcheck'))
    setup(env, pair)
    frames = [env.frame()]
    for _ in range(48):
        env.step(IDLE); frames.append(env.frame())
    true = allacts[rng.integers(len(allacts))]
    b = j5.macro_buttons(*true)
    for _ in range(16):
        env.step(b)
    with torch.no_grad():
        zt = batch.encode(env.frame()[None])
        for name, (p, chunk) in preds.items():
            z = batch.encode(np.stack([frames[-1 - (CONTEXT - 1 - i) * chunk] for i in range(CONTEXT)]))[None].expand(len(allacts), -1, -1, -1)
            table = torch.from_numpy(j5.macro_table(chunk)).to('mps')
            a = torch.stack([table[t, m] for t, m in allacts])
            for _ in range(16 // chunk):
                z = torch.cat([z[:, 1:], p(z, a).unsqueeze(1)], 1)
            err = ((z[:, -1] - zt) ** 2).mean((1, 2)).cpu().numpy()
            order = np.argsort(err)
            rank = int(np.where(order == allacts.index(true))[0][0])
            best = allacts[order[0]]
            rows[name].append({'rank': rank, 'turn_right': best[0] == true[0], 'move_right': best[1] == true[1],
                               'err_true': float(err[allacts.index(true)]), 'err_spread': float(err.max() - err.min()),
                               'copy': float(((batch.encode(frames[-1][None]) - zt) ** 2).mean())})
for env in envs.values():
    env.close()
out = {}
for name, r in rows.items():
    out[name] = {'states': len(r), 'top1': round(np.mean([x['rank'] == 0 for x in r]), 3), 'top5': round(np.mean([x['rank'] < 5 for x in r]), 3),
                 'median_rank_of_42': float(np.median([x['rank'] for x in r])), 'best_has_true_turn': round(np.mean([x['turn_right'] for x in r]), 3),
                 'best_has_true_move': round(np.mean([x['move_right'] for x in r]), 3), 'error_true_action': round(np.mean([x['err_true'] for x in r]), 3),
                 'error_spread_over_actions': round(np.mean([x['err_spread'] for x in r]), 3), 'error_copy_last': round(np.mean([x['copy'] for x in r]), 3)}
    print(name, out[name])
(ROOT / f'results/{"j7" if "top2" in preds else "j5"}_action_check.json').write_text(json.dumps({'what': 'Action diagnostic (J5, after gate 3; J7 with top2): one random macro action executed in the engine for 16 tics from 60 development starts; rank of the true action among 42 by the error of the predicted latent to the true next latent (chance: top1 0.024, turn 0.143, move 0.167)', **out}, indent=1))
