"""J2 with trained weights: planning latency and Core ML fidelity of the encoder and `pred2` (docs/PREREG.md).

    ext/venv/bin/python -m jepa.j2 --run ext/runs/pred2          # -> results/j2_pred2.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import coreml_cache
from jepa.latency import ELITE, ITERATIONS, SAMPLES, busy, timed
from jepa.model import Predictor, RolloutCost, load_dinov2
from jepa.stage1 import TRAIN, Source
from jepa.train import CHUNK, CONTEXT, ROLL, TOKENS, fixed_set

ROOT = Path(__file__).resolve().parents[1]


def export(module, shapes, out, path, precision):
    import fcntl
    import os
    import coremltools as ct
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Arms started together export the same package: one exports under the lock and renames it into place whole,
    # the others wait and reuse it. Two exports to one path broke R1's arm B on 2026-12-16.
    with open(path.parent / f'{path.stem}.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return path
        example = tuple(torch.randn(s) for s in shapes.values())
        with torch.no_grad():
            traced = torch.jit.trace(module, example)
        model = ct.convert(traced, inputs=[ct.TensorType(n, shape=s) for n, s in shapes.items()], outputs=[ct.TensorType(out)],
                           minimum_deployment_target=ct.target.macOS15,
                           compute_precision=ct.precision.FLOAT16 if precision == 'fp16' else ct.precision.FLOAT32)
        tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.mlpackage')
        model.save(str(tmp))
        os.replace(tmp, path)
    return path


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--windows', type=int, default=200)
    a = p.parse_args()
    out_dir = a.run / 'coreml'; out_dir.mkdir(exist_ok=True)
    ck = torch.load(a.run / 'model_last.pt', map_location='cpu', weights_only=True)
    mean, std = ck['mean'].numpy(), ck['std'].numpy()
    predictor = Predictor(TOKENS, 384, CONTEXT, CHUNK); predictor.load_state_dict(ck['model']); predictor.eval()
    cost = RolloutCost(predictor, ROLL).eval()
    encoder = load_dinov2(pool=2)
    enc_shapes = {'frame': (1, 3, 96, 128)}
    cost_shapes = {'z': (1, CONTEXT, TOKENS, 384), 'actions': (SAMPLES, ROLL, CHUNK * 8), 'goal': (1, TOKENS, 384)}

    sources = [Source(n, d, False) for n, d in TRAIN.items()]
    z_all, act_all = fixed_set(sources, 'a', 3000, 1)                    # the set jepa.train watches
    rng = np.random.default_rng(11)
    pick = np.sort(rng.choice(len(z_all), a.windows, replace=False))
    zn = (z_all[pick].astype(np.float32) - mean) / std                   # [W, 8, 48, 384]
    others = np.stack([rng.choice(np.delete(np.arange(len(z_all)), i), SAMPLES - 1, replace=False) for i in pick])
    actions = np.concatenate([act_all[pick][:, None], act_all[others]], 1).astype(np.float32)   # [W, 64, 4, 32]; 0 is the recorded one
    with torch.no_grad():
        ref = np.stack([cost(torch.from_numpy(zn[i:i + 1, :CONTEXT]), torch.from_numpy(actions[i]), torch.from_numpy(zn[i:i + 1, -1])).numpy()
                        for i in range(a.windows)])
    order = np.argsort(ref, 1)
    recorded_in_elite = float((np.argsort(order, 1)[:, 0] < ELITE).mean())
    frames = np.stack([np.asarray(sources[0].frames[t]) for t in np.linspace(sources[0].ranges['a'][0], sources[0].ranges['a'][1] - 1, 64).astype(int)])
    frames = np.ascontiguousarray(frames.transpose(0, 3, 1, 2)).astype(np.float32) / 255
    with torch.no_grad():
        enc_ref = encoder(torch.from_numpy(frames)).numpy()

    heavy, training = busy()
    result = {'what': f'J2 (docs/PREREG.md): planning latency and Core ML fidelity, run {a.run.name} step {ck["step"]}',
              'recorded_sequence_in_lowest_8_of_64_torch': round(recorded_in_elite, 3), 'heavy_process': heavy, 'training_beside': training,
              'configs': {}}
    print('recorded sequence among the 8 lowest-cost of 64 (torch float32):', result['recorded_sequence_in_lowest_8_of_64_torch'], flush=True)
    for precision, units in (('fp16', 'CPU_AND_GPU'), ('fp32', 'CPU_AND_GPU'), ('fp16', 'CPU_AND_NE')):
        t0 = time.time()
        enc = coreml_cache.load(export(encoder, enc_shapes, 'tokens', out_dir / f'encoder_{precision}.mlpackage', precision), units)
        roll = coreml_cache.load(export(cost, cost_shapes, 'cost', out_dir / f'rollout_{precision}.mlpackage', precision), units)
        load_s = round(time.time() - t0, 1)
        got = np.stack([roll.predict({'z': zn[i:i + 1, :CONTEXT], 'actions': actions[i], 'goal': zn[i:i + 1, -1]})['cost'] for i in range(a.windows)])
        finite = np.isfinite(got)
        rho = [spearman(got[i], ref[i]) if finite[i].all() else float('nan') for i in range(a.windows)]
        shared = [len(set(np.argsort(got[i])[:ELITE]) & set(order[i, :ELITE])) if finite[i].all() else 0 for i in range(a.windows)]
        enc_got = np.concatenate([enc.predict({'frame': frames[i:i + 1]})['tokens'] for i in range(len(frames))])
        z0, goal, frame = zn[:1, :CONTEXT], zn[:1, -1], frames[:1]
        prng = np.random.default_rng(0)

        def plan():
            enc.predict({'frame': frame})
            mu = np.zeros((ROLL, CHUNK * 8), np.float32); sigma = np.ones_like(mu)
            for _ in range(ITERATIONS):
                acts = mu + sigma * prng.standard_normal((SAMPLES, ROLL, CHUNK * 8), dtype=np.float32)
                elite = acts[np.argsort(roll.predict({'z': z0, 'actions': acts, 'goal': goal})['cost'])[:ELITE]]
                mu, sigma = elite.mean(0), elite.std(0)

        row = {'load_s': load_s, 'plan': timed(plan), 'rollout': timed(lambda: roll.predict({'z': z0, 'actions': actions[0], 'goal': goal})),
               'encoder': timed(lambda: enc.predict({'frame': frame})),
               'cost_finite_share': round(float(finite.mean()), 4), 'spearman_median': round(float(np.nanmedian(rho)), 4),
               'spearman_min': round(float(np.nanmin(rho)), 4), 'lowest_8_shared_mean': round(float(np.mean(shared)), 2),
               'cost_relative_error_median': round(float(np.nanmedian(np.abs(got - ref) / ref)), 5),
               'encoder_relative_error': round(float(np.linalg.norm(enc_got - enc_ref) / np.linalg.norm(enc_ref)), 5),
               'encoder_finite': bool(np.isfinite(enc_got).all())}
        row['latency_line'] = row['plan']['median_ms'] <= 250
        row['fidelity_line'] = bool(finite.all() and row['spearman_median'] >= 0.98 and row['lowest_8_shared_mean'] >= 6)
        result['configs'][f'{precision}_{units}'] = row
        print(precision, units, json.dumps(row), flush=True)
    c = result['configs']
    ok = lambda r: r['latency_line'] and r['fidelity_line']
    result['reading'] = 'pass' if ok(c['fp16_CPU_AND_GPU']) else 'pass in fp32' if ok(c['fp32_CPU_AND_GPU']) else 'fail'
    print('reading:', result['reading'], flush=True)
    (ROOT / 'results' / f'j2_{a.run.name}.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
