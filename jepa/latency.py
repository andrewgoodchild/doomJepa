"""J2a: planning latency on the Neural Engine with untrained weights (docs/PREREG.md).

    ext/venv/bin/python -m jepa.latency                 # the whole grid, one child process per measurement
    ext/venv/bin/python -m jepa.latency --only unrolled_ane_T12_k4 --units CPU_AND_NE

Packages go to ext/runs/j2a/, one JSON line per measurement to ext/runs/j2a/measurements.jsonl, and the summary to
results/j2a_latency.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'ext/runs/j2a'
UNITS = ['CPU_AND_NE', 'CPU_AND_GPU', 'CPU_ONLY']
SAMPLES, ITERATIONS, HORIZON, CONTEXT, LATENT, ELITE = 64, 3, 16, 4, 384, 8
TIMEOUT = 1200


def grid():
    configs = []
    for tokens in (12, 48, 192):
        for chunk in (4, 1):
            for mode, layout in (('unrolled', 'plain'), ('unrolled', 'ane'), ('step', 'plain')):
                configs.append({'name': f'{mode}_{layout}_T{tokens}_k{chunk}', 'mode': mode, 'layout': layout,
                                'tokens': tokens, 'chunk': chunk, 'steps': HORIZON // chunk})
    return configs


def sized(name):
    """A grid configuration with another predictor size: '<grid name>_d<width>x<depth>', e.g. unrolled_plain_T48_k4_d256x6."""
    base, _, size = name.rpartition('_d')
    dim, depth = (int(v) for v in size.split('x'))
    cfg = next(c for c in grid() if c['name'] == base)
    return {**cfg, 'name': name, 'dim': dim, 'depth': depth}


def build_predictor(cfg):
    from jepa.model import AnePredictor, Predictor
    dim = cfg.get('dim', 384)
    return (AnePredictor if cfg['layout'] == 'ane' else Predictor)(cfg['tokens'], LATENT, CONTEXT, cfg['chunk'], dim=dim,
                                                                   depth=cfg.get('depth', 12), heads=dim // 64)


def export(cfg):
    """Trace the graph with random weights and save it as an fp16 ML program (skipped when it exists)."""
    import coremltools as ct
    import torch
    from jepa.model import AnePredictor, Predictor, RolloutCost, VitEncoder

    path = RUN / f"{cfg['name']}.mlpackage"
    if path.exists():
        return path
    torch.manual_seed(0)
    if cfg['name'] == 'encoder':
        module, shapes = VitEncoder(), {'frame': (1, 3, 96, 128)}
        out = 'tokens'
    else:
        t, k = cfg['tokens'], cfg['chunk']
        predictor = build_predictor(cfg)
        if cfg['mode'] == 'unrolled':
            module = RolloutCost(predictor, cfg['steps'])
            shapes = {'z': (1, CONTEXT, t, LATENT), 'actions': (SAMPLES, cfg['steps'], k * 8), 'goal': (1, t, LATENT)}
            out = 'cost'
        else:
            module, shapes = predictor, {'z': (SAMPLES, CONTEXT, t, LATENT), 'a': (SAMPLES, k * 8)}
            out = 'next'
    module.eval()
    example = tuple(torch.randn(s) for s in shapes.values())
    with torch.no_grad():
        traced = torch.jit.trace(module, example)
    model = ct.convert(traced, inputs=[ct.TensorType(n, shape=s) for n, s in shapes.items()],
                       outputs=[ct.TensorType(out)], minimum_deployment_target=ct.target.macOS15,
                       compute_precision=ct.precision.FLOAT16)
    model.save(str(path))
    return path


def ne_share(package, units):
    """Share of the main function's operations whose preferred device is the Neural Engine / GPU / CPU."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    import coreml_cache
    plan = MLComputePlan.load_from_path(str(coreml_cache.compiled_path(package)),
                                        compute_units=getattr(ct.ComputeUnit, units))
    counts = {}
    for op in plan.model_structure.program.functions['main'].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is not None:
            kind = type(usage.preferred_compute_device).__name__.replace('ML', '').replace('ComputeDevice', '')
            counts[kind] = counts.get(kind, 0) + 1
    total = sum(counts.values())
    return {k: round(v / total, 3) for k, v in counts.items()}


def busy():
    """Heavy processes running beside the measurement (over 50 % of a core), and whether one is a training run."""
    rows = subprocess.run(['ps', '-Ao', 'pcpu=,command='], capture_output=True, text=True).stdout.splitlines()
    heavy = []
    for row in rows:
        cpu, _, cmd = row.strip().partition(' ')
        if float(cpu) > 50 and 'jepa.latency' not in cmd:
            heavy.append(f'{float(cpu):.0f}% {cmd.strip()[:80]}')
    training = any('wm.train' in r or 'jepa.train' in r for r in rows)
    return heavy, training


def stats(ms):
    return {'median_ms': round(float(np.median(ms)), 2), 'p95_ms': round(float(np.percentile(ms, 95)), 2), 'n': len(ms)}


def timed(fn, warm=3, n=30):
    for _ in range(warm):
        t0 = time.perf_counter(); fn(); first = time.perf_counter() - t0
    ms = []
    for _ in range(5 if first > 3 else n):
        t0 = time.perf_counter(); fn(); ms.append((time.perf_counter() - t0) * 1e3)
    return stats(ms)


def measure(cfg, units):
    """One (configuration, compute unit) measurement, run in its own process."""
    import coreml_cache
    rng = np.random.default_rng(0)
    heavy, training = busy()
    t0 = time.time()
    encoder = coreml_cache.load(export({'name': 'encoder'}), units)
    package = export(cfg)
    model = coreml_cache.load(package, units)
    load_s = round(time.time() - t0, 1)
    t, k, steps = cfg['tokens'], cfg['chunk'], cfg['steps']
    frame = rng.random((1, 3, 96, 128), dtype=np.float32)
    z0 = rng.standard_normal((1, CONTEXT, t, LATENT), dtype=np.float32)
    goal = rng.standard_normal((1, t, LATENT), dtype=np.float32)

    def encode():
        return encoder.predict({'frame': frame})['tokens']

    def rollout(actions):
        if cfg['mode'] == 'unrolled':
            return model.predict({'z': z0, 'actions': actions, 'goal': goal})['cost']
        z = np.repeat(z0, SAMPLES, 0)
        for s in range(steps):
            nxt = model.predict({'z': z, 'a': actions[:, s]})['next']
            z = np.concatenate([z[:, 1:], nxt[:, None]], 1)
        return ((z[:, -1] - goal) ** 2).mean((1, 2))

    def plan():
        encode()
        mu = np.zeros((steps, k * 8), np.float32); sigma = np.ones_like(mu)
        for _ in range(ITERATIONS):
            actions = mu + sigma * rng.standard_normal((SAMPLES, steps, k * 8), dtype=np.float32)
            elite = actions[np.argsort(rollout(actions))[:ELITE]]
            mu, sigma = elite.mean(0), elite.std(0)
        return mu

    fixed = rng.standard_normal((SAMPLES, steps, k * 8), dtype=np.float32)
    result = {**cfg, 'units': units, 'load_s': load_s, 'plan': timed(plan), 'rollout': timed(lambda: rollout(fixed)),
              'encoder': timed(encode), 'placement': ne_share(package, units), 'heavy': heavy, 'training_beside': training,
              'finite': bool(np.isfinite(rollout(fixed)).all()), 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    return result


def measure_torch(cfg, device='mps'):
    """The same planning call in PyTorch on the GPU (MPS, fp16), without Core ML: the other way to use that chip."""
    import torch
    from jepa.model import AnePredictor, Predictor, RolloutCost, VitEncoder

    heavy, training = busy()
    torch.manual_seed(0)
    t, k, steps = cfg['tokens'], cfg['chunk'], cfg['steps']
    encoder = VitEncoder().eval().half().to(device)
    predictor = build_predictor(cfg).eval().half().to(device)
    cost = RolloutCost(predictor, steps)
    gen = torch.Generator(device='cpu').manual_seed(0)
    frame = torch.rand(1, 3, 96, 128, generator=gen).half().to(device)
    z0 = torch.randn(1, CONTEXT, t, LATENT, generator=gen).half().to(device)
    goal = torch.randn(1, t, LATENT, generator=gen).half().to(device)
    rng = np.random.default_rng(0)

    @torch.no_grad()
    def encode():
        return encoder(frame).float().cpu().numpy()

    @torch.no_grad()
    def rollout(actions):
        return cost(z0, torch.from_numpy(actions).half().to(device), goal).float().cpu().numpy()

    def plan():
        encode()
        mu = np.zeros((steps, k * 8), np.float32); sigma = np.ones_like(mu)
        for _ in range(ITERATIONS):
            actions = mu + sigma * rng.standard_normal((SAMPLES, steps, k * 8), dtype=np.float32)
            elite = actions[np.argsort(rollout(actions))[:ELITE]]
            mu, sigma = elite.mean(0), elite.std(0)
        return mu

    fixed = rng.standard_normal((SAMPLES, steps, k * 8), dtype=np.float32)
    return {**cfg, 'units': 'TORCH_MPS', 'plan': timed(plan), 'rollout': timed(lambda: rollout(fixed)),
            'encoder': timed(encode), 'heavy': heavy, 'training_beside': training,
            'finite': bool(np.isfinite(rollout(fixed)).all()), 'time': time.strftime('%Y-%m-%d %H:%M:%S')}


def engine_baseline():
    """The real engine stepping the planner's 3,072 tics (no save-state restores): a lower bound for engine-oracle CEM."""
    import random

    from jepa.record import AGENT_BUTTONS, make_game, random_pattern
    rng = random.Random(0)
    game = make_game('MAP01', 7)
    game.make_action([0] * len(AGENT_BUTTONS), 12)
    game.send_game_command('god')
    tics = SAMPLES * ITERATIONS * HORIZON
    ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        done = 0
        while done < tics:
            pattern = random_pattern(rng)
            game.make_action(pattern, 4); done += 4
            if game.is_episode_finished():
                game.new_episode()
        ms.append((time.perf_counter() - t0) * 1e3)
    game.close()
    return {'tics': tics, **stats(ms)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--only', nargs='*', help='configuration names (default: the whole grid)')
    p.add_argument('--units', nargs='*', default=UNITS)
    p.add_argument('--child', nargs=2, metavar=('NAME', 'UNITS'), help='internal: measure one and print JSON')
    p.add_argument('--log', default='measurements.jsonl')
    p.add_argument('--wait-hours', type=float, default=6, help='wait this long for a training run to end before each measurement')
    a = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    configs = {c['name']: c for c in grid()}
    if a.child:
        cfg = configs[a.child[0]] if a.child[0] in configs else sized(a.child[0])
        print('RESULT ' + json.dumps(measure_torch(cfg) if a.child[1] == 'TORCH_MPS' else measure(cfg, a.child[1])), flush=True)
        return
    log = RUN / a.log
    names = a.only or list(configs)
    baseline = engine_baseline()
    print('engine baseline', baseline, flush=True)
    for name in names:
        for units in a.units:
            waited = time.time()
            while busy()[1] and time.time() - waited < a.wait_hours * 3600:   # never time beside a training run
                time.sleep(60)
            t0 = time.time()
            row = {**(configs[name] if name in configs else sized(name)), 'units': units}
            try:
                out = subprocess.run([sys.executable, '-m', 'jepa.latency', '--child', name, units], cwd=ROOT,
                                     capture_output=True, text=True, timeout=TIMEOUT)
                lines = [l for l in out.stdout.splitlines() if l.startswith('RESULT ')]
                row = json.loads(lines[-1][7:]) if lines else {**row, 'failed': (out.stderr or out.stdout)[-600:]}
            except subprocess.TimeoutExpired:
                row['failed'] = f'timeout after {TIMEOUT} s'
            row['wall_s'] = round(time.time() - t0, 1)
            with log.open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(name, units, row.get('plan', row.get('failed')), row.get('placement'), f"{row['wall_s']} s", flush=True)
    rows = [json.loads(l) for l in log.open()]
    summary = {'what': 'J2a planning latency, untrained weights (docs/PREREG.md)', 'machine': 'Mac Studio M5 Max 64 GB',
               'planning_call': {'samples': SAMPLES, 'iterations': ITERATIONS, 'horizon_tics': HORIZON, 'context': CONTEXT},
               'pass_line_ms': 250, 'engine_baseline': baseline, 'measurements': rows}
    (ROOT / 'results' / f"j2a_latency{'' if a.log == 'measurements.jsonl' else '_' + Path(a.log).stem}.json").write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
