"""A short clip for the README: six test episodes of the first planner (arm A), side by side. Not a reading.

    ext/venv/bin/python -m jepa.demo play       # reruns the six episodes, frames to ext/runs/demo/
    ext/venv/bin/python -m jepa.demo render     # -> docs/media/planner.gif and planner.mp4 (needs ffmpeg)

Six slots, two a map: a success and a failure that started 64 to 256 units from the goal, a success and a failure
from 256 to 512, and two failures beyond 512: two in six, near the measured 0.33. Each slot takes the first pair of
its map in results/j3_test_A.json with that outcome and is run again with J3's code and seed. The rerun does not
always repeat (the planner runs on the GPU); where it ends the other way the next pair is tried, so the clip is
chosen to show the measured rate, and is an illustration only.
"""
import json
import subprocess
import sys

import numpy as np

from jepa import j3
from jepa.record import ROOT, make_game

OUT = ROOT / 'ext/runs/demo'
MEDIA = ROOT / 'docs/media'
WANT = [('MAP01', 64, 256, True), ('MAP02', 64, 256, False), ('MAP03', 256, 512, True), ('MAP01', 256, 512, False),
        ('MAP02', 512, 1e9, False), ('MAP03', 512, 1e9, False)]
EVERY = 3                                           # one frame kept in three tics: 11.7 frames a second at game speed


class Env(j3.Env):
    def step(self, b, tics=1):
        super().step(b, tics)
        if self.shots is not None and not self.finished():
            self.count += 1
            if self.count % EVERY == 0:
                self.shots.append(self.game.get_state().screen_buffer.copy()); self.poses.append(self.pose())


def candidates(doom_map, lo, hi, ok):
    pairs = {(p['source'], p['t'], p['k']): p for p in json.loads((ROOT / 'results/j3_pairs_test.json').read_text())}
    rows = [r for r in json.loads((ROOT / 'results/j3_test_A.json').read_text())['episodes'] if not r['cross']]
    return [pairs[(r['source'], r['t'], r['k'])] for r in rows
            if pairs[(r['source'], r['t'], r['k'])]['map'] == doom_map and lo <= r['start_distance'] < hi and r['success'] == ok]


def walls(doom_map):
    g = make_game(doom_map, 1, sectors=True, extra_args=('-nomonsters',))
    lines = [(l.x1, l.y1, l.x2, l.y2) for s in g.get_state().sectors for l in s.lines if l.is_blocking]
    g.close()
    return np.array(sorted(set(lines)), np.float32)


def play():
    OUT.mkdir(parents=True, exist_ok=True)
    models, envs, tried = j3.Models('A'), {}, []
    for i, (doom_map, lo, hi, ok) in enumerate(WANT):
        if doom_map not in envs:
            envs[doom_map] = Env(doom_map, 'demo'); envs[doom_map].shots = None
        env = envs[doom_map]
        for n, pair in enumerate(candidates(doom_map, lo, hi, ok)[:8]):
            env.shots = None
            env.reset(); env.goto(pair['goal'])
            goal = env.game.get_state().screen_buffer.copy()
            env.shots, env.poses, env.count = [], [], 0
            row = j3.run_model(env, pair, models, np.random.default_rng([7, pair['t'], pair['k']]))
            tried.append({'slot': i, 'map': doom_map, 't': pair['t'], 'k': pair['k'], 'recorded': ok, 'rerun': row['success']})
            print(i, doom_map, round(pair['start_distance']), 'recorded', ok, 'rerun', row['success'], round(row['final_position_error']), flush=True)
            if row['success'] == ok:
                break
        np.savez_compressed(OUT / f'clip{i}.npz', frames=np.stack(env.shots), poses=np.stack(env.poses), goal=goal, walls=walls(doom_map),
                            meta=json.dumps({**{k: pair[k] for k in ('map', 'start', 'goal', 'start_distance')}, **row}))
    (OUT / 'tried.json').write_text(json.dumps(tried, indent=1))
    for env in envs.values():
        env.close()


def render():
    from PIL import Image, ImageDraw, ImageFont
    font = lambda s: ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', s)
    f_s, f_m, f_b = font(11), font(13), font(17)
    clips = []
    for i in range(6):
        d = np.load(OUT / f'clip{i}.npz')
        clips.append({k: d[k] for k in ('frames', 'poses', 'goal', 'walls')} | {'meta': json.loads(str(d['meta']))})
    W, H, STRIP, TOP, GAP = 256, 192, 100, 46, 6
    n, hold = max(len(c['frames']) for c in clips), 22
    GREEN, RED, INK, PAPER = (60, 200, 110), (230, 80, 70), (235, 235, 235), (18, 18, 22)

    def minimap(c, upto, done):
        m = c['meta']
        pts = np.vstack([c['poses'][:, :2], [m['goal'][:2]], [m['start'][:2]]])
        lo, hi = pts.min(0) - 96, pts.max(0) + 96
        span = max((hi - lo)[0] / 124, (hi - lo)[1] / (STRIP - 6))
        mid = (lo + hi) / 2
        to = lambda x, y: (62 + (x - mid[0]) / span, STRIP / 2 - (y - mid[1]) / span)
        im = Image.new('RGB', (128, STRIP), (30, 30, 36)); dr = ImageDraw.Draw(im)
        for x1, y1, x2, y2 in c['walls']:
            if max(x1, x2) > lo[0] and min(x1, x2) < hi[0] and max(y1, y2) > lo[1] and min(y1, y2) < hi[1]:
                dr.line([to(x1, y1), to(x2, y2)], fill=(120, 120, 130), width=1)
        gx, gy = to(*m['goal'][:2]); r = max(3, 64 / span)
        dr.ellipse([gx - r, gy - r, gx + r, gy + r], outline=GREEN, width=2)
        path = [to(*p[:2]) for p in c['poses'][:upto + 1]]
        if len(path) > 1:
            dr.line(path, fill=(250, 210, 80), width=2)
        x, y = path[-1]; a = np.deg2rad(c['poses'][min(upto, len(c['poses']) - 1), 2])
        dr.line([(x, y), (x + 7 * np.cos(a), y - 7 * np.sin(a))], fill=INK, width=2)
        dr.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(GREEN if m['success'] else RED) if done else INK)
        return im

    def tile(c, t):
        m, last = c['meta'], len(c['frames']) - 1
        k, done = min(t, last), t >= last
        im = Image.new('RGB', (W, H + STRIP), PAPER)
        im.paste(Image.fromarray(c['frames'][k]), (0, 0))
        im.paste(Image.fromarray(c['goal']).resize((128, STRIP), Image.LANCZOS), (0, H))
        im.paste(minimap(c, k, done), (128, H))
        dr = ImageDraw.Draw(im)
        left = float(np.hypot(*(c['poses'][k, :2] - np.array(m['goal'][:2]))))
        dr.rectangle([0, 0, W, 17], fill=(0, 0, 0)); dr.text((5, 2), f"{m['map']}   {left:4.0f} units to go", font=f_m, fill=INK)
        dr.rectangle([0, H - 4, int(W * k / max(last, 1)), H], fill=(250, 210, 80))
        dr.rectangle([0, H, 62, H + 14], fill=(0, 0, 0)); dr.text((4, H + 1), 'goal picture', font=f_s, fill=INK)
        if done:
            colour = GREEN if m['success'] else RED
            dr.rectangle([0, 0, W - 1, H + STRIP - 1], outline=colour, width=4)
            text = 'REACHED' if m['success'] else f"MISSED by {m['final_position_error']:.0f} units"
            if not m['success'] and m['final_position_error'] <= 64:
                text = 'MISSED: facing the wrong way'
            box = dr.textbbox((0, 0), text, font=f_b)
            dr.rectangle([W / 2 - box[2] / 2 - 8, 84, W / 2 + box[2] / 2 + 8, 112], fill=colour)
            dr.text((W / 2 - box[2] / 2, 88), text, font=f_b, fill=(0, 0, 0))
        return im

    wins = sum(c['meta']['success'] for c in clips)
    frames_dir = OUT / 'png'; frames_dir.mkdir(exist_ok=True)
    for old in frames_dir.glob('*.png'):
        old.unlink()
    for t in range(n + hold):
        page = Image.new('RGB', (3 * W + 4 * GAP, TOP + 2 * (H + STRIP) + 3 * GAP), PAPER)
        dr = ImageDraw.Draw(page)
        dr.text((GAP, 5), 'doomJepa: six attempts to walk to the place in a goal picture, 10 seconds each', font=f_b, fill=INK)
        dr.text((GAP, 27), f'{wins} of these 6 arrive. Over 300 tests the planner arrives 1 time in 3; it fails when the goal is far.', font=f_m, fill=(170, 170, 175))
        for i, c in enumerate(clips):
            page.paste(tile(c, t), (GAP + (i % 3) * (W + GAP), TOP + GAP + (i // 3) * (H + STRIP + GAP)))
        page.save(frames_dir / f'{t:04d}.png')
    MEDIA.mkdir(parents=True, exist_ok=True)
    fps = f'{35 / EVERY:.3f}'
    src = ['-framerate', fps, '-i', str(frames_dir / '%04d.png')]
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *src, '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    str(MEDIA / 'planner.mp4')], check=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *src, '-vf', 'fps=8,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle',
                    str(MEDIA / 'planner.gif')], check=True)
    for f in ('planner.mp4', 'planner.gif'):
        print(f, round((MEDIA / f).stat().st_size / 1e6, 2), 'MB')


if __name__ == '__main__':
    {'play': play, 'render': render}[sys.argv[1]]()
