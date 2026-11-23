"""Record action-labelled Freedoom frames for the world model, development maps only (doom/map_split.json).

Two sources, one game configuration and one action encoding:

  random  Each episode warps the player (god mode, skill 3, monsters move) to a random standable point and walks a
          random policy with momentum (an action pattern held for 3-20 tics, biased to moving forward and turning) for
          --episode-tics tics, as in the POC, now with the delta turn button, USE and weapon selection.
  replay  Replays the per-tic button vectors from a doomANE agent run's telemetry.jsonl in a fresh game with the run's
          map, skill and seed, so the frames show real routes, doors, fights and deaths with the real inputs. Whether
          the replay stays in sync with the recorded positions is measured per tic and stored (`synced`); frames are
          valid action-conditioned data either way, since the engine rendered them from exactly these inputs.

Every tic records the 256x192 view with no HUD downscaled 2x to 128x96 RGB uint8, the 8-channel action that leads to
the next frame, x, y, angle and health, the episode id (training never crosses an episode boundary) and the sync flag.

Action encoding (float32, 8 channels): MOVE_FORWARD, MOVE_BACKWARD, MOVE_LEFT, MOVE_RIGHT, ATTACK, USE,
turn (the angle change in degrees from this frame to the next, divided by 10; the delta turn button's value for both
sources), weapon selection (slot / 7, or 0). The game's buttons are the agent's: MOVE_FORWARD, MOVE_BACKWARD,
MOVE_LEFT, MOVE_RIGHT, TURN_LEFT_RIGHT_DELTA, ATTACK, USE, SELECT_WEAPON1..7 (and SPEED when the run used it).

    ext/venv/bin/python -m jepa.record random --maps MAP04 MAP06 --frames 170000 170000
    ext/venv/bin/python -m jepa.record replay --runs-dir ~/code/doomANE/ext/doomLaya-dev/runs --maps MAP04 --frames 170000

Output goes to ext/data_jepa; ext/data (the shared MAP01-03 recordings) is read-only in this repo and is refused.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import vizdoom as vzd

ROOT = Path(__file__).resolve().parents[1]
SPLIT = json.loads((ROOT / 'doom/map_split.json').read_text())
H, W = 96, 128
ACTION_CHANNELS = ['MOVE_FORWARD', 'MOVE_BACKWARD', 'MOVE_LEFT', 'MOVE_RIGHT', 'ATTACK', 'USE', 'turn_deg_over_10', 'weapon_slot_over_7']
AGENT_BUTTONS = [vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_BACKWARD, vzd.Button.MOVE_LEFT, vzd.Button.MOVE_RIGHT,
                 vzd.Button.TURN_LEFT_RIGHT_DELTA, vzd.Button.ATTACK, vzd.Button.USE] + \
                [getattr(vzd.Button, f'SELECT_WEAPON{i}') for i in range(1, 8)]
# random-policy patterns over (forward, backward, left, right, turn_delta, attack, use, weapon) and their weights
TURNS = [-9, -6, -3, 3, 6, 9]
STUCK_TICS = 35   # random source: tics of a held movement key with no motion before the episode is cut
PATTERNS = [('fwd', 22), ('fwd_turn', 20), ('turn', 20), ('strafe', 10), ('back', 5), ('fwd_attack', 6), ('attack', 6),
            ('turn_attack', 6), ('use', 4), ('fwd_use', 3), ('weapon', 2), ('idle', 5)]


def make_game(doom_map, seed, skill=3, buttons=AGENT_BUTTONS, sectors=False, extra_args=(), always_run=True, resolution='RES_256X192'):
    game = vzd.DoomGame()
    game.set_doom_game_path(str(Path(vzd.__file__).parent / 'freedoom2.wad'))
    game.set_doom_map(doom_map)
    game.set_doom_skill(skill)
    game.set_seed(seed)
    game.set_screen_resolution(getattr(vzd.ScreenResolution, resolution))
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_sectors_info_enabled(sectors)
    game.set_render_hud(False)
    game.set_render_crosshair(False)
    game.set_render_messages(False)
    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_available_buttons(list(buttons))
    game.set_available_game_variables([vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y, vzd.GameVariable.ANGLE,
                                       vzd.GameVariable.HEALTH])
    game.set_episode_timeout(0)
    game.add_game_args(f'+freelook 0 +sv_cheats 1 +neverswitchonpickup 1 +cl_run {int(always_run)}')  # the agent's games had always-run on from late October
    for arg in extra_args:
        game.add_game_args(arg)
    game.init()
    return game


def downscale(frame):  # 192x256x3 -> 96x128x3, 2x2 mean
    f = frame.astype(np.uint16)
    return ((f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2]) // 4).astype(np.uint8)


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def encode(buttons, angle_delta):
    """The 8-channel action from a button vector over AGENT_BUTTONS (+SPEED) and the measured angle change."""
    a = np.zeros(8, np.float32)
    a[0:4] = [float(buttons[i] != 0) for i in range(4)]
    a[4] = float(buttons[5] != 0)
    a[5] = float(buttons[6] != 0)
    a[6] = np.clip(angle_delta / 10.0, -1.0, 1.0)
    for slot in range(1, 8):
        if buttons[6 + slot]:
            a[7] = slot / 7.0
            break
    return a


# ---- geometry helpers for random warps (from doomANE doom/vision/collect_frames.py) ----
def inside(x, y, lines):
    crossings = 0
    for ln in lines:
        (x1, y1), (x2, y2) = (ln.x1, ln.y1), (ln.x2, ln.y2)
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            crossings += 1
    return crossings % 2 == 1


def standable(sectors, x, y):
    for sector in sectors:
        if sector.lines and inside(x, y, sector.lines):
            return sector.ceiling_height - sector.floor_height >= 56
    return False


def random_point(sectors, rng):
    for _ in range(200):
        sector = rng.choice(sectors)
        if not sector.lines:
            continue
        xs = [v for ln in sector.lines for v in (ln.x1, ln.x2)]
        ys = [v for ln in sector.lines for v in (ln.y1, ln.y2)]
        x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
        if standable(sectors, x, y):
            return x, y
    return None


class Writer:
    def __init__(self, out, name, n):
        self.frames = np.lib.format.open_memmap(out / f'frames_{name}.npy', mode='w+', dtype=np.uint8, shape=(n, H, W, 3))
        self.actions = np.zeros((n, 8), np.float32)
        self.variables = np.zeros((n, 4), np.float32)
        self.episode = np.zeros(n, np.int32)
        self.synced = np.ones(n, np.uint8)
        self.n, self.i, self.out, self.name = n, 0, out, name

    def full(self):
        return self.i >= self.n

    def add(self, frame, action, variables, episode, synced=1):
        self.frames[self.i] = frame
        self.actions[self.i] = action
        self.variables[self.i] = variables
        self.episode[self.i] = episode
        self.synced[self.i] = synced
        self.i += 1

    def close(self, extra):
        self.frames.flush()
        np.savez(self.out / f'meta_{self.name}.npz', actions=self.actions, variables=self.variables, episode=self.episode,
                 synced=self.synced)
        (self.out / f'info_{self.name}.json').write_text(json.dumps({'frames': int(self.i), 'shape': [H, W, 3],
                                                                   'action_channels': ACTION_CHANNELS, **extra}, indent=1))


def random_pattern(rng):
    kind = rng.choices([k for k, _ in PATTERNS], [w for _, w in PATTERNS])[0]
    b = [0] * len(AGENT_BUTTONS)
    turn = rng.choice(TURNS)
    if kind in ('fwd', 'fwd_turn', 'fwd_attack', 'fwd_use'):
        b[0] = 1
    if kind == 'back':
        b[1] = 1
    if kind == 'strafe':
        b[rng.choice([2, 3])] = 1
    if kind in ('fwd_turn', 'turn', 'turn_attack'):
        b[4] = turn
    if kind in ('fwd_attack', 'attack', 'turn_attack'):
        b[5] = 1
    if kind in ('use', 'fwd_use'):
        b[6] = 1
    if kind == 'weapon':
        b[6 + rng.randint(1, 7)] = 1
    return b


def record_random(doom_map, n_frames, episode_tics, out, seed):
    rng = random.Random(seed)
    w = Writer(out, f'{doom_map}_random', n_frames)
    t0 = time.time()
    game = make_game(doom_map, seed, sectors=True)
    game.make_action([0] * len(AGENT_BUTTONS), 12)
    game.send_game_command('god'); game.send_game_command('give weapons'); game.send_game_command('give ammo')
    game.make_action([0] * len(AGENT_BUTTONS), 2)
    ep = stuck_episodes = 0
    while not w.full():
        state = game.get_state()
        if state is None or game.is_episode_finished():
            game.close(); game = make_game(doom_map, seed + ep + 1, sectors=True)
            game.make_action([0] * len(AGENT_BUTTONS), 12)
            game.send_game_command('god'); game.send_game_command('give weapons'); game.send_game_command('give ammo')
            game.make_action([0] * len(AGENT_BUTTONS), 2)
            continue
        point = random_point(state.sectors, rng)
        if point is None:
            continue
        game.send_game_command(f'warp {point[0]:.0f} {point[1]:.0f}')
        if rng.random() < 0.4:
            game.send_game_command(f'slot {rng.randint(1, 7)}')
        game.make_action([0] * len(AGENT_BUTTONS), 2)
        # face a random direction with the delta button
        target = rng.uniform(0, 360)
        for _ in range(60):
            err = wrap(target - game.get_game_variable(vzd.GameVariable.ANGLE))
            if abs(err) < 1:
                break
            b = [0] * len(AGENT_BUTTONS); b[4] = -max(-9, min(9, err))
            game.make_action(b, 1)
        game.make_action([0] * len(AGENT_BUTTONS), 3)
        tics, stuck, first = 0, 0, w.i
        while tics < episode_tics and not w.full() and stuck < STUCK_TICS:
            pattern = random_pattern(rng)
            for _ in range(rng.randint(3, 20)):
                if tics >= episode_tics or w.full() or stuck >= STUCK_TICS:
                    break
                state = game.get_state()
                if state is None or game.is_episode_finished():
                    break
                frame, var = downscale(state.screen_buffer), np.array(state.game_variables, np.float32)
                game.make_action(pattern, 1)
                after = game.get_state()
                angle_after = after.game_variables[2] if after is not None else var[2]
                w.add(frame, encode(pattern, wrap(angle_after - var[2])), var, ep)
                tics += 1
                # a warp can leave the player wedged where no key moves it: a quarter of the first recordings' frames
                moved = after is not None and np.hypot(after.game_variables[0] - var[0], after.game_variables[1] - var[1]) > 0.01
                stuck = 0 if moved else stuck + int(any(pattern[:4]))
            if game.is_episode_finished():
                break
        if stuck >= STUCK_TICS:   # a second of pushing with no motion: drop that second and end the episode here
            w.i -= STUCK_TICS
            stuck_episodes += 1
            if w.i - first < 2 * STUCK_TICS or np.ptp(w.variables[first:w.i, :2], 0).max() < 16:
                w.i = first        # it never got anywhere: drop the whole episode
        ep += 1
        if ep % 20 == 0:
            print(f'{doom_map} random: {w.i}/{n_frames} frames, {ep} episodes, {time.time() - t0:.0f} s', flush=True)
    game.close()
    w.close({'source': 'random', 'map': doom_map, 'episodes': ep, 'stuck_episodes': stuck_episodes,
             'episode_tics': episode_tics, 'seed': seed,
             'seconds': round(time.time() - t0, 1), 'fps': round(w.i / (time.time() - t0), 1)})
    print(doom_map, 'random done', w.i, 'frames', f'{time.time() - t0:.0f} s', flush=True)


def select_runs(runs_dir, doom_map, rng):
    """Runs on this map with per-tic telemetry, plain WAD, no inventory carry, shuffled."""
    runs = []
    for d in sorted(Path(runs_dir).iterdir()):
        if not (d / 'telemetry.jsonl').exists() or not (d / 'config.json').exists():
            continue
        try:
            args = json.loads((d / 'config.json').read_text())['args']
        except Exception:
            continue
        if args.get('map') != doom_map or args.get('wad') or args.get('carry_inventory') or args.get('dry') or args.get('load_state'):
            continue
        with (d / 'telemetry.jsonl').open() as f:   # only games that started on this map from tic 13 can be replayed from a fresh game
            first = json.loads(f.readline() or '{}')
        if first.get('map') != doom_map or first.get('tick') != 0 or first.get('engine_tic') != 13 or not first.get('buttons'):
            continue
        runs.append(d)
    rng.shuffle(runs)
    return runs


def record_replay(doom_map, n_frames, runs_dir, out, seed, max_run_frames=0):
    rng = random.Random(seed)
    w = Writer(out, f'{doom_map}_replay', n_frames)
    runs = select_runs(runs_dir, doom_map, rng)
    print(f'{doom_map} replay: {len(runs)} candidate runs', flush=True)
    t0 = time.time()
    used, ep, sync_hits, sync_total = [], 0, 0, 0
    for run in runs:
        if w.full():
            break
        args = json.loads((run / 'config.json').read_text())['args']
        rows = [json.loads(l) for l in (run / 'telemetry.jsonl').open()]
        rows = [r for r in rows if r.get('map', doom_map) == doom_map and 'buttons' in r]
        if len(rows) < 100:
            continue
        n_buttons = len(rows[0]['buttons'])
        buttons = AGENT_BUTTONS + ([vzd.Button.SPEED] if n_buttons == len(AGENT_BUTTONS) + 1 else [])
        if len(buttons) != n_buttons:
            print('  skip', run.name, 'button count', n_buttons, flush=True)
            continue
        extra = ['-nomonsters'] if args.get('no_monsters') else []
        seed_, skill_ = int(args.get('seed', 0)), int(args.get('skill', 3))
        give = [s_ for s_ in str(args.get('give', '') or '').split(',') if s_]

        def start(always_run):
            g_ = make_game(doom_map, seed_, skill_, buttons, extra_args=extra, always_run=always_run)
            for item in give:
                g_.send_game_command('give ' + item)
            g_.make_action([0] * n_buttons, 12)
            return g_

        def in_sync(g_, r_):
            gv = g_.get_state().game_variables
            return float(np.hypot(gv[0] - r_['x'], gv[1] - r_['y'])) < 8.0 and abs(wrap(gv[2] - r_['angle'])) < 3.0

        # the agent's always-run setting is not in the telemetry and changed over time: probe both on the first 150 tics
        probe = {}
        for always_run in (True, False):
            g_ = start(always_run)
            hits = 0
            for r_ in rows[:150]:
                if g_.get_state() is None:
                    break
                hits += in_sync(g_, r_)
                g_.make_action([float(v) for v in r_['buttons']], 1)
            g_.close()
            probe[always_run] = hits / 150
            if probe[always_run] > 0.95:
                break
        always_run = max(probe, key=probe.get)
        if probe[always_run] < 0.5:
            print('  skip', run.name, 'no sync in probe', probe, flush=True)
            continue
        game = start(always_run)
        run_hits = run_total = 0
        recent = []
        prev_episode = rows[0].get('episode', 0)
        for i, r in enumerate(rows):
            if w.full() or (max_run_frames and run_total >= max_run_frames):   # spread the frames over many games
                break
            if r.get('episode', 0) != prev_episode:
                prev_episode = r.get('episode', 0)
                game.new_episode(); ep += 1
                game.make_action([0] * n_buttons, 12)
            if game.is_episode_finished() or game.is_player_dead():
                game.new_episode(); ep += 1
                game.make_action([0] * n_buttons, 12)
            state = game.get_state()
            if state is None:
                continue
            frame, var = downscale(state.screen_buffer), np.array(state.game_variables, np.float32)
            synced = int(in_sync(game, r))
            recent.append(synced)
            if len(recent) > 70 and sum(recent[-70:]) < 35:   # the replay has left the recorded game: stop this run here
                w.i -= min(70, w.i)                              # drop the desynced tail
                break
            game.make_action([float(v) for v in r['buttons']], 1)
            after = game.get_state()
            angle_after = after.game_variables[2] if after is not None else var[2]
            run_total += 1; run_hits += synced
            w.add(frame, encode(r['buttons'], wrap(angle_after - var[2])), var, ep, synced)
        game.close()
        ep += 1
        sync_hits += run_hits; sync_total += run_total
        used.append({'run': run.name, 'rows': len(rows), 'frames_kept': run_total, 'always_run': always_run, 'synced_share': round(run_hits / max(run_total, 1), 3)})
        print(f'{doom_map} replay: {w.i}/{n_frames} frames after {len(used)} runs, last sync {run_hits / max(run_total, 1):.2f}, '
              f'{time.time() - t0:.0f} s', flush=True)
    w.close({'source': 'replay', 'map': doom_map, 'runs': used, 'episodes': ep, 'seed': seed,
             'synced_share': round(sync_hits / max(sync_total, 1), 3), 'seconds': round(time.time() - t0, 1),
             'fps': round(w.i / max(time.time() - t0, 1e-9), 1)})
    print(doom_map, 'replay done', w.i, 'frames', f'sync {sync_hits / max(sync_total, 1):.2f}', f'{time.time() - t0:.0f} s', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['random', 'replay'])
    p.add_argument('--maps', nargs='+', default=['MAP01'])
    p.add_argument('--frames', nargs='+', type=int, default=[60000])
    p.add_argument('--episode-tics', type=int, default=700)
    p.add_argument('--runs-dir', type=Path, default=Path.home() / 'code/doomANE/ext/doomLaya-dev/runs')
    p.add_argument('--out', type=Path, default=ROOT / 'ext/data_jepa')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--max-run-frames', type=int, default=15000, help='replay: frames taken from one run at most (0: all)')
    a = p.parse_args()
    for m in a.maps:
        assert m in SPLIT['development'], f'{m} is not a development map'
    assert a.out.resolve() != (ROOT / 'ext/data').resolve(), 'ext/data is the shared recording set, read-only in this repo'
    a.out.mkdir(parents=True, exist_ok=True)
    for m in a.maps:
        assert not (a.out / f'frames_{m}_{a.mode}.npy').exists(), f'{m} {a.mode} is already recorded in {a.out}'
    for doom_map, n in zip(a.maps, a.frames):
        if a.mode == 'random':
            record_random(doom_map, n, a.episode_tics, a.out, a.seed)
        else:
            record_replay(doom_map, n, a.runs_dir, a.out, a.seed, a.max_run_frames)


if __name__ == '__main__':
    main()
