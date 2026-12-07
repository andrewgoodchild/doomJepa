"""J13 (docs/PREREG.md): purposeful walks between random places, steered by a code navigator. No monsters.

    ext/venv/bin/python -m jepa.j13_record --maps MAP01 MAP02 MAP03 --frames 170000 165000 165000

The navigator is doomLaya's (not public; the checkout carries an Apache 2.0 licence file), read from a local checkout (set DOOMLAYA to its path); nothing there
is edited and none of it is copied here. It needs `shapely` in this repo's venv. The game configuration, the frame
(256x192 halved to 128x96) and the 8-channel action are jepa/record.py's, so the output reads like its sources:
frames_<MAP>_nav.npy, meta_<MAP>_nav.npz and info_<MAP>_nav.json in ext/data_jepa.

Each episode: warp to a random walkable grid cell, face a random direction, pick as the goal a random cell the
navigator can reach from there, and walk to within 48 units of it. The player has all keys and god mode. Beside the
navigator's steering there are two rules: USE after 6 tics of pushing forward without moving, and not again for 70
tics (a second press would shut a door that is opening); after 140 such tics the grid edge is blocked and the route
planned again, as doomANE's executor does. An episode that has not arrived
in 2,100 tics, or that spent more than 210 tics stalled, is dropped whole.
"""
import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import vizdoom as vzd

from jepa.record import AGENT_BUTTONS, ROOT, SPLIT, Writer, downscale, encode, make_game, wrap

LAYA = Path(os.environ.get('DOOMLAYA', Path.home() / 'code/doomANE/ext/doomLaya-dev'))      # a checkout of doomLaya
OUT = ROOT / 'ext/data_jepa'
V = vzd.GameVariable
N = len(AGENT_BUTTONS)
ARRIVE, MAX_TICS, MIN_CELLS, USE_AFTER, USE_WAIT, REJECT_AFTER, MAX_STALL = 48, 2100, 200, 6, 70, 140, 210
IDLE = [0] * N


def navigator(game, doom_map):
    sys.path.insert(0, str(LAYA))
    from doomlib.mission import map_data, navigator_doors
    from doomlib.navigation import Navigator
    data = map_data(Path(vzd.__file__).parent / 'freedoom2.wad', doom_map)
    sectors = game.get_state().sectors
    nav = Navigator(sectors, navigator_doors(data), data['teleports'])
    closed = sorted({i for m in data['switches'] if m['kind'] == 'door' for i in m['sectors']
                     if sectors[i].ceiling_height - sectors[i].floor_height < 56})     # switch doors shut at the start
    return nav, tuple(nav.key_blocks), closed


def start_game(doom_map, seed):
    game = make_game(doom_map, seed, sectors=True, extra_args=('-nomonsters',))
    game.make_action(IDLE, 12)
    game.send_game_command('god'); game.send_game_command('give keys')
    game.make_action(IDLE, 2)
    return game


def record(doom_map, n_frames, seed):
    rng = random.Random(seed)
    w = Writer(OUT, f'{doom_map}_nav', n_frames)
    game = start_game(doom_map, seed)
    nav, keys, closed = navigator(game, doom_map)

    def state():
        return dict(x=game.get_game_variable(V.POSITION_X), y=game.get_game_variable(V.POSITION_Y),
                    z=game.get_game_variable(V.POSITION_Z), angle=game.get_game_variable(V.ANGLE), keys=keys,
                    closed_remote_doors=closed)

    nav.observe(state(), 0)
    free = sorted(nav.free)
    t0, tick, ep, tried, dropped, lengths, visited, stall_kept = time.time(), 0, 0, 0, 0, [], set(), 0
    while not w.full():
        if game.get_state() is None or game.is_episode_finished():
            game.close(); game = start_game(doom_map, seed + tried + 1)
        cell = rng.choice(free)
        reach = sorted(nav.reachable(nav.point(cell)))
        if len(reach) < MIN_CELLS:
            continue
        a, b = nav.point(cell), nav.point(rng.choice(reach))
        tried += 1
        game.send_game_command(f'warp {a[0]:.0f} {a[1]:.0f}')
        game.make_action(IDLE, 2)
        target = rng.uniform(0, 360)
        for _ in range(60):
            err = wrap(target - game.get_game_variable(V.ANGLE))
            if abs(err) < 1:
                break
            turn = IDLE.copy(); turn[4] = -max(-9, min(9, err))
            game.make_action(turn, 1)
        game.make_action(IDLE, 3)
        nav.path = []; nav.blocked.clear(); nav.blocked_at.clear(); nav.failed_request = None
        rows, still, arrived, used, stalled = [], 0, False, -USE_WAIT, 0
        for _ in range(MAX_TICS):
            st = game.get_state()
            if st is None or game.is_episode_finished():
                break
            s = state()
            nav.update_floors(st.sectors); nav.observe(s, tick)
            if math.dist((s['x'], s['y']), b) < ARRIVE:
                arrived = True
                break
            act, _ = nav.steer(s, tick, b)
            still = still + 1 if act[0] and math.hypot(*nav.velocity) < 0.5 else 0
            stalled += still > 0
            if still >= USE_AFTER and tick - used >= USE_WAIT:      # a second USE on a door that is opening would shut it
                act[6] = 1.0; used = tick
            if still >= REJECT_AFTER:
                nav.reject(tick); still = 0
            buttons = [float(v) for v in act] + [0.0] * (N - 7)
            frame, var = downscale(st.screen_buffer), np.array(st.game_variables, np.float32)
            game.make_action(buttons, 1)
            tick += 1
            after = game.get_state()
            angle_after = after.game_variables[2] if after is not None else var[2]
            rows.append((frame, encode(buttons, wrap(angle_after - var[2])), var))
        if not arrived or len(rows) < 8 or stalled > MAX_STALL:
            dropped += 1
            continue
        for frame, action, var in rows:
            if w.full():
                break
            w.add(frame, action, var, ep)
        ep += 1; lengths.append(len(rows)); stall_kept += stalled; visited.add(nav.nearest(a)); visited.add(nav.nearest(b))
        if ep % 50 == 0:
            print(f'{doom_map} nav: {w.i}/{n_frames} frames, {ep} episodes kept, {dropped} dropped, {time.time() - t0:.0f} s', flush=True)
    game.close()
    w.close({'source': 'nav', 'map': doom_map, 'episodes': ep, 'tried': tried, 'dropped': dropped, 'seed': seed,
             'median_tics': float(np.median(lengths)), 'max_tics': int(max(lengths)), 'cells': len(free), 'stalled_share': round(stall_kept / max(1, sum(lengths)), 3), 'max_stalled_tics': MAX_STALL,
             'arrive_units': ARRIVE, 'max_episode_tics': MAX_TICS, 'navigator': 'doomLaya-dev doomlib.navigation, read from doomANE',
             'seconds': round(time.time() - t0, 1), 'fps': round(w.i / (time.time() - t0), 1)})
    print(doom_map, 'nav done', w.i, 'frames', ep, 'episodes', dropped, 'dropped', f'{time.time() - t0:.0f} s', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--maps', nargs='+', required=True)
    p.add_argument('--frames', nargs='+', type=int, required=True)
    p.add_argument('--seed', type=int, default=13)
    p.add_argument('--out', help='another folder under ext/ (smoke tests)')
    a = p.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out)
    assert Path('/Volumes/Scratch/doomJepa').is_dir(), 'Scratch is not mounted'
    assert 'ext/data' not in str(OUT.resolve()) or 'doomJepa' in str(OUT.resolve()), 'ext/data is read-only here'
    OUT.mkdir(parents=True, exist_ok=True)
    for doom_map, n in zip(a.maps, a.frames):
        assert doom_map in SPLIT['development'], f'{doom_map} is not a development map'
        record(doom_map, n, a.seed)


if __name__ == '__main__':
    main()
