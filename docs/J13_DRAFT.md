# J13 (draft, NOT registered): purposeful walks from a code navigator as training data

Drafted 2026-11-27, while J12 was training and before any J12 reading. Nothing here is binding. It is moved into
`docs/PREREG.md`, with any changes the author asks for, only after J12 is read and before any J13 recording
beyond the probe below.

**Question.** The models that failed on Doom were trained on two kinds of recording: random walks (half the
frames) and replays of doomANE's full games (half). The replays are purposeful but narrow: 107 long games with
monsters, each following much the same route through its level. The papers that report goal-reaching train on
many short purposeful routes between varied places. Does that kind of recording change the result?

**The teacher.** doomLaya's `Navigator` (the route-finder doomANE uses; Apache 2.0; read from
`~/code/doomANE/ext/doomLaya-dev`, nothing there edited). It builds a 16-unit grid from the level's sectors and
steers along a shortest path. The recorder adds one rule: press USE when pushing forward without moving (doors).

**Recording (`jepa/j13_record.py`, to be written).**
- MAP01–03, no monsters, the game configuration, picture size (256 × 192 halved to 128 × 96) and 8-channel
  action of `jepa/record.py`.
- Each episode: warp to a random grid cell reachable from the level's start without keys, pick another such cell
  as the goal, walk there. An episode that has not arrived within 2,100 tics is dropped whole.
- 500,000 frames kept, split across the three maps as the replays are (170,000 / 165,000 / 165,000), written to
  `ext/data_jepa`. The first 90 % of each source is for training, as elsewhere.

**Training.** The J12 recipe and settings unchanged (Temporal-Distance-JEPA, `variant=td_jepa`, 96 × 128, 42
epochs), on a dataset in which the three replay sources are swapped for the three navigator sources. The random
sources stay. Same number of frames, so the same number of steps as J12. One training run.

**Runs.** J12's two runs, unchanged: the planner on the 60 development pairs under the `td_jepa` and `mse`
costs, and the real-engine arm on J11's 160 pairs under both costs.

**Draft lines.**
- **Planner:** the recordings "help" if J13's `td_jepa` minus J12's `td_jepa` on the same 60 pairs is above zero
  with the paired interval above zero. It "beats the first planner" if it is above arm A's 0.300 with the
  interval above zero.
- **Engine arm:** the cost "lifts the ceiling" if J13's `td_jepa` is above J11's low arm (0.406) with the
  interval above zero, and is "better than J12's" if above J12's `td_jepa` engine arm likewise.
- Anything else is a miss, reported as one.

**Said before the run.**
- The claim changes from "pictures only" to "pictures at test time, a code teacher that knows the level's
  geometry during recording". No position or geometry is given to the model in training or at test.
- The test pairs were drawn from the old recordings. Goals lying on the replays' routes may now be less
  familiar to the model; goals elsewhere more.
- The walker runs forward and turns (the navigator caps its turn output at 6 a tic), with brief braking
  moves, so sideways and backward walking comes almost only from the random half.
- Cells behind key doors are not visited. MAP01: 7,795 of 12,005 cells are reachable without keys.

**Open, to settle before registration.**
1. **Whether to run it at all** if J12 passes all its lines (then the cost was the problem and this becomes an
   improvement, not a diagnosis).
2. **Which environment records.** The navigator needs `shapely` and doomLaya's `doomlib` on the path. Either
   `shapely` is added to this repo's venv (frames then come from the same ViZDoom 1.3.2 as all other
   recordings), or the recorder runs in doomLaya's venv (patched ViZDoom 1.3.1). The first is preferred.
3. **Swap or add.** Swapping the replays out keeps the step count equal to J12's. Adding the walks to all the
   old data is the other choice and makes training half as long again.
4. **MAP04/06.** Not recorded in this draft; the engine arm's MAP04/06 pairs then test the cost on maps the
   model never saw, as in J12.

**Probe (2026-11-27, seen before this draft; not a result).** `ext/runs/j13/probe.py`, run in doomLaya's venv:
12 random pairs on MAP01 with no monsters, straight-line distance 225 to 1,697 units. 9 arrived, in 24 to 364
tics. 3 never left the start region in 2,100 tics (cause not looked into; such episodes would be dropped). The
navigator's seven outputs are in the same order as this repo's first seven buttons.
