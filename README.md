# doomJepa

Can an agent in a Doom level walk to a nearby spot it has only been shown a picture of, just by imagining what
its next few moves would look like? This project built one that tries, on one Mac, with no reward and no map.

**The result is mostly negative.** The agent gets there about half the time when the spot is a room or less away,
and rarely beyond that. Comparing what it sees with a picture of the goal says almost nothing until the goal is close,
so the planner has to look far enough ahead to get close, and its learned model of the game is not accurate enough to do
that. With the real game standing in for the learned model, and a network trained to score progress, looking 3.7 seconds
ahead doubled the success rate. Of some fifteen other attempts to do better, only a memory of the map helped, and it
helped with far goals.

The project ran from November to December 2026 and is finished. Every pass mark was written down before its run,
and the misses are reported as misses.

![Six attempts by the planner to reach a goal picture; two arrive](docs/media/planner.gif)

*Six attempts at game speed, 10 seconds each. Large view: what the agent sees. Bottom left: the goal picture it was
given. Bottom right: its path on the map, with the goal as a green circle. Two arrive; the four that miss are the
far ones. The six were picked to look like the measured success rate, so they are an illustration and not a result.
They show an earlier training of the planner than the one scored below (`jepa/demo.py`; a sharper copy is
`docs/media/planner.mp4`).*

## The task

The agent is shown a picture of a spot in the same level and has 10 seconds to walk there. An attempt succeeds if
the agent ends within 64 map units of where the picture was taken (two player-widths), facing within 30° of the
same way. Every score below is the share of attempts that succeeded, so 0.38 means 38 in 100.

This is navigation, not playing Doom: monsters are switched off, the agent never fires, and nothing asks it to finish
a level. "Win the level" is not a picture, so getting to a place is the part of Doom that this method can be asked to
do. Reaching a goal image is also the standard test in the planning papers the project follows.

Start and goal come from the same recording of play, 2 to 5 seconds apart, so the recorded player did walk from one
to the other. The median distance is about 230 units and the longest about 1,100. A door is typically 64 to 128 units
wide and a room a few hundred across, so most goals are in the same room or the next one. In 78% of the tests nothing
stands between the start and the goal spot, though only 35% of goals lie inside the agent's first view.

This was meant as the first rung. Longer ranges and fights were to come next, but the planner never did well enough
here to justify them, and the rest of the project went into finding out why.

## How it works

JEPA (Joint-Embedding Predictive Architecture) is the idea of predicting the future as a compact summary of a
picture, not as the picture itself. The agent has three parts, following the published DINO-WM recipe:

1. **An encoder** turns each game frame into a list of numbers that summarises it, called a *latent*. It is DINOv2, a
   published image model, used as it comes and never retrained.
2. **A predictor** (the *world model*) takes the last few latents and some button presses and guesses the next
   latent. It was trained here on about a million recorded frames.
3. **A planner** tries many sequences of button presses in imagination and carries out the one whose imagined ending
   looks most like the goal picture. It looks 16 tics ahead, about half a second (the game runs at 35 tics a second).

The planner's measure of "looks most like" is called the *cost*: here, the distance between two latents. Nothing has
to draw pixels and nothing needs a reward. One planning step takes 162 ms.

## What happened

| Who is playing | Success rate |
|---|---|
| Random button presses | 0.02 |
| **The planner** | **0.38** |
| The planner with the real game as its simulator, still judging by picture | 0.40 |
| The same, but judging by true distance to the goal | 0.89 |
| Replaying the buttons pressed in the recording | 0.75 |

*300 tests on three levels, MAP01–03. The two real-game rows use 120 of them and the replay row 150. The replay is not
exact, because each test starts from the recorded spot but not from the recorded game's full state.*

The planner is far better than chance. Looking half a second ahead, a perfect simulator does not improve it: on the 120
tests where both were run, it scores 0.40 with its learned model and 0.40 with the real game. A perfect way to judge
progress more than doubles the score. So at this short range the learned model is good enough, and the judging is what
fails. Looking further ahead changes that (see "Looking further ahead" below).

On two maps its predictor never trained on, the planner scores 0.31. That is still far above chance, but it is a real
drop: comparing like with like (near goals, recordings of random walking), it goes from 0.52 to 0.35. With the real game
as the simulator the score drops too, from 0.57 to 0.44, so most of the loss is not the learned model's.

The planner fails with distance:

| Distance from start to goal | Share of the tests | The planner | Real game, judging by picture | Real game, judging by true distance |
|---|---|---|---|---|
| Under 256 units | 55% | 0.52 | 0.53 | 0.96 |
| 256 to 512 units | 31% | 0.29 | 0.28 | 0.83 |
| Over 512 units | 15% | 0.05 | 0.00 | 0.67 |

*The last row is thin: 44 tests for the planner and 12 for the real-game columns.*

### Why pictures are a poor guide

![Picture cost along 300 walks that reach their goal](results/costpath.png)

Each grey line is a walk that does reach its goal, read right to left. The blue line is how different the current view
and the goal picture are judged to be, and the red dashed line is the true distance left. The picture cost falls by
only 8% on the way down to 256 units from the goal, less than it varies from one walk to the next. A planner that
looks half a second ahead has almost nothing to rank until it is within one or two hundred units.

Hidden goals explain only part of this. Where something was in the way (a wall, a closed door or a ledge) the planner
succeeded in 0.20 of tests, against 0.44 with a clear line. Even so, 132 of its 185 failures had nothing between the
agent and the goal.

The likely reasons, which are a reading of these results and not separate measurements:

- Two places a corridor apart share nothing on screen. Their latents are simply "different", and the size of the
  difference says nothing about direction.
- Many corridors look alike, and the planner has no memory of where it has been.
- Nothing within half a second of the player looks any more like a distant goal.

## Looking further ahead

If pictures only help near the goal, one answer is to look far enough ahead to get near it. Stage J5 tried 128 tics, or
3.7 seconds, on 60 development tests:

| How progress is judged | Real game as the simulator | Learned predictor |
|---|---|---|
| Plain picture similarity | 0.43 | not run |
| A network trained to score progress from two pictures | **0.68** | **0.23** |
| True distance to the goal | 0.83 | not possible |

*The half-second planner scores 0.33 on the same 60 tests.*

- **Pictures can guide the agent to far goals.** On goals 256 units or more away, the trained network with the real game
  scores 0.65. The half-second planner scores 0.08 on the same tests.
- **At this range the learned model is the bigger problem.** Swapping the real game for the learned predictor costs 0.45
  (95% interval 0.30 to 0.60). Swapping true distance for the trained picture score costs 0.15 (0.02 to 0.28).
- **The predictor was never trained for this.** It learned from rollouts of 4 steps and was asked for 32. A second one
  with longer steps did worse, 0.05, because it paid too little attention to the buttons.

This is the most promising result here and also a thin one. It is a single run on 60 development tests, and the scoring
network learned from position labels on the same three maps, so it may partly know them. The obvious next step, a
predictor trained for long rollouts, was not tried.

## What was tried to fix it

Each attempt was a separate experiment. The codes in brackets match the documents in `docs/`, and the table at the end
of this section lists them all.

**A better way to judge progress.** Looking half a second ahead, none of the replacements for plain picture similarity
beat it. The trained network from the table above scored 0.31 against 0.38 (J3); it is better only with the long look
ahead and the real game. A cost that reads the agent's position out of the encoder's features
scored 0.19 against 0.40 with the real game as the simulator, because the position reader was too inaccurate (J6).
Learning the number of steps to the goal, with the published Temporal-Distance JEPA code, scored 0.12 against 0.33 as a
planner (J12), and training it on purposeful walks in place of replays scored 0.00 (J13). A sharper picture (J11) and
a comparison that tolerates small turns (J16) made no measurable difference.

**A different encoder.** Encoders trained on Doom with the published LeWorldModel and H-JEPA designs were not
measurably better than DINOv2 as a guide, even with the real game as the simulator: 0.28 to 0.43 against 0.40 (J10).
None of the four had collapsed to a single shared output (`results/collapse_check.json`). J13's encoder looked better,
0.48 against 0.41, but on 340 other tests both scored 0.38 (J14).

**Two levels.** Letting a long-range planner hand subgoal pictures down to the half-second one did not work: even with the
real game as the top level it reached 0.30 at best, against 0.68 for that top level acting directly (J7).

**The published planners themselves.** H-JEPA's single-level and two-level planners and LeWorldModel, run from their
authors' code on the Doom recordings, scored 0.02 to 0.08 against 0.33 (J9, J10). The same set-up does reproduce their
published four-room scores from the authors' checkpoints (43.3 against 40.7, and 80.0 against 81.3), so the
installation is not the cause.

**More search, or none.** Imagining about 50 times as many sequences was not clearly better, 0.37 against 0.33 (J8). A
network that proposes the next step directly, with no search, scored 0.11 against 0.38 (J19).

**Stopping on arrival.** A rule for stopping once the goal is reached did not help the planner, 0.37 against 0.38. It
arrives and then wanders off in only 7% of tests, so there was little to recover (J17).

**More time.** The planner gains little from it: 0.38 at 10 seconds, 0.40 at 30 and 0.46 at 90 (J15, J21).

### The one thing that helped without the real game: a memory of the map

The memory (J4) stores recorded frames with their positions, works out a route through them, and hands the planner
goals that are always close by. That gets it to far goals without a long look ahead, and far goals are where all of its
gain is:

| | The planner | With the map memory |
|---|---|---|
| Goals 256 units or more away, both sets of tests (264) | 0.21 | 0.40 |
| Goals under 256 units, both sets (336) | 0.52 | 0.48 |
| First set, all 300 | 0.38 | 0.47 |
| Second set, all 300 | 0.38 | 0.42, or 0.46 with a rule for stopping on arrival |
| 120 tests with 10, 30 and 90 seconds | 0.38, 0.40, 0.46 | 0.44, 0.57, 0.61 |
| Two maps no model was trained on, 200 tests | 0.31 | 0.17 |

On far goals the gain is large and holds on both sets (+0.19 together, 95% interval 0.13 to 0.26). On near goals there is
none. Averaged over all goals it is smaller, +0.09 on the first set and +0.04 on the second, where the interval includes
zero, and both scores are under the 0.50 pass mark. The second set is not fully independent: its starting points are new,
but they come from the same stretch of the recordings, and a third of them are within a second of one in the first set.
Allowing for that barely changes the intervals.

The memory also needs recordings of each map labelled with positions. Without those labels it scored 0.29, worse than no
memory at all (J18).

### Every stage

"The planner" is the one described above. Its score changes from row to row because the stages use different sets of
tests, from 60 to 340 of them.

| Stage | Question | Outcome |
|---|---|---|
| J1a | Does latent distance follow distance in the map? | Yes, somewhat better than raw pixels: 0.72 agreement against 0.62 |
| J1 | Does the predictor know where a button press leads? | Yes, on the second run. The first failed on a numeric overflow |
| J2 | Is planning fast enough? | Yes on the GPU, 162 ms. The Neural Engine was 3 to 11 times slower |
| J3 | Does the planner reach goal pictures in the real game? | 0.38 against 0.02 for random presses. A trained cost was worse, 0.31 |
| J4 | Can a better cost, or a memory of the map, close the gap? | A second trained cost failed. The map memory helped with far goals on known maps |
| J5 | Does looking further ahead help? | With the real game as the simulator, yes: 0.68 with the trained cost. With learned predictors, no: 0.23 and 0.05, against 0.33 |
| J6 | Can position be read from the encoder's features and used as the cost? | No: 0.19 against 0.40, both with the real game as the simulator |
| J7 | Does a top level that hands down subgoal pictures help? | No: 0.30 at best |
| J8 | Does a much bigger search, or an encoder trained on Doom, help? | Not clearly (0.37 against 0.33); no (0.08 at best against 0.33) |
| J9 | Do the published H-JEPA planners do better? | No: 0.02 to 0.08 against 0.33 |
| J10 | Is that down to the set-up, or to one unlucky training run? | Neither shows: published scores reproduce, and a second seed scored 0.05 to 0.07. LeWorldModel from its own repository scored 0.08 |
| J11 | Does a sharper picture help? | No: 0.38 at 320 × 240 against 0.41 at 128 × 96, with the real game as the simulator |
| J12 | Does a learned steps-to-goal cost help? | No: 0.12 against 0.33. With the real game as the simulator, 0.34 against 0.43 for plain distance on the same model |
| J13 | Does training it on purposeful walks help? | No: 0.00 against J12's 0.12 |
| J14 | Was J13's one good number, its encoder's 0.48, real? | No: 0.38 on 340 other tests, the same as DINOv2 |
| J15 | Do 30 seconds help, in place of 10? | The map memory, yes: 0.44 to 0.57. The planner, no: 0.38 to 0.40 |
| J16 | Does a comparison that tolerates turns help? | No: 0.43 against 0.41, with the real game as the simulator |
| J17 | Does stopping on arrival help the planner? | No: 0.37 against 0.38 |
| J18 | Does the map memory work without position labels? | No: 0.29, against 0.38 with no memory and 0.47 with labels |
| J19 | Can a network that proposes the next step replace the search? | No: 0.11 against 0.38, though above random presses |
| J20 | Is plain picture similarity a better cost for the map memory than the trained one? | No difference: 0.47 against 0.47, and 0.45 against 0.42 on the second set |
| J21 | Do 90 seconds help, in place of 30? | The planner a little: 0.40 to 0.46. The map memory not clearly: 0.57 to 0.61 |

`docs/WRITEUP.md` has the intervals and limits for each.

## What this does and does not say about JEPA

**It tests one use of a JEPA world model: planning toward a goal picture in a first-person scene.** The JEPA part is the
encoder and the predictor. What the agent should want is a separate choice, here closeness to a picture. Both parts fell
short: the picture gives no direction from far away, and the predictor cannot look far enough ahead to make up for it.
The same world model could be given heads that predict reward or long-run return, as Dreamer and TD-MPC2 do. That was not
tried.

**Short-range control from pictures, with no reward, does work here,** and it is cheap enough to train and run on one
Mac. Reading the results more widely than that is opinion: JEPA looks sound as a way to learn features, and not enough,
used this way, to get an agent across a level. That needs either a model that stays accurate over a long look ahead or a
learned long-range signal, such as an estimate of how good each situation is.

**Others report the same weak point.** Several 2026 papers argue that distance to a goal picture is the wrong thing to
plan by and learn a steps-to-goal cost in its place. InJePA, the nearest published first-person task, navigates scanned
buildings to a goal 5 to 10 m away, but chooses goals that are inside the first view with a clear line of sight.

**The evidence has limits:**

- **It is small.** One game, one machine, three training maps, and one training run of most models. The long look-ahead
  result rests on 60 tests.
- **The published models were not run at their best.** They were trained briefly, at 96 × 128 pixels where the authors
  use 224, with planners untuned or cut down. Training their models from scratch on their own tasks was not reproduced
  here. Their low scores are a result about Doom under those conditions, not a verdict on their methods.
- **The published tasks are different.** Most are tabletop robot arms and top-down mazes, where the goal usually shares
  something with the current view.
- **The success rule matters.** The planning papers count an attempt if the agent is in range at any moment. By that
  rule the planner scores 0.46 and random presses 0.23.

## A fault in the data, found and repaired

On 11 December 2026 the stored DINOv2 latents turned out to be scrambled. They had been encoded in batches on the GPU,
where a pooling step returned wrong values for any batch of more than one frame. Every network trained on them had
learned from bad data and was then run on good data.

The 1.36 million frames were encoded again and checked, the networks retrained, and the affected tests repeated with
the same settings. **All scores in this README are from the repaired runs, or from runs that never used the bad
latents.** The planner rose from 0.33 to 0.38 and now passes its mark on new maps, the trained cost fell below plain
picture similarity at the half-second look-ahead, the long look-ahead with the real game rose from 0.58 to 0.68, and the
map memory's gain on the second set of tests shrank.

Two things were not redone: the development runs that chose the map memory's settings, and the clip at the top. The
old results are in `results/scrambled/`, and `docs/WRITEUP_FIRST_REPORTED.md` keeps the stage reports as first written,
with old and new numbers side by side.

## Compared with doomANE

[doomANE](https://github.com/andrewgoodchild/doomANE) is a sibling project that does play Doom, by a very different
route. The figures below are from its README.

| | doomANE | doomJepa |
|---|---|---|
| Task | Finish the level, with monsters | Walk to a spot a few seconds away, no monsters |
| How it decides | A 421M language model picks a command, target, weapon and movement from menus that code builds | A planner picks the button presses whose imagined ending looks most like the goal picture |
| What it is given | The level's geometry, its own position and the list of objectives | Pictures only |
| Result | Finishes MAP01–03 in 10, 8 and 4 games of 10; none of 18 on maps it was not developed on | Reaches the goal in 0.38 of attempts; 0.31 on maps it was not trained on |

doomANE gets further because code does the navigation, with routes taken from the level's geometry and a table of
Doom's door and lift rules. This project tried to get the same from pictures and failed at a room's distance. Reading
the world from pixels was the weak link in both: with a detector reading enemies and items from the screen, doomANE
finished 1 game of 4 on MAP01 at best, against 4 of 4 with the engine's own list.

## The repository

| Path | Holds |
|---|---|
| `docs/WRITEUP.md` | the whole project in one document |
| `docs/WRITEUP_FIRST_REPORTED.md` | the stage reports as first written, before the data fault was repaired |
| `docs/J4_WRITEUP.md` | the map memory in more detail, with the numbers as first reported |
| `docs/PROPOSAL.md`, `docs/PREREG.md` | the plan, and the pass marks written before the runs |
| `docs/LAB_NOTEBOOK.md` | what happened, in order, including the mistakes |
| `jepa/` | recorder, encoder, predictor, planner, memory and the stage scripts |
| `docs/j8/`, `docs/j9/`, `docs/j10/` | the changes and configs used to run the published code on Doom |
| `results/` | the JSON behind the numbers (the two four-room scores of J10 are in the notebook) |
| `docs/media/` | the clip at the top of this page |
| `doom/map_split.json` | which maps are for development and which are held out. The held-out maps were never played |

## Reproducing it

**What is not here.** The result files and the analysis that reads them are in the repo; the data and the weights are
not. The million MAP01–03 frames were recorded by a companion project that is not public, so training from scratch
needs your own recordings in the format `jepa/record.py` writes, placed at `ext/data`. The test pairs are in `results/`,
but without the trained weights the tests cannot be rerun. J13's walks were steered by
doomLaya, which is not public either, so that recorder needs your own navigator. A few numbers quoted from training
logs also live outside the repo.

**Machine and environment.** Every number is from one Mac (M5 Max, 64 GB). Large files live on an external volume,
`/Volumes/Scratch`, through symlinks under `ext/`, which is not committed. The main environment is Python 3.13 with
the pinned packages in `requirements.txt`. The published code needs two more:

- **H-JEPA** (J8 to J10): Python 3.11 with H-JEPA's own requirements; see `docs/j8/README.md`. The changes that let its
  evaluation run on a Mac are in `docs/j10/hjepa_mac.diff`.
- **le-wm** (J10, J12, J13): Python 3.11 with `stable-worldmodel[train,env]` 0.1.1, `hdf5plugin` and `vizdoom`. The Doom
  data config is `docs/j10/lewm_doom_data.yaml`.

**Weights.** DINOv2 ViT-S/14 (`dinov2_vits14_pretrain.pth`) is loaded into a ViT written in `jepa/model.py`. It agrees
exactly with Meta's code when Meta's position-embedding offset is set to 0, and to a mean cosine of 0.998 at the default
of 0.1 (`results/j6_fidelity.json`). J5's encoder check also uses Meta's `vjepa2_1_vitb_dist_vitG_384.pt`, loaded by
`jepa/vjepa21.py`, which was not compared with Meta's code.

**Scripts.** Each file's docstring gives its command. The main line runs from top to bottom:

| Stage | Scripts in `jepa/` |
|---|---|
| Recording and encoding | `record.py`, `encode.py` |
| J1a, J1 | `stage1.py`, `probe.py`, `train.py`, `j1.py` |
| J2 | `latency.py` (untrained weights), `j2.py` |
| J3 | `costhead.py`, `j3.py`; `sight.py` for the line-of-sight reading |
| J4 | `j4.py` (the second trained cost); `memory.py` and `arrive.py`, then `j3.py` with `--arm D` or `--arm E` (the map memory) |
| J5, J7 | `j5.py`, `bakeoff.py`, `headtest.py`, `j5_actcheck.py` |
| J6 | `j6.py`, `fidelity.py` |
| J8 | `j8.py`, `j8_data.py`, `j8_embed.py`, `j8_measure.py`, `j8_export.py` |
| J9 | `j9.py`, with the config and diff in `docs/j9/` |
| J10 | `j10.py`, `j10c.py` (LeWorldModel from its own repository), `collapse.py` (the collapse check) |
| J11 | `j11.py` |
| J12, J13 | `j12.py`, in the le-wm environment with a clone of `HKBU-KnowComp/Temporal-Distance-JEPA` and `J10C_REPO=tdjepa` (`J12_STAGE=j13` for J13); `j13_record.py` (needs `shapely`, and a doomLaya checkout at `DOOMLAYA`), `j13_data.py` |
| J14 to J21 | `j14.py` to `j21.py`; `shiftcost.py` for J16's check on recorded frames |
| Comparisons across stages | `reread.py`, from the files in `results/` |
| Figures | `costpath.py` (needs `matplotlib`), `demo.py` (the clip; needs Pillow and `ffmpeg`) |

## Who did the work

After weak first results this became a back-burner project: Claude, an AI model, kept
trying ideas from different research papers on long unattended runs, and the author steered, to see where it
would go. Details are at the top of `docs/PREREG.md`.

## References

Paper identifiers are as recorded in the lab notebook when each was read; several were read only as abstracts.

- **JEPA:** Y. LeCun, "A Path Towards Autonomous Machine Intelligence" (2022). I-JEPA and V-JEPA (Meta AI).
- **Encoders:** DINOv2 (`facebookresearch/dinov2`); V-JEPA 2 (arXiv 2506.09985) and V-JEPA 2.1 (`facebookresearch/vjepa2`).
- **Planning on frozen features:** DINO-WM (arXiv 2411.04983); the JEPA-WM study, "What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?" (arXiv 2512.24497, `facebookresearch/jepa-wms`).
- **Trained end to end:** LeWorldModel (arXiv 2603.19312, `lucas-maes/le-wm`); EB-JEPA (`facebookresearch/eb_jepa`).
- **Hierarchies:** HWM (arXiv 2604.03208, `kevinghst/HWM_PLDM`); H-JEPA (arXiv 2610.06805, `kevinghst/H-JEPA`).
  In this repo "H-JEPA" means LeCun's proposed hierarchy in J5 and J7, and that codebase in J8 to J10.
- **The planning cost:** Temporal-Distance JEPA (arXiv 2607.25337, where the paper is titled "Progress-JEPA"; its
  repository, `HKBU-KnowComp/Progress-JEPA`, calls the method Temporal-Distance-JEPA, the name used here); OpTTA
  (arXiv 2610.35636, "Adapt for Planning, Not just Prediction"); both read in full. "Predictive but Not Plannable" (arXiv 2605.07278), "Decision-Metric
  Alignment" (arXiv 2608.18746) and value-guided planning (arXiv 2601.00844): abstracts only.
- **First-person navigation:** InJePA (arXiv 2610.23896), read in full.
- **Words and a small judge:** LeJudge (`AbdelStark/lejudge-jev-jepa`), README only.
- **Game:** Freedoom, played through ViZDoom. Neither the game data nor any model weights are in this repo.
  The clip in `docs/media/` shows Freedoom's levels and art (© the Freedoom contributors, BSD 3-clause
  licence; the notice is in `docs/media/LICENSE-Freedoom`).

## Licence

Copyright 2026 the repository's author (GitHub: andrewgoodchild). The code is under the Apache 2.0 licence. The files in `docs/j8/`, `docs/j9/` and `docs/j10/hjepa_mac.diff` are derived from H-JEPA and carry
its MIT licence (`docs/j8/LICENSE-H-JEPA`). The two data configs in `docs/j10/` follow the layout of le-wm's and
Temporal-Distance-JEPA's own (both MIT; their notices are `docs/j10/LICENSE-le-wm` and
`docs/j10/LICENSE-Temporal-Distance-JEPA`). The J13 recorder imports doomLaya's navigator (doomLaya is not public; the checkout used carries an Apache 2.0
licence file) from a
separate checkout; none of it is copied here. A few geometry helpers in `jepa/record.py` come from doomANE, by the same author. `jepa/model.py` is a ViT
written here to load Meta's DINOv2 weights (DINOv2's code and weights are Apache 2.0), and `jepa/vjepa21.py` is re-implemented from the text of `facebookresearch/vjepa2` (MIT licence).
