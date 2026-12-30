# doomJepa

Can an agent in a Doom level walk to a nearby spot it has only been shown a picture of, just by imagining what
its next few moves would look like? This project built one that tries, on one Mac, with no reward and no map.
**The result is mostly negative:** it gets there about half the time when the spot is a room or less away, rarely beyond
that, and nothing tried afterwards fixed it.

> **This project is finished (2026-12-30).** No further work is planned. It is published as a record of what was
> tried, including the misses and one serious mistake that was found and corrected.

## In short

![Six attempts by the planner to reach a goal picture; two arrive](docs/media/planner.gif)

*Six attempts by the first planner, at game speed, 10 seconds each. Large view: what the agent sees. Bottom
left: the goal picture it was given. Bottom right: its path on the map, with the goal as a green circle. Two
arrive and four do not, near the measured rate (0.38); the misses are the far ones. The clip was made before
the correction of 2026-12-18. The six were picked
to show that rate and are an illustration, not a result (`jepa/demo.py`; a sharper copy is
`docs/media/planner.mp4`).*

**The task.** The agent is shown a picture of a nearby spot in the same level (the goal image) and has 10 seconds
to walk there. An attempt counts as a success if the agent ends within 64 map units (about two player-widths) of
where the picture was taken, facing within 30° of the same way. Every score in this README is the share of
attempts that succeeded, so 0.33 means 33 in 100.

**This is navigation, not playing Doom.** Monsters are switched off, the agent never fires, and nothing asks it
to finish a level.

**Why the bar was set this low.** It was meant as the first rung, not the goal.

- **The method needs a picture of the goal.** "Win the level" is not a picture. Getting to a place is the part of
  Doom that can be posed this way, and "reach a goal image" is the standard test in the JEPA planning papers this
  project follows.
- **The planner imagines only half a second ahead,** so goals a few seconds of walking away are the range it could
  be expected to cover.
- **Every goal is known to be reachable.** Start and goal come from the same recording, 2 to 5 seconds apart, so
  the recorded player did walk from one to the other in that time. A failure cannot be blamed on an impossible
  test.
- **Published first-person tests set a similar bar.** InJePA (2026), the nearest published task, navigates
  scanned buildings to a goal picture 5 to 10 m away. Its tasks are chosen so that the goal point is inside the
  first view with a clear line of sight and the path is nearly straight. Here only about a third of goals were
  in the starting view, and a fifth were behind a wall, a door or a ledge.
- **Harder tests were planned and never earned.** The plan was to raise the bar once this worked: longer ranges,
  and scoring the movement choices of a real Doom-playing agent in fights. Because the planner reached even
  these goals on under four attempts in ten, the rest of the project went into finding out why.

| Who is playing | Success rate |
|---|---|
| Random button presses | 0.02 (2 in 100) |
| This project's planner | 0.38 (38 in 100) |
| The planner with a trained scoring network in place of plain picture similarity | 0.31 |
| The planner with the real game as its simulator, still judging by how alike the pictures look | 0.40 |
| The same again, but judging by true distance to the goal | 0.89 |
| Replaying the buttons that were actually pressed in the recording (not exact: each test starts with a warp to the recorded spot in a game without monsters, not in the recorded game's state) | 0.75 |

Measured on 300 tests from three levels (MAP01–03). The two real-game rows use 120 of them and the replay row
150. How near and how visible the goals were is in "How hard were the tests?" below.

**What that shows.** The planner is far better than chance, but it succeeds mostly when the goal is nearby.
Giving it a perfect simulator does not help: on the 120 tests where both were run, it scores 0.40 with its
learned model and 0.40 with the real game. Giving it a perfect way to judge progress more than doubles the score
(0.40 to 0.89). So the weak part is how the planner judges progress, not its learned model of
the game.

![Picture cost along 300 walks that reach their goal](results/costpath.png)

**The same thing in one picture.** Each grey line is a walk that does reach its goal, read right to left. The
blue line is how alike the current view and the goal picture are judged to be (lower is more alike); the red
dashed line is the true distance left. Picture similarity stays almost flat until the last hundred or two
units, so from far away it gives the planner nothing to follow.

> **Correction, 2026-12-18.** Until this date the scores of every learned planner in this README came from
> networks trained on faulty data. The DINOv2 latents stored on 2026-11-11, which the predictors and the
> trained cost head learned from, were encoded in batches on the GPU, and a pooling step returned scrambled
> tokens for every batch of more than one frame. At test time the agent's encoder was correct, so those
> networks were trained on one thing and run on another. The frames were encoded again, the networks
> retrained, and every affected run repeated with the same code, pairs, seeds and frozen settings (R1 in
> `docs/PREREG.md`). The numbers in this README are now the rebuilt ones. The old result files are kept in
> `results/scrambled/`.
>
> | | Before | Corrected |
> |---|---|---|
> | First planner, 300 tests on MAP01–03 | 0.33 | 0.38 |
> | First planner, 200 tests on two maps it never trained on | 0.21 | 0.31 |
> | Planner with the trained scoring network | 0.33 | 0.31 |
> | Map memory, first 300 tests | 0.42 | 0.47 |
> | Map memory, 300 fresh tests | 0.44 | 0.42 |
> | Map memory with the arrival rule, 300 fresh tests | 0.44 | 0.46 |
> | First planner against the real game as simulator, same cost, same 340 tests | −0.10 (−0.15 to −0.05) | −0.04 (−0.08 to 0.01) |
> | 128-tic planning with the real game as simulator (60 tests) | 0.58 | 0.68 |
> | The same with the learned predictors | 0.15 and 0.05 | 0.23 and 0.05 |
> | First planner with 30 seconds in place of 10 (120 tests) | 0.30 to 0.28 | 0.38 to 0.40 |
> | Map memory with 30 seconds in place of 10 | 0.44 to 0.55 | 0.44 to 0.57 |
>
> - **Unchanged:** the main finding. With the real game as the simulator a picture cost tops out near 0.4 and
>   true position reaches 0.89, so the weak part is how the planner judges progress. Those runs, the cost
>   along a path, and the runs of the published code from pixels (J8's encoders, J9, J10, J12, J13, J14, J16)
>   never used the faulty latents.
> - **Changed for the better:** the first planner is higher everywhere, is no longer measurably behind the
>   real game under the same cost, and now passes its mark on two maps it never trained on.
> - **Changed for the worse:** the trained scoring network, which had tied plain picture similarity, is now
>   below it. The map memory's gain over the first planner, reported before as holding on both sets of tests,
>   holds on the first (+0.09, interval 0.02 to 0.16) and not on the fresh ones (+0.04, interval −0.03 to
>   0.10) unless the arrival rule is added (+0.08, interval 0.01 to 0.14).
> - **A reading withdrawn:** the turn-tolerant comparison of J16 was said to look strong on recorded frames
>   (0.77 against 0.54). That check read the faulty latents. On correct ones it is 0.82 against 0.79.
> - **Every pass mark read the same way as before, with two exceptions,** both now met: the first planner on
>   the two other maps, and J5's first checkpoint (long planning with the real game).
> - **Timing:** a planning step was measured again on 2026-12-30 with the retrained networks: 162 ms, as before.
> - **Not repeated:** the
>   development runs that chose the map memory's settings, and the clip at the top of this page, which shows
>   the planner as it was before the correction.
> - **Evidence:** `docs/LAB_NOTEBOOK.md`, 2026-12-11 (the fault) and 2026-12-16 to 2026-12-18 (the rebuild,
>   line by line).

**Status (2026-12-30).** The project first closed on 2026-11-22. Stages J10 to J21 and one diagnostic (the
cost along a path, in the figure above) were added afterwards. What the later stages found:

- **Picture size (J11):** no gain from a sharper picture.
- **Checks of the published code (J10):** this Mac reproduces the published four-room scores from
  the authors' checkpoints (LeWM 43.3 against 40.7, two-level H-JEPA 80.0 against 81.3). LeWM trained by its own
  repository on the Doom recordings scored 0.08 against the first planner's 0.33. With the real game as the
  simulator, the four encoders trained on Doom score 0.43, 0.37, 0.36 and 0.28 as a cost against 0.40 for
  DINOv2: none is better. A second training seed of the H-JEPA models scored 0.05 to 0.07 against 0.05 to
  0.08 for the first, so the low scores are not one unlucky run. Training the four-room model from scratch
  was not run.
- **None of these encoders had collapsed (checked 2026-12-18):** SADL (arXiv 2611.21596) adds a loss term
  that stops a LeWM-style encoder's output shrinking to one shared vector, and calls an encoder collapsed
  when less than 0.05 of its output's energy varies from frame to frame. On 2,400 recorded frames that share
  is 0.94 for LeWM from its own repository (0.72 after its first epoch), and 0.86, 0.91 and 0.77 for the
  three models trained through H-JEPA's code (LeWM, the two-level model, the inverse-dynamics one). So
  collapse does not explain their low planning scores, and SADL was not needed and was not run. The models
  of J12 and J13 were not checked (`results/collapse_check.json`).
- **A learned steps-to-goal cost (J12):** no gain. Temporal-Distance JEPA's published code, trained on the Doom
  recordings, scored 0.12 as a planner against 0.08 for plain LeWM and 0.33 for the first planner. With the
  real game as the simulator its learned cost scored 0.34, below plain distance on the same model (0.43) and
  below DINOv2 distance (0.41).
- **Better training walks (J13):** no gain. The same training as J12 with the replays swapped for 500,000
  frames of purposeful walks between random places, steered by doomLaya's code navigator. As a planner it
  scored 0.00 under the learned cost and 0.03 under plain distance, below J12's 0.12. With the real game as
  the simulator the learned cost scored 0.33, the same as J12's 0.34. All four registered lines missed. One
  thing looked better, plain distance on the new encoder (0.48 against DINOv2's 0.41), so it was checked on
  340 fresh pairs (J14): 0.38 against 0.38. It did not hold, and the line of work on costs and data is closed.
- **More time (J15):** it helps the map memory and not the first planner. With 30 seconds in place of 10 the
  first planner scored 0.40 against 0.38 (difference +0.02, interval −0.04 to 0.08), and its gain in coming
  within range at any moment was no larger than that of random presses. The map memory rose from 0.44 to 0.57.
- **A comparison that tolerates turns (J16):** no gain. An outside review suggested matching the goal picture
  with its columns shifted, so that a small turn does not hide a goal in view. On recorded frames it adds little
  (0.82 against 0.79 at picking a frame near the goal; an earlier reading of 0.77 against 0.54 used the
  faulty latents). With the real game as the simulator it scored 0.43 against 0.41 for the plain comparison
  (difference +0.03, interval −0.03 to 0.08), so the registered line was missed.
- **Stopping on arrival (J17):** no gain. The first planner with a trained "have I arrived" rule scored 0.37
  against 0.38 without it (difference −0.01, interval −0.04 to 0.02). The planner arrives and then leaves in
  only 0.07 of tests, so there was little to recover.
- **The map memory without position labels (J18):** worse than no memory. With "same place" judged from
  pictures and time alone it scored 0.29, against 0.38 for the first planner (difference −0.09, interval
  −0.15 to −0.03) and 0.47 for the memory that reads recorded positions.
- **No search at all (J19):** one network proposes the next latent on the way to the goal and a second reads
  off the buttons, a reduced form of InJePA. It scored 0.11 against 0.02 for random presses and 0.38 for the
  first planner (difference −0.28, interval −0.34 to −0.21). Both networks passed their own checks on
  held-out walks; in the game the agent rarely came near the goal at all.
- **The map memory with the plain cost (J20):** no difference. Planning to the memory's subgoals by plain picture
  similarity, in place of the trained network, scored 0.47 against 0.47 on the first 300 tests and 0.45 against
  0.42 on the 300 fresh ones (difference +0.03, interval −0.03 to 0.09).
- **Ninety seconds (J21):** a small gain for the first planner, which was not predicted. It scored 0.46 against
  0.40 at 30 seconds (difference +0.06, interval 0.02 to 0.11; 8 tests gained and 1 lost of 120). Its gain in
  coming within range at any moment was again smaller than that of random presses. The map memory reached 0.61
  against 0.57 at 30 seconds, not clearly different.

Every pass mark was written down before its run
(`docs/PREREG.md`), and the misses are reported as misses. The full account is `docs/WRITEUP.md`.

## How hard were the tests?

### How near is "nearby"

Each test starts from a moment in a recording of play, and the goal is the view that
same recording showed 2 to 5 seconds later. So the goal is always a place that was just reached from the start
in a few seconds, in the same level.

| Straight-line distance from start to goal | Share of the 300 tests |
|---|---|
| Under 256 units (eight player-widths) | 55% |
| 256 to 512 units | 31% |
| Over 512 units | 15% |

The median is about 230 units and the longest about 1,100. For scale, the player is 32 units wide, a door is
typically 64 to 128 and a room a few hundred across, so most goals are in the same room or the one next door.
Nothing here crosses a whole level, and nothing crosses between levels.

### Was the goal in line of sight?

Usually. This was worked out from the level geometry after the project closed
(`jepa/sight.py`), by drawing a straight line from the start to the goal spot and checking what it crosses.

| Between start and goal | Share of the 300 tests | Planner's success rate |
|---|---|---|
| Nothing: a clear line of sight | 78% (234) | 0.44 |
| A wall, so the goal is around a corner | 14% (41) | 0.17 |
| A closed door | 5% (14) | 0.14 |
| A ledge or drop that hides it | 4% (11) | 0.36 |

- **Out of sight is much harder:** 13 successes in the 66 tests where something was in the way (0.20), against
  0.44 with a clear line. These are small groups; before the correction of 2026-12-18 the count was 5.
- **In sight is not enough:** with a clear line the planner succeeds 0.56 of the time under 256 units and 0.24
  beyond. Most failures (132 of 185) happened with nothing between the agent and the goal.
- **The cost is nearly flat until the goal is close.** Along 300 walks that do reach their goal, the picture
  cost falls by 8 % on the way down to 256 units from the goal, and reaches about 60 % below its start only inside
  the success radius (still 0.84 of its start at 128 to 192 units). Between
  walks it varies by more than that 8 %. A planner looking 16 tics ahead has almost nothing to rank until it is
  within one or two hundred units (the figure in "In short"; a diagnostic added on 2026-12-05,
  `results/costpath.json`).
- **Facing the goal barely matters:** the goal lay within the agent's field of view at the start in only 35% of
  tests, and where it was both in view and unobstructed the success rate was 0.47.
- **What "in sight" means here:** the spot is visible, not the picture. The goal image is the view *from* that
  spot, which may show a different part of the room from what the agent sees on the way there.

## How it works

JEPA (Joint-Embedding Predictive Architecture) is the idea of predicting the future as a compact summary of a
picture, not as the picture itself. The agent here has three parts:

1. **An encoder** turns each game frame into a list of numbers that summarises it. This summary is called a
   *latent*. The encoder is DINOv2, a published image model, used as it comes and never retrained.
2. **A predictor** (the *world model*) takes the last few latents and a button press and guesses the next latent.
   This is the only part trained here, on about a million recorded frames.
3. **A planner** tries many sequences of button presses in imagination, using the predictor, and carries out the
   sequence whose imagined ending looks most like the goal image.

The appeal is that nothing has to draw pixels and nothing needs a reward signal. This follows the published
DINO-WM recipe.

### What this does and does not test

**It tests one way of using a JEPA world model, not everything such a model could do.**

- **The part that is JEPA** is the encoder and the predictor: a summary of what the camera sees, and a guess at how
  it changes when you act. That says nothing about what the agent should want.
- **The part that sets the goal** is the planner's score for an imagined future. Here, as in the planning papers
  this follows, the score is "how close is this to a picture of the goal". That choice, not JEPA itself, is what
  limits the task to getting to a place.
- **Reward and value were not tried.** The same world model could be given heads that predict reward and
  long-run return, as Dreamer and TD-MPC2 do, which could express "survive" or "finish the level". LeCun's own
  proposal includes a trainable cost of this kind. A learned estimate of how many steps separate two states
  was tried later, still toward a goal picture, and did not help (J12, J13).
- **So a failure here is a failure of goal-picture planning in Doom.** The one finding that reaches further is
  that the learned predictor became too inaccurate over longer look-aheads, which would also hurt any other
  score built on it.

### Words used below

| Word | Meaning |
|---|---|
| Latent | The encoder's numeric summary of one frame |
| Cost | The planner's measure of how far an imagined ending is from the goal. Here it is the distance between two latents, so roughly "how different do the two pictures look" |
| Tic | One step of the game clock. There are 35 a second |
| Horizon | How far ahead the planner imagines. Here 16 tics, about half a second |
| Map unit | Doom's unit of distance. The player is 32 units wide |
| Real engine | The actual game, used in some tests as a perfect simulator in place of the learned predictor |
| Test, or pair | One start position and one goal image. Experiments use 60 to 300 of them |

## A closer look at the result

- **It works nearby and fails far away.** Success is 0.52 when the goal is under 256 units away, 0.29 at 256 to
  512 units and 0.05 beyond that.
- **A looser rule flatters everyone.** The planning papers count an attempt as a success if the agent is in range
  at any moment, not only at the end. By that rule the planner scores 0.46 and random presses 0.23.
- **The two real-engine rows differ only in the cost.** Swapping the cost adds 0.49 (95% interval 0.40 to 0.58).
  Swapping the learned predictor for the real engine adds 0.000 (interval −0.083 to +0.083): on these 120 tests
  the two score the same.

## Why it fell short

**Comparing pictures only tells you which way to go when what you see already looks like the goal picture.** In
a first-person game it rarely does, even when the goal spot itself is in plain sight a room away.

The reasons below are the project's reading of its results, not separate measurements.

- **Two places a corridor apart share nothing on screen.** Their latents are simply "different", and the size of
  the difference says nothing about direction.
- **The planner sees half a second ahead.** A level takes minutes and runs through doors, switches and keys.
  Nothing within half a second of the player looks any more like a distant goal.
- **Many corridors look alike,** and the planner has no memory of where it has been.
- **There is no notion of what matters.** Monsters, health and ammunition do not appear in a distance between two
  pictures. "Finish the level" is not a picture at all.

## What was tried to fix it

Each row was a separate experiment with its pass mark set in advance (the second-seed runs of J10 had none). Only one, the memory of the map, beat the
first planner by a margin clearly different from zero, on one of its two sets of tests and with more time, and
it did so by a different route from the rest (see the note under the table). The stage codes (J3 to J21) match
the documents in `docs/`.

| Attempt | Outcome |
|---|---|
| **A trained cost** in place of latent distance (J3, J4) | Worse: 0.31 against 0.38 (difference −0.07, interval −0.13 to −0.01) |
| **A memory of the map**, with route-finding that hands the planner nearby subgoals (J4) | Helped on known maps, less firmly than first reported: 0.47 against 0.38 (gain clearly above zero, under the 0.50 pass mark). On 300 fresh tests 0.42 against 0.38, not clearly different; with a rule for stopping on arrival 0.46 against 0.38, clearly above zero. It needs position-labelled recordings of each map, and on the two maps no model was trained on it was worse than the first planner (0.17 against 0.31) |
| **Planning further ahead**, 128 tics instead of 16 (J5) | With the real engine as simulator it helps: 0.68. With a learned predictor it is worse than the short planner: 0.23 and 0.05 against 0.33 |
| **A cost that reads position** from the encoder's features (J6) | Worse: 0.19 against 0.40, both with the real engine as simulator. The position reader was itself too inaccurate |
| **Two levels**, a top one handing subgoal pictures to the short planner (J7) | No help: 0.30 at best, even with a perfect top level, against 0.68 for that top level acting directly |
| **A much bigger search**, about 50 times as many imagined sequences (J8) | Not clearly better: 0.37 against 0.33, with an interval of −0.08 to +0.15 that includes zero |
| **An encoder trained on Doom** in place of DINOv2, using the published LeWorldModel design (J8) | Better at ranking recorded frames by distance, much worse at planning: 0.03 against 0.33 |
| **The published H-JEPA planners themselves**, single-level and two-level, run from their authors' code (J9) | Worse: 0.02 to 0.08 against 0.33. The two-level planner did not beat its own lower level |
| **LeWorldModel from its own repository**, with its own planner and settings, untuned (J10) | Worse: 0.08 against 0.33, the same score as LeWM trained through H-JEPA's code. The published checkpoints do reproduce their four-room scores on this Mac, so the set-up is not the cause |
| **The Doom-trained encoders as the cost, with the real game as the simulator** (J10) | No better than DINOv2: LeWM's encoder 0.43 (0.37 from its own repository), the two-level model's 0.36 and the inverse-dynamics one 0.28, against 0.40 (120 pairs; true position 0.89) |
| **A learned steps-to-goal cost** in place of latent distance, from the published Temporal-Distance JEPA code (J12) | No help: 0.12 as a planner against 0.33. With the real engine as simulator 0.34, against 0.43 for plain distance on the same model and 0.41 for DINOv2 distance |
| **Purposeful training walks** from a code navigator in place of replays, same training as J12 (J13) | No help: 0.00 as a planner against J12's 0.12. With the real engine as simulator the learned cost scored 0.33 against J12's 0.34. Plain distance on the same model scored 0.48 there but 0.38 on 340 fresh pairs, the same as DINOv2 (J14) |
| **A rule for stopping on arrival**, added to the first planner (J17) | No help: 0.37 against 0.38 |
| **The map memory without position labels**, joining places by picture and time (J18) | Worse than no memory: 0.29 against 0.38, and 0.47 for the memory with labels |
| **The map memory with plain picture similarity** in place of the trained cost (J20) | No difference: 0.47 against 0.47, and 0.45 against 0.42 on the fresh tests, interval through zero |
| **No search**: a network that proposes the next latent and one that reads off the buttons (J19) | Far worse: 0.11 against 0.38, though above random presses (0.02) |

Two things stand out:

- **Every repair but one kept the same weakness.** Each still asks whether an imagined frame looks like a target
  frame. The map memory is the exception: it works out a route from recorded positions and only hands the planner
  goals that are close, which is why it helps and why it needs recordings of the map. Without the recorded positions it did not help (J18).
- **Over a longer horizon the learned model becomes a second limit.** The real engine gains from looking further
  ahead; the learned predictors lose accuracy faster than the extra look-ahead helps.

### How far these results reach

- **What the authors of the published models could fairly object to.** Their models were run here at
  96 × 128 where they publish 224, with short training and with planners untuned or cut down. Their
  published checkpoints reproduce their own scores on this Mac, but training their model from scratch on
  their own task was never reproduced here, so a fault in training on this machine is not ruled out. The low
  Doom scores are a result about goal-picture planning in Doom under those conditions, not a verdict on
  their methods.
- **Small budgets.** One training run of each model (two for the H-JEPA models, J10), on one machine, three
  levels, and short training times. The
  models trained from scratch (J8, J9) had six or seven passes over the data.
- **J8, J9, J10 and J12 are ports, not replications.** They run published code on a game its authors never tried, with
  cut-down settings where the published ones were too slow. They do not test those papers' own claims.
- **The published tasks are a different setting.** They are mostly tabletop robot arms and top-down mazes, where
  the goal usually shares something with the current view. None of those papers claims first-person results.
- **Picture size was tested and did not matter.** The models see 128 × 96 pixels. Drawing the game at
  320 × 240, close to what players of the original saw, did not raise the score of the real-engine test
  (0.38 against 0.41 on the same 160 pairs). Nothing was retrained at the larger size.
- **What a bigger machine would have bought.** Mainly training at the published picture size. LeWorldModel
  trains at 224 pixels; on this Mac that took 7.5 seconds a batch against 0.34 at 96 × 128, so J10, J12 and J13
  trained at 96 × 128. It would also have bought more than one training run of each model and the published
  settings where J8 and J9 used cut-down ones. The misses themselves were clear at the sizes that were run.
- **Six published codebases were read** for comparison at J8, and two more were run later (le-wm in J10,
  Temporal-Distance JEPA in J12). Statements here about them come from reading code and
  abstracts, and may be out of date or wrong in detail.

## What this says about JEPA, and what it does not

This section is opinion. The evidence behind it is one game, one Mac and mostly one training run a model, so it
is a view on one use of JEPA, planning to a goal picture in a first-person scene, and not a verdict on the
approach. In short: JEPA looks sound as a way to learn features, and this project did not find it enough, used
this way, to get an agent across a level.

- **Not in question here:** the feature-learning results (I-JEPA, V-JEPA), and short-range control from pictures with no
  reward, which worked here and which V-JEPA 2 reports on a real robot arm.
- **Not shown here:** acting over long distances in a first-person view. Papers report it in mazes and
  manipulation; this project could not get that kind of gain in Doom, with its own designs or with the published
  H-JEPA code.
- **Others now report the same weak point.** Since mid-2026 several papers argue that distance to a goal
  picture is the wrong thing to plan by, and learn a steps-to-goal cost in its place (Temporal-Distance JEPA
  and others in the references). Their gains on navigation are small so far and on top-down rooms. Run here on
  Doom after the close (J12), Temporal-Distance JEPA's learned cost did not help, and with the real game as
  the simulator it was worse than plain distance. Training it on purposeful walks (J13) changed neither. Updating
  the model while it plans, the other current repair, did not help on the one navigation task its authors
  tried (OpTTA).
- **A guess at the role:** one ingredient inside a system that also has goals, memory and exploration. Nothing
  here tests that.

## Where the approach does work

- **Short-range control from pictures with no reward:** 0.52 when the goal is under 256 units away, against 0.02
  overall for random presses, and 0.31 overall on two maps the predictor never trained on.
- **Cheap to run:** everything trains and runs on one Mac, and one planning step takes 162 ms.
- **Scenes where the current view and the goal picture share content,** such as the tabletop and top-down tasks
  in the JEPA planning papers. That is those papers' report; it was not tested here.

Playing a whole level needs a learned long-range signal, such as an estimate of how good each situation is. That
is the subject of a separate follow-on project.

## How this compares with doomANE

[doomANE](https://github.com/andrewgoodchild/doomANE) is a sibling project that does play Doom, by a very
different route. The figures below are from its README.

| | doomANE | doomJepa |
|---|---|---|
| Task | Finish the level, with monsters | Walk to a spot a few seconds away, no monsters |
| How it decides | A 421M language model picks a command, target, weapon and movement from menus that code builds | A planner picks the button presses whose imagined ending looks most like the goal picture |
| What it is given | The level's geometry, its own position, and the list of objectives | Pictures only |
| Result | Finishes MAP01–03 in 10, 8 and 4 games of 10; none of 18 on maps it was not developed on | Reaches the goal on 0.38 of attempts |
| From pixels | With enemies and items read from the screen by a detector, 1 game of 4 on MAP01 at best (4 of 4 from the engine) | Everything is from pixels |

- **doomANE gets further because code does the navigation.** Its routes come from the level's geometry and a
  table of Doom's door and lift rules, and code lists what is worth doing. This project tried to get both from
  pictures and failed at a room's distance.
- **Reading the world from pixels was the weak link in both.** doomANE's detector saw monsters and keys that
  were not there; this project's cost could not tell which way a goal lay.
- **New maps:** doomANE finished none. This project's first planner scored 0.31 on two maps it never trained
  on, against 0.38 on the three it did; its map memory did not carry over.
- **doomANE's split of the work has since been published as a pattern.** LeJudge (2026) has code describe
  imagined states in a fixed set of words, a small model make a typed choice from them, and code act on it,
  on a tabletop pushing task. It also found its world model, not its judge, was the limit.

## The stages, for readers of the documents

| Stage | Question | Outcome |
|---|---|---|
| J2a | Is the planner fast enough on Apple's Neural Engine? | Only at the smallest size. The GPU is 3 to 11 times faster, so the planner moved to the GPU |
| J1a | Does latent distance track distance in the map? | Yes, somewhat better than raw pixels (0.70 agreement against 0.62) |
| J1 | Does the predictor know where a button press leads? | First run failed (a numeric overflow), second passed |
| J2 | Is the trained planner fast enough? | Yes: 162 ms a planning step |
| J3 | Does it reach goal images in the real game? | 0.38 against 0.02 for random presses: a pass on its mark, far below what the real-engine tests show is possible |
| J4 | Can a better cost close the gap? | One failed run and two weak results; the map memory helped on known maps |
| J5 | Does a longer horizon with two levels help? | Stopped at its checkpoints: yes with the real engine, no with a learned predictor |
| J6 to J9 | Do a position-reading cost, two levels, a bigger search, an encoder trained on Doom, or the published H-JEPA planners help? | No (rows four to eight of "What was tried to fix it") |
| J10 | Does the published code reproduce its own results here, and does it do better on Doom from its own repository or a second seed? | It reproduces (43.3 and 80.0 against 40.7 and 81.3). On Doom: LeWM from its own repository 0.08 against 0.33; a second training seed 0.05 to 0.07; no Doom-trained encoder beats DINOv2 as a cost with the real game as the simulator |
| J11 | Would a sharper picture help (320 × 240 in place of 128 × 96)? | No: with the real game as the simulator, 0.38 against 0.41 at the old size |
| J12 | Does a learned steps-to-goal cost (Temporal-Distance JEPA) help on Doom? | No: 0.12 as a planner against 0.33; with the real game as the simulator 0.34, worse than plain distance on the same model (0.43) |
| J13 | Do purposeful training walks, in place of replays, help the learned cost? | No: 0.00 as a planner against J12's 0.12; with the real game as the simulator 0.33 against J12's 0.34 |
| J14 | Was the one better-looking number in J13 (its encoder as a plain-distance cost) real? | No: on 340 fresh pairs 0.38, the same as DINOv2 (0.38) and J12's encoder (0.40) |
| J15 | Was 10 seconds too little time to find the goal? | For the first planner, no: 0.40 at 30 seconds against 0.38 at 10. For the map memory, yes: 0.57 against 0.44 |
| J16 | Does comparing the pictures with their columns shifted, to tolerate turns, lift the ceiling of the picture cost? | No: with the real game as the simulator 0.43 against 0.41 on 160 pairs, interval through zero |
| J17 | Does stopping on arrival help the first planner? | No: 0.37 against 0.38 |
| J18 | Does the map memory work without position labels? | No: 0.29, below the first planner (0.38) and the labelled memory (0.47) |
| J19 | Does a network that proposes the next step, with no search, beat the planner? | No: 0.11 against 0.38; above random presses (0.02) |
| J20 | Does the map memory do better with plain picture similarity than with the trained cost? | No: 0.47 against 0.47, and 0.45 against 0.42 on fresh tests |
| J21 | Does 90 seconds help? | The first planner a little: 0.46 against 0.40 at 30 seconds. The map memory not clearly: 0.61 against 0.57 |

## Layout

| Path | Holds |
|---|---|
| `docs/WRITEUP.md` | the whole project in one document |
| `docs/J4_WRITEUP.md` | J4 (the map memory) in more detail |
| `docs/PROPOSAL.md`, `docs/PREREG.md` | the plan and the pass lines, written before the runs |
| `docs/LAB_NOTEBOOK.md` | what happened, in order, including the mistakes |
| `jepa/` | recorder, encoder, predictor, planner, memory and the stage scripts (`j5.py`, `bakeoff.py`, `headtest.py` for J5) |
| `docs/j8/`, `docs/j9/`, `docs/j10/` | the changes and configs used to train LeWM and the two-level model on Doom through H-JEPA's code, and the data configs for le-wm and Temporal-Distance JEPA |
| `results/` | the JSON behind the numbers (the two four-room scores of J10 are in the notebook) |
| `docs/media/` | the clip at the top of this page |
| `doom/map_split.json` | which maps are development maps and which are held out |

## Reproducing it

- **Machine:** every number is from a Mac (M5 Max, 64 GB). Everything large lives on an external volume,
  `/Volumes/Scratch`, through symlinks under `ext/`, which is not committed.
- **Environment:** Python 3.13 with the pinned packages in `requirements.txt`. J8's training ran in a second
  environment (Python 3.11 with H-JEPA's own requirements); see `docs/j8/README.md`.
- **Data that is not in this repo:** the 1 million MAP01–03 frames were recorded by a companion
  project and are expected at `ext/data`. The MAP04 and MAP06 frames can be recorded with `jepa/record.py`.
- **What cannot be rerun from this repo alone:** the companion project that recorded those frames is not
  public, and neither is doomLaya, whose navigator steered J13's walks. So training from scratch needs your
  own recordings in the format `jepa/record.py` writes, and J13's recorder needs your own navigator. The
  result files in `results/` and the analysis that reads them (summaries, intervals, the cost-along-a-path
  figure's statistics) are all here.
- **Weights that are not in this repo:** for J5's encoder check, Meta's `vjepa2_1_vitb_dist_vitG_384.pt`, loaded
  into a model written in `jepa/vjepa21.py` and not compared against Meta's code. For everything else, the DINOv2
  ViT-S/14 state-dict file (`dinov2_vits14_pretrain.pth`) is loaded into a ViT written in `jepa/model.py`. Against
  Meta's own code it agrees exactly when Meta's position-embedding offset is set to 0, and to a mean cosine of 0.998 at Meta's default of 0.1
  (`results/j6_fidelity.json`).
- **Order of the scripts, main line:** `jepa/latency.py` (J2a), `jepa/encode.py`, `jepa/stage1.py` and
  `jepa/probe.py` (J1a), `jepa/train.py`, `jepa/j1.py`, `jepa/j2.py`, `jepa/costhead.py`, `jepa/j3.py` (J3, and
  J4's memory arms through `--arm D` and `--arm E` after `jepa/memory.py` and `jepa/arrive.py`), `jepa/j4.py`
  (J4's first design).
- **Later stages:** `jepa/j5.py`, `jepa/bakeoff.py`, `jepa/headtest.py` and `jepa/j5_actcheck.py` (J5 and J7),
  `jepa/j6.py` and `jepa/fidelity.py` (J6), `jepa/j8.py`, `jepa/j8_data.py`, `jepa/j8_embed.py`,
  `jepa/j8_measure.py` and `jepa/j8_export.py` (J8), `jepa/j9.py` with the configuration and diff in `docs/j9/`
  (J9), `jepa/sight.py` (the line-of-sight reading). Each file's docstring gives its command.
- **After the close:** `jepa/j11.py` (J11, picture size; runs in the main environment). `jepa/j13_record.py` and `jepa/j13_data.py` (J13's walks and training file; the recorder needs `shapely` and a checkout of doomLaya, its path in `DOOMLAYA`). `jepa/j12.py` (J12, and J13 with `J12_STAGE=j13`; runs
  in the le-wm environment against a clone of `HKBU-KnowComp/Temporal-Distance-JEPA`, with `J10C_REPO=tdjepa`). `jepa/j10.py` (J10's
  encoder tests; `seeds` for the second-seed summary) and `jepa/j10c.py` (LeWM from its own repository, planned with stable-worldmodel's CEM solver).
  J10 uses two more environments: H-JEPA's, as in J8, and one for `lucas-maes/le-wm` (Python 3.11 with
  `stable-worldmodel[train,env]` 0.1.1, `hdf5plugin` and `vizdoom`). The changes made to run H-JEPA's
  evaluation on a Mac are in `docs/j10/hjepa_mac.diff`, and the Doom data config for le-wm is
  `docs/j10/lewm_doom_data.yaml`. `jepa/j14.py` (J14), `jepa/j15.py` (J15), `jepa/j20.py` (J20), `jepa/j21.py` (J21), `jepa/shiftcost.py` and `jepa/j16.py` (J16), `jepa/collapse.py` (the collapse check; one call in each of the two environments), `jepa/costpath.py` (the cost-along-a-path figure;
  needs `matplotlib`) and `jepa/demo.py` (the clip; needs Pillow and `ffmpeg`).
- **Not everything can be rerun from this repo alone:** the 1 million frames and a few numbers quoted from
  training logs (the predictors' errors on recorded frames, the LeWM one-step check) live outside it.
- **Maps:** only the development maps in `doom/map_split.json` were used. The held-out maps were never played.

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
  In this repo "H-JEPA" means LeCun's proposed hierarchy in J5 and J7, and that codebase in J8 and J9.
- **The planning cost (read after the close):** Temporal-Distance JEPA (arXiv 2607.25337, where the paper is titled "Progress-JEPA"; its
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
