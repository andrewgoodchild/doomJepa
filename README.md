# doomJepa

A JEPA-style latent world model and planner for Freedoom, built and measured on one Mac Studio. **The result is
mostly negative:** the planner reaches a goal image on about 0.30 of attempts against 0.02 for random actions, and
only when the goal is nearby. With a perfect simulator in place of the learned one, the same cost still reaches
only 0.40, while a cost on the true position reaches 0.89. The limit is the cost, not the world model.

The project is closed (2026-11-20). A two-level planner over a longer horizon (J5) ended at its development
gates. Three follow-ups (J6 to J8, below) tested the remaining explanations, including the published LeWM code
trained on Doom, and did not change the result.
Every pass line was written before its run (`docs/PREREG.md`), and the misses are reported as misses. The full account is `docs/WRITEUP.md`.

## What JEPA is

A Joint-Embedding Predictive Architecture predicts the future in a learned feature space, not in pixels.

- **Encoder:** turns a frame into a latent (here a frozen DINOv2 ViT-S/14, pooled to 48 tokens of 384 numbers).
- **Predictor:** given the last few latents and an action, predicts the next latent (here `pred2`, 12 transformer
  blocks, 4 context frames, one step is 4 game tics).
- **Planner:** samples action sequences, rolls the predictor forward, and keeps the sequence whose final predicted
  latent is closest to the latent of a goal image. There is no reward and no policy network.

The appeal is that nothing has to render pixels and nothing has to be trained with reward. This repo follows the
DINO-WM form of the idea: the encoder is pretrained and frozen, so only the predictor is trained here, and the
encoder itself was never trained with a JEPA objective.

### Why JEPA gets so much attention

JEPA is a serious bet about how to learn about the world, and most of the attention is about representation
learning, which is not what this repo tested.

**Why it got attention:**
- **The argument is appealing.** Predicting every pixel of the future spends capacity on things that cannot be
  predicted, such as texture and noise. Predicting in feature space lets the model ignore them, in contrast to
  generative video models.
- **Yann LeCun put his weight behind it.** His 2022 position paper framed JEPA as a path to machine intelligence
  that language models cannot reach. Much of the noise is that debate, not the results.
- **The representation results are good.** I-JEPA and V-JEPA learn image and video features that compete with the
  best self-supervised methods. DINOv2, used here, comes from the same family of ideas.
- **V-JEPA 2 showed robot planning.** Its authors report moving a real arm to goal images with no reward and
  little robot data, which made the "world model for planning" claim concrete.

## What was built

| Stage | Question | Reading |
|---|---|---|
| J2a | Does the planner fit 250 ms on the Neural Engine? | Only at the smallest size; the GPU is 2–11x faster, so the planner moved to the GPU |
| J1a | Does latent distance agree with distance in the map? | Pass (0.70 agreement against 0.62 for pixels) |
| J1 | Does the predictor know where an action leads? | First run failed (a float16 overflow), second passed |
| J2 | Does the trained planner fit the budget? | Pass: 162 ms a planning call on the GPU |
| J3 | Does it reach goal images in the real engine? | Pass on its line (0.33 against 0.02 random), far below the ceilings |
| J4 | Can a better cost close the gap? | One failed run and two weak readings |
| J5 | Does a hierarchy over a longer horizon help? | Ended at its gates: yes with a perfect model, no with a learned one |

## The main result

Success is standing within 64 map units and 30° of the goal pose at the end of a 10-second episode, on 300 start
and goal pairs from MAP01–03.

| Arm | At goal |
|---|---|
| Random actions | 0.023 |
| Planner, latent-distance cost | 0.330 |
| Planner, trained cost head | 0.330 |
| Latent-distance cost on the real engine's rollouts (120 pairs) | 0.400 |
| Pose cost on the real engine's rollouts (120 pairs) | 0.892 |
| Replaying the recorded actions | 0.753 |

By distance from start to goal the planner scores 0.457 under 256 units, 0.239 at 256–512 and 0.045 beyond.

## Why it failed

The planning signal failed, not the world model. Distance to a goal image in latent space only says which way
to go when the goal is nearly in view, and in first-person Doom it almost never is.

- **A perfect simulator did not fix it.** With the real engine in place of the learned predictor, the latent
  cost reached 0.40 and a cost on the true position 0.89. The search and the model were fine.
- **Success fell off with distance:** 0.46 under 256 units, 0.24 at 256–512 and 0.05 beyond.
- **Every repair kept the same weakness.** A trained cost head, a pose probe, a longer horizon, a top level
  handing down subgoals, a five-fold larger search and an encoder trained on Doom all still ask whether a
  predicted frame looks like a target frame. None beat the first planner.
- **A better feature score did not mean a better planner.** LeWM trained on Doom ordered recorded frames by
  distance better than DINOv2 (0.651 against 0.564 on the far band) and planned much worse (0.033 against 0.300).

### Why JEPA planning does not fit this problem

- **The cost is only local.** In a first-person view, two places a corridor apart share almost no image content,
  so their latents are simply "different" and the distance says nothing about which way to go. The row with the
  real engine's rollouts shows this: a perfect world model with the latent cost gets 0.40.
- **The horizon is short.** The planner looks 16 tics ahead. A level takes thousands of tics and runs through
  doors, switches and keys, and nothing within 16 tics of the player looks any more like the goal.
- **Doom has no goal image.** "Finish the level" is not a picture the planner can be handed. The task here was
  already a simplification (reach a pose seen in a recording), and it was still out of reach at range.
- **One frame is ambiguous.** Many corridors look alike, and the planner has no memory of where it has been.
- **There is no notion of reward.** Monsters, health and ammunition do not appear in a distance to a goal image.

A memory of the map with routing over it (J4, second design) lifted success to about 0.44 by handing the planner
nearby subgoals, and that gain replicated on fresh pairs. It needs pose-labelled recordings of each map and it
made things worse on maps the predictor was not trained on, so it is a navigation aid for known maps, not a way
to play.

### The hierarchy (J5)

LeCun's proposed answer to long horizons is a hierarchy: a top level that plans in coarse steps over a low
level. J5 tested the top level directly, planning 128 tics ahead in 16-tic steps on 60 development pairs.

| Model used for the 128-tic plan (trained cost head) | At goal |
|---|---|
| The real engine | 0.583 |
| The real engine, 32 tics only | 0.417 |
| The 4-tic predictor rolled 32 steps | 0.150 |
| A predictor trained with a 16-tic step | 0.050 |
| The 16-tic planner on the same pairs | 0.300 |

- **The horizon does matter:** with a perfect model, planning further ahead lifts success from 0.42 to 0.58.
- **The learned models cannot use it:** both fall below the short planner. The 16-tic predictor predicts how a
  scene tends to change but depends little on the action, which is the one thing a planner needs from it.
- **A newer encoder did not help the cost:** V-JEPA 2.1 ViT-B matched DINOv2 as a planning cost and was much
  better at recognising a place (0.54 against 0.22 recall).

**The common cause is the same as in the main result:** the latent cost cannot tell the planner which way a goal
lies unless it is nearly in view, and stacking levels does not fix that.

J5 ended by its stop rule before any test run.

### The follow-ups (J6 to J8)

| Question | Reading |
|---|---|
| Can a trained probe read pose from the frozen features and serve as the cost? (J6) | No: 0.200 on the real engine's rollouts, under plain latent distance (0.400) |
| Does a top level that hands subgoal images to the short planner help? (J7) | No: 0.317 at best with a perfect top level, against 0.583 planning directly and 0.300 for the short planner |
| Does an inverse-dynamics loss make the top predictor use its actions? (J7) | No: 0.050 at goal |
| Is the planner under-searching? (J8, 320 samples × 30 iterations) | No: 0.333 against 0.367 with the real engine as the model |
| Is an encoder trained on Doom a better cost than frozen DINOv2? (J8, LeWM through H-JEPA's code) | On recorded frames, yes: far-band agreement 0.651 against 0.564 |
| Does planning with that trained model beat the first planner? (J8) | No: 0.033 against 0.300, and 0.083 with an inverse-dynamics loss |

The hand-off fails for the same reason as everything else: the short planner cannot reach a subgoal image any
better than it reaches a goal image.

### Why the published results did not carry over to Doom

- **The demonstrations are short-range and in view.** Tabletop arms and top-down mazes keep the goal visible, so
  latent distance to a goal image points the right way. In a first-person corridor it does not, which is what the
  oracle arm above measured.
- **The planning claims are ahead of the evidence.** Of the three public codebases read for this project
  (`facebookresearch/jepa-wms`, `kevinghst/HWM_PLDM`, `lucas-maes/le-wm`; LeWM was later trained and run here, J8), none handled a goal
  beyond the planning horizon in a first-person view.
- **Hierarchy is the proposed answer, and it is mostly still a proposal.** LeCun's architecture has JEPAs
  planning at several time scales, plus a cost module. The published work has mostly built the bottom level.

## Does JEPA have a future?

An opinion, written at the close of the project. Probably yes as a way to learn features, and not yet as a
route to agents that act in the world.

- **Holds up:** the representation results (I-JEPA, V-JEPA), and short-range control from pixels with no
  reward, which worked here and which V-JEPA 2 reports on a real robot arm.
- **Not shown:** acting over long horizons. The planning demonstrations keep the goal in view and a few seconds
  away, which is the one case where latent distance points the right way.
- **Missing from the method:** any account of what to want. There is no reward, value or curiosity, so anything
  beyond "make the camera see this picture" has to come from elsewhere.
- **The likely role:** an ingredient (an encoder or a latent dynamics model) inside a system that also has
  value, memory and exploration.

**Limits of this evidence:** one task, one machine, one seed of each model, three maps, and a small training
budget. For most of the project the encoder was frozen and was not itself trained as a JEPA; the one model
trained end to end (LeWM, J8) had six epochs. It is evidence about goal-image planning, not a verdict on the
whole idea.

## Where the approach does work

- **Short-range control from pixels with no reward:** 0.46 under 256 units against a random floor near zero.
- **Cheap dynamics:** the predictor trains in a few hours on one Mac and a planning call takes 162 ms.
- **Scenes where the goal stays in view,** such as the tabletop and top-down tasks in the JEPA planning papers.

Long-horizon play needs a learned long-range signal: a value function, a reach estimate or a hierarchy. That is
the subject of a separate follow-on project.

## Layout

| Path | Holds |
|---|---|
| `docs/WRITEUP.md` | the whole project in one document |
| `docs/J4_WRITEUP.md` | the last stage in more detail |
| `docs/PROPOSAL.md`, `docs/PREREG.md` | the plan and the pass lines, written before the runs |
| `docs/LAB_NOTEBOOK.md` | what happened, in order, including the mistakes |
| `jepa/` | recorder, encoder, predictor, planner, memory and the stage scripts (`j5.py`, `bakeoff.py`, `headtest.py` for J5) |
| `docs/j8/` | the changes and configs used to train LeWM on Doom through H-JEPA's code |
| `results/` | the JSON behind every number |

## Reproducing it

- **Machine:** every number is from a Mac Studio (M5 Max, 64 GB). The paths in `CLAUDE.md` point at an external
  volume, `/Volumes/Scratch`, through symlinks under `ext/`, which is not committed.
- **Environment:** Python 3.13 with `torch==2.7.0 coremltools==9.0 vizdoom==1.3.2 numpy==2.2.* lpips`.
- **Data that is not in this repo:** the 1 million MAP01–03 frames were recorded by a companion
  project and are expected at `ext/data`. The MAP04 and MAP06 frames can be recorded with `jepa/record.py`.
- **Weights that are not in this repo:** for J5's encoder check, Meta's `vjepa2_1_vitb_dist_vitG_384.pt`, loaded
  into a model written in `jepa/vjepa21.py` and not compared against Meta's code. For everything else, the DINOv2
  ViT-S/14 state-dict file (`dinov2_vits14_pretrain.pth`) is loaded into a ViT written in `jepa/model.py`. Against Meta's own code it agrees exactly when Meta's
  position-embedding offset is set to 0, and to a mean cosine of 0.998 at Meta's default of 0.1
  (`results/j6_fidelity.json`).
- **Order of the scripts:** `jepa/encode.py`, `jepa/train.py`, `jepa/j1.py`, `jepa/j2.py`, `jepa/costhead.py`,
  `jepa/j3.py`, then `jepa/memory.py`, `jepa/arrive.py` and `jepa/j4.py`. Each file's docstring gives its command.
- **Maps:** only the development maps in `doom/map_split.json` were used. The held-out maps were never played.

No hosted model was used for data, labels or evaluation. The code is under the Apache 2.0 licence.
