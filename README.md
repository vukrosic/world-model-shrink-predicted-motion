# Paper starter: shrink the object motion your world model predicts, and planning succeeds more often (small models, 2D pushing)

A starter for an ICML or other conference paper: a finished small-scale paper ([PAPER.pdf](PAPER.pdf)) with the code, logged runs, lab notebook and LaTeX source to rerun it and build on it. Every run takes seconds on a laptop CPU. Open next steps: the dead zone with the MPPI planner, and the same test on an image world model.

## Abstract

**A planner with a learned world model tries many plans in imagination and runs the one that looks best.** A world model here is a small neural network that predicts the next state: where the robot and the object will be after an action.

**Small learned models over-promise.** They imagine a pushed object moving before the robot has touched it. The planner then picks pushes that work only in imagination.

**The fix needs no retraining.** After training, multiply the object motion the model predicts by 0.1. On a 2D pushing task, over 37 learned models, planning success rises from **42% to 57%**, and no model loses more than 2 points.

**When the object must stop on its goal, cut by an amount instead.** Remove every predicted object move shorter than 0.01 and shorten longer moves by 0.01. This keeps real pushes at full size and beats every scale on stop-at-goal, sliding and two-object tasks.

> [!IMPORTANT]
> The planner fails because the model promises too much object motion. Making it promise less, after training, fixes much of the failure. The true simulator, given the same change, plans just as well as before, so the fix corrects a model error, not the planner.

![Main result](figures/main_result.png)

*(a) Each dot is one learned model. Dots above the dashed line plan better after the predicted object motion is multiplied by 0.1. (b) The share of promised progress that one executed plan really delivers ranks the models by planning success.*

---

## How planning with a world model works

The robot (a dot) must push a disk to a goal. At every step the planner samples 64 plans, asks the world model where each plan sends the disk, and runs the first action of the plan whose imagined disk ends closest to the goal. Then it plans again. This is called **model-predictive control (MPC)**.

The model does not need to be right everywhere. It needs to rank plans correctly.

---

## Learned models imagine the disk moving before it is touched

We measured this directly. When the dot is 0.25 to 0.35 away from the disk, the real disk does not move. A weak model still predicts a disk move in **75%** of those cases.

With those imagined moves, a plan that only passes near the disk looks as good as a real push. The planner picks it, and the disk barely moves.

> **The model's errors are not random: it promises progress that does not happen, and the planner seeks out exactly those promises.**

---

## Multiply the predicted object motion by 0.1 after training

| Setting | Models | As trained | Motion ×0.1 | Models that gain | Models that lose |
|---|---|---|---|---|---|
| Push, CEM planner | 37 | 42% | **57%** | 29 | 0 |
| Push, MPPI planner | 37 | 49% | **60%** | 22 | 5 |
| Push with wind | 13 | 66% | **73%** | 7 | 0 |

With a small scale, the planner ranks plans by how hard they push toward the goal, and imagined phantom motion no longer wins.

---

## When the disk must stop on its goal, cut each move by 0.01 instead

Scaling also shrinks real pushes, so the planner keeps pushing a disk that is already on its goal. The true simulator drops from 98% to 34% at ×0.1.

The **dead zone** removes only the small moves: a predicted move shorter than 0.01 per step becomes zero, a longer move is shortened by 0.01.

![Dead zone](figures/dead_zone.png)

| Task | Models | As trained | Best scale | **Dead zone** |
|---|---|---|---|---|
| Push, disk must stop at goal | 6 | 62% | 63% | **79%** |
| Sliding disk | 5 | 66% | 73% | **84%** |
| Two disks | 12 | 41% | 45% | **56%** |

---

## Where it stops working

> [!WARNING]
> - Tested only with small models (50K parameters) that see positions, not images, on 2D pushing tasks.
> - Shrinking hurts when the model gets the push **direction** wrong.
> - With the MPPI planner, ×0.1 costs the 3 best models up to 11 points. The dead zone is tested with CEM only.
> - Test it on an image world model before relying on it.

---

## Is this new?

| Work | Plan-cost gap ranks models | Fix after training | Dead zone on predicted motion |
|---|---|---|---|
| You et al. 2026, [arXiv 2607.10362](https://arxiv.org/abs/2607.10362) | yes | no | no |
| Pessimism: PETS, MOPO, MBPO | no | needs uncertainty or retraining | no |
| This repo | replicates | **yes** | **yes** |

The ranking result replicates You et al. The shrink fix and the dead zone were not found in the literature we checked.

---

## Setup

Everything runs on a laptop CPU: each model trains in 0.5–2 s and each 128-episode evaluation takes 2–10 s. `experiments/hz.py` trains a model and plans (`--damp 0.1` shrinks, `--tau 0.01` is the dead zone, `--planner mppi`, `--task wind|slide|push2`, `--hold` for stop-at-goal, `--sim` plans with the true simulator). `experiments/figs.py` redraws every figure from the saved results, and `paper/build.sh` builds the PDF. All numbers and every round of experiments are in [experiments/NOTEBOOK.md](experiments/NOTEBOOK.md).

MIT licence.
