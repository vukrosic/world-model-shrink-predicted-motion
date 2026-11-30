# Literature: the one-plan check (2026-11-30)

The finding we test: plan once from many start states, execute the plans for real, and compare the progress the model promised with the real progress. Does this "kept share" predict how well the model will plan with full MPC, and at which planning length?

## Closest papers

| Paper | What it already shows | What it leaves open for us |
|---|---|---|
| A Control Theory of Predictability in Latent World Models, 2607.10362 (Jul 2026) | The gap between predicted and true plan cost at the plan the planner commits to bounds suboptimality (≤ 2× gap). Across seeds, single-step validation error is uncorrelated with control success, while a fidelity score on planner-reachable states tracks it. | Does not vary the planning length; does not say how many real executions the check needs; uses seeds of one model, not a wide family of models. |
| Search or Scoring? Diagnosing Why Visual World-Model Planners Fail, 2611.25347 (Nov 2026) | Executes the optimizer's candidates and compares costs on predicted and real outcomes, per episode, to label a failure as search or scoring. | A per-episode diagnosis, not a predictor of a model's MPC success across models or across planning lengths. |
| How Should World Models Be Evaluated for Embodied Decision-Making?, 2606.15032 (Jun 2026) | Position paper; lists "model exploitability" and a predicted-vs-real gap of optimized plans as metrics to report. | No experiment that tests the gap as a predictor. |
| Reward Observability and the Limits of Offline Checkpoint Selection in RSSM World Models, 2607.01736 | 108 offline summaries fail to predict MPC collapse in LunarLander; says offline selection is open. | Uses no real execution; our check spends a small real budget (one plan per start). |
| Objective Mismatch in MBRL, 2002.04523 (L4DC 2020); Wei and Lambert 2024 | One-step likelihood does not always track control performance. | No replacement measure tested across planning lengths. |
| Closing the Train-Test Gap for Gradient-Based Planning, 2512.09929 | Defines a model-simulator gap Δ (real loss − planned loss); large for gradient planning, small for CEM. | Gap used to motivate training data, not to predict success. |
| Imperfect World Models are Exploitable, 2605.15960 | Theory: exploitation is unavoidable on large policy sets; derives a safe horizon. | Theory only; no measured horizon rule. |
| Conformal trust horizons, 2606.24946 | Horizon from one-step residual and expansion rate; fails to predict best CEM-MPC horizon (Kendall −0.15). | See CARD.md. |

## What this means for our finding

- "Predicted-vs-real gap of the chosen plan predicts control success" is no longer new: 2607.10362 proves it and shows it across seeds. Our +0.94/+0.96 Spearman over 37 models is a replication on a different task.
- Still open, and on our original question (how far to plan):
  1. **Planning length.** Does the one-plan check, run at several lengths, tell which length full MPC should use? Round 3 found the single-plan best length (4) differs from the MPC best length (8). Open.
  2. **Cost.** How many start states does the check need before its ranking of models is stable?
  3. **Versus plain error.** Does the check beat multi-step error (err3, err8) and error on random plans? 2607.10362 compares only with single-step error.
- Plan: make (1) the main question, using (2) and (3) as supporting checks.

## Round 9 check (2026-11-30): shrinking predicted object motion

Searched: learned dynamics over-predicting object motion in MPC, scaling down predicted displacement, imagined vs real return over-estimation.

| Paper | What it shows | Difference from ours |
|---|---|---|
| Events, Not Pixels, 2610.29435 | A diffusion world model imagines a return of 6.67 vs a true 2.31 on Boxing; locates where the excess comes from. | Diagnosis of the gap; no fix by rescaling and no MPC success across models. |
| A Definition and Roadmap for World Models, 2607.06401; Physical AI survey, 2610.21171 | Name the planner exploiting optimistic model errors. | No experiment. |
| Residual-attenuated MPC (2026 preprint, from search snippet) | Shrinks a learned residual correction where the model is unreliable. | Region-wise attenuation of a residual on a known model, not a uniform scale on a fully learned model's object motion. |
| Optimistic test-time adaptation, 2610.35636 | Uses optimism on purpose during adaptation. | Opposite direction. |
| Pessimism in offline MBRL (MOPO-style penalties) | Penalize uncertain transitions. | Needs an uncertainty estimate; our fix is one scale, chosen from the one-plan check. |

Not found: a test that shrinking a trained model's predicted object motion raises closed-loop MPC success while leaving the simulator unchanged, across many models. Abstracts were read from search results only (arXiv API rate-limited); confirm before citing.

Verified 2026-11-30 (paper writing): abstracts and author lists of every arXiv entry in the paper's references were checked on arXiv. Round-13 search for prior "scale down predicted dynamics after training" fixes (MPC with learned models, model exploitation, pessimism) found only uncertainty penalties, ensembles and short rollouts (MOPO, MBPO, PETS); no post-hoc shrink of predicted object motion.

