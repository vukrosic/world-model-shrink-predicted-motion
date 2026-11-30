# Results: how far should a learned world model plan?

Bed: `hz.py` (push task from `world-model-planning-failures/world.py`, state input, residual SwiGLU MLP dynamics, CEM-MPC that executes one block and replans). Cost = disk-to-goal distance only (`--shape 0`), so a short horizon cannot see that the agent must first reach the disk. Success = disk within 0.06 of goal at any block. 64 episodes per offset (50, 75) = 128 per cell. Analysis: `analyze.py`. All rows in `results.jsonl`.

## Round 1 (2026-11-30): simulator curves and kill test

**Simulator as model (no model error).** Push without shaping: H1 .58, H2 .73, H4 .84, H8 .97, H12 .99, so push needs about 8 blocks of lookahead. Push with the pull-to-disk term (`--shape 0.1`) is 1.00 at H1, so that cost removes the need for lookahead and is not used. Rooms with straight-line cost: H1 .98, H2 .94, H4 .81, H8 .30, H12 .14. Longer plans get worse with a perfect model, so on rooms the 3-iteration, 64-sample CEM fails at long plans and the curve measures search, not myopia. Rooms is dropped until the planner budget is raised.

**Kill test: 15 learned models (steps 120-1000, width 16/32/64, lr 1e-3/3e-3), H in {1,2,4,8}.**

| model (steps, width, lr) | c | rho_1 | object rho_1 | err at block 8 | H1 | H2 | H4 | H8 | best H |
|---|---|---|---|---|---|---|---|---|---|
| 150, 64, 3e-3 | .9958 | .9978 | .37 | .109 | .03 | .30 | .48 | .38 | 4 |
| 300, 64, 1e-3 | .9962 | .9978 | .46 | .098 | .15 | .56 | .56 | .41 | 2 |
| 175, 64, 3e-3 | .9970 | .9983 | .63 | .079 | .22 | .60 | .49 | .38 | 2 |
| 250, 64, 3e-3 | .9978 | .9990 | .72 | .068 | .67 | .70 | .61 | .64 | 2 |
| 300, 64, 3e-3 | .9984 | .9993 | .77 | .065 | .57 | .59 | .73 | .75 | 8 |
| 400, 64, 3e-3 | .9989 | .9995 | .81 | .042 | .62 | .60 | .66 | .80 | 8 |
| 600, 64, 3e-3 | .9992 | .9996 | .86 | .036 | .68 | .67 | .80 | .88 | 8 |
| 1000, 64, 1e-3 | .9992 | .9997 | .88 | .033 | .78 | .63 | .72 | .86 | 8 |
| simulator | 1 | 1 | 1 | 0 | .58 | .73 | .84 | .97 | 8 |

Full table: `python3 analyze.py`. Over the 13 models that plan at all (best success >= .3):

| predictor | Spearman with best H | Spearman with gain H8 - H2 |
|---|---|---|
| c = sqrt(rho_3 / rho_1) | +0.63 | +0.80 |
| object rho_1 (disk part only) | +0.43 | +0.75 |
| error at block 8 (needs 8 real steps) | -0.57 | -0.74 |
| best success (needs the full planning sweep) | +0.67 | +0.76 |

Takeaway: the kill gate passes (+0.63 > 0.3). Models whose match decays faster plan best at 2-4 blocks, and models close to the simulator plan best at 8, like the simulator. But c ranks no better than plain model quality (best success, block-8 error). So round 1 shows "better models should plan further", not yet that the decay rate carries information beyond quality.

Also: the pooled match over the whole state is .997-.9997 for every model, because the agent's own motion dominates the state energy. The disk part, which decides success, has rho_1 from .22 to .88. A rule that pools all dimensions hides the part the task needs.

**Multi-step training (roll 4), 3 models.** At equal steps it gives slightly worse models (150 steps: err1 .0048 vs .0041) and the same best H pattern (H4 at 150 steps). Error growth err8/err1 is 20 vs 27 at 150 steps, so roll 4 slows decay a little. Too few models to separate decay from quality.

Run times: 0.5-1.7 s training, 1-8 s planning at H <= 8; H12 took 11-20 s and is dropped from model sweeps.

## Round 2 (2026-11-30): equal one-move error, different drift speed

**Speed-up.** The planner now runs all episodes as one torch batch and stops planning for episodes already solved or out of time. Same CEM (64 samples, 3 iterations, 6 elites). A full horizon sweep for one model went from 18 s to 5 s (400-step model: H1 .62, H2 .63, H4 .64, H8 .81, matching round 1). Each model is two processes (H 1,2,4 and H 8), each 1-8 s.

**New training knobs** that change how fast guesses get worse at the same one-move error: `--roll k` (train on k moves in a row) and `--noise` (start each training rollout from a slightly wrong state). Probe without planning (`probe.jsonl`): roll 8 for 200 steps and noise 0.1 for 200 steps both have one-move error .0042-.0044, but step-8 error .081 against .122.

**Grid.** roll 1/2/4/8 x noise 0/0.1 x steps 150/200/300/500 = 32 new models, plus round 1's models. 30 models plan at all (best success >= .3). Analysis: `analyze2.py`.

Growth = err3/err1, the ratio from the 3-move test. Rank correlations over the 30 models:

| target | err1 alone | growth alone | growth with err1 held fixed | growth with err1 and best success held fixed |
|---|---|---|---|---|
| best horizon | -0.43 | -0.19 | **-0.48** | **-0.53** |
| gain from H4 to H8 | -0.67 | -0.02 | **-0.49** | **-0.41** |
| gain from H2 to H8 | -0.61 | +0.21 | -0.09 | n/a |

Matched pairs (equal one-move error, different growth):

| model (steps, roll, noise) | err1 | growth | H2 | H4 | H8 | best H |
|---|---|---|---|---|---|---|
| 500, 4, 0 | .00170 | 4.9 | .60 | .66 | .75 | 8 |
| 500, 4, 0.1 | .00160 | 6.5 | .19 | .45 | .37 | 4 |
| 500, 1, 0.1 | .00166 | 6.9 | .32 | .48 | .33 | 4 |
| 300, 4, 0 | .00222 | 4.5 | .73 | .77 | .89 | 8 |
| 300, 2, 0.1 | .00228 | 6.3 | .27 | .36 | .36 | 4 |

Takeaway: among models that are equally good at guessing one move ahead, the ones whose guesses get worse more slowly over moves 2-3 plan best further ahead (partial Spearman -0.48), and this holds with planning quality also held fixed (-0.53). So the 3-move test carries information about planning length that one-move error and overall quality do not. It predicts whether going from 4 to 8 moves helps, not whether going from 2 to 4 helps (H2->H8 partial -0.09).

Limits: 30 models, one task, success noise about .04-.06 per cell; one-move error is held fixed by rank regression, not by exact matching. On the disk part alone the effect is weaker (disk growth with disk err1 fixed: -0.33 for best H, -0.16 for the H4->H8 gain, 19 models). The noise-trained models also plan worse overall, which the best-success control addresses only linearly.

## Round 3 (2026-11-30): why planning too far hurts (question 3)

Same 37 models as round 2 (plus round 1's no-noise models), rerun with plan diagnostics; MPC success reproduced round 2 exactly (runs are deterministic). Two diagnostics:
- During MPC (`analyze3.py`): at every replan, the chosen plan's imagined and real final disk distance, and the model's disk error on the chosen plan vs on a random plan. Averaged over episodes still unsolved, so better models are measured on harder episodes; used only within one planning length.
- Single plan (`--once`, `analyze3b.py`): one CEM plan from the same 128 start states for every model, at lengths 1-16. Promised progress = start distance - imagined final distance; real progress = start distance - real final distance; kept share = real / promised.

| finding | number |
|---|---|
| the planner picks plans where the model is wrong: model error on the chosen plan / on a random plan (MPC, mean over 37 models) | 1.54 / 1.91 / 1.84 / 1.52 at H1 / 2 / 4 / 8 |
| imagination overpromises more at longer lengths: real minus imagined final distance of the chosen plan | .009 / .036 / .073 / .084 at H1 / 2 / 4 / 8 |
| within each length, MPC success follows that overpromise | Spearman -0.62 / -0.71 / -0.89 / -0.95 |
| single-plan kept share predicts full MPC success | Spearman +0.94 at H4, +0.96 at H8 (37 models) |
| kept share is set by one-move error more than by growth | Spearman with err1 -0.78 to -0.87, with growth -0.14 to -0.29 |
| noise-trained models promise about twice what they deliver | kept share .15-.50 vs .50-.86 for no-noise models at equal err1 |

Takeaway: a world model's guesses are not wrong at random for planning: the planner searches for plans that look good, and finds the ones where the model is too optimistic. That optimism grows with length, and how much of the promised progress is real decides success. One single plan from the start states is enough to measure it.

Not explained yet: single plans make the most real progress at H4 for good models, while MPC is best at H8 (Spearman between the two best lengths -0.40). The long plan's value in MPC is its first move, not the plan's endpoint.

## Round 4 (2026-11-30): search strength (question 5)

Prediction written before the runs: more planner samples finds model errors faster, so the best length gets shorter. It failed.

Single plans, 18 models, samples n = 16 / 64 / 256 (elites 3 / 6 / 24): kept share at H8 .32 / .43 / .55, real progress at H8 .018 / .034 / .043, exploit ratio about the same (1.59 / 1.88 / 1.75). More samples make the chosen plan both more real and slightly more exploiting; the first wins at these sizes.

Full MPC, 6 models:

| model | n=16 H2 / H4 / H8 | n=64 H2 / H4 / H8 | n=256 H2 / H4 / H8 |
|---|---|---|---|
| 500 steps | .67 / .66 / .59 | .72 / .77 / .91 | .63 / .69 / .87 |
| 300 steps roll 4 | .63 / .62 / .63 | .73 / .77 / .89 | .70 / .70 / .78 |
| 300 steps | .49 / .48 / .45 | .59 / .75 / .74 | .54 / .58 / .71 |
| 200 steps roll 2 | .49 / .35 / .41 | .59 / .65 / .62 | .59 / .56 / .54 |
| 150 steps | .24 / .40 / .23 | .34 / .48 / .44 | .31 / .52 / .43 |
| 500 steps roll 4 noise .1 | .14 / .24 / .22 | .19 / .45 / .37 | .23 / .35 / .36 |

Takeaway: with 16 samples no model plans best at 8 (all best at 2-4); with 64-256 good models plan best at 8 and weak ones stay at 2-4. The useful planning length has two caps: how far the search can reach and how far the model can be trusted. n=256 at H8 took 13-21 s for 4 models, over the 10 s limit; n=256 is not used again.

## Round 5 (2026-11-30): goal distance (question 4)

Goals 25 / 50 / 75 steps away, run separately (64 episodes each). The simulator needs about 8 blocks at every distance (H8: .98 / 1.00 / 1.00; H4: .92 / .81 / .86), because the lookahead is for getting behind the disk, not for distance. Good models gain more from H8 at far goals (500 steps: H8 - H4 = +.05 / +.22 / +.04; 1000 steps: .00 / +.12 / +.16; 300 steps roll 4: -.08 / +.12 / +.14). Goal distance does not change the task's need, so question 4 needs a different knob (for example the agent starting farther from behind the disk).

## Round 6 (2026-11-30): the one-plan check, single focus

Focus: one finding only, the one-plan check (plan once from 128 starts, execute, kept share = real progress / promised progress). Literature (`LITERATURE.md`): 2607.10362 (Jul 2026) already proves and shows that the predicted-vs-true cost gap of the committed plan bounds and tracks control success. Our ranking result is a replication on a new task. What is still open is the planning length.

**6a. Check vs plain error (37 models, `analyze4.py`).** Spearman with full MPC success:

| measure | H1 | H2 | H4 | H8 | pooled over (model, length) |
|---|---|---|---|---|---|
| kept share (one plan) | +.94 | +.97 | +.94 | +.96 | +.92 |
| error on chosen plan | +.93 | +.94 | +.92 | +.94 | +.18 |
| error on random plan | +.88 | +.90 | +.90 | +.95 | +.13 |
| disk error after 1 move | +.85 | +.85 | +.85 | +.88 | +.79 |
| error after 3 moves | +.83 | +.84 | +.84 | +.87 | +.79 |
| error after 1 move | +.78 | +.77 | +.80 | +.80 | +.73 |

The check ranks models best, by +.07 to +.17 over held-out error; plan-error measures come close.

**6b. Starts needed (`analyze5.py`, per-start rerun in `ep.jsonl`, identical to the stored runs).** Mean Spearman over 200 random subsets (10th percentile): 16 starts +.82 to +.89 (+.73 to +.84); 32 starts +.89 to +.94 (+.85 to +.92); 128 starts +.94 to +.97. At 32 starts the check already beats every held-out error measure.

**6c. Picking the length fails, for every cheap check.** Over the 24 models that plan (best success ≥ .3), full MPC is best at H8 for 12 and H4 for 9.

| how the length is picked | agrees with MPC | success lost vs MPC best |
|---|---|---|
| argmax kept share | .25 (picks H2 for 16) | .087 |
| argmax real progress of one plan | .21 (picks H4 for 17) | .065 |
| short MPC trial, 6 blocks (`short.jsonl`, `analyze6.py`), argmax success | .21 (picks H1-H2 for 19) | .104 |
| short MPC trial, argmax final closeness | .33 | .079 |
| always H8 | .50 | .030 |

Within one model, kept share is flat across lengths (mean within-model Spearman +.07). The short trial ranks models as well as the check (+.91 to +.98) but prefers H1-H2: in the first 6 blocks short plans solve easy episodes faster, while long plans pay off only later in hard episodes (mean success at H1/2/4/8: short trial .23/.29/.27/.22, full MPC .33/.48/.57/.59).

Takeaway: one cheap trial ranks world models well (+.94 to +.97, 32 starts suffice), but every cheap trial picks a planning length that is too short, because lookahead pays only late in hard episodes.

## Round 7 (2026-11-30): why cheap checks pick short lengths

Per-episode full MPC for all 37 models (`mpcep.jsonl`, tag r3ep; reproduces round 3 exactly; 8 of 74 runs took 11-12 s at machine load 7-15). Each start labelled by the true simulator planner: easy = solved planning 1 block ahead (71), hard = needs 8 (53). `analyze7.py`.

| 24 planning models | H1 | H2 | H4 | H8 |
|---|---|---|---|---|
| success on easy starts | .39 | .57 | .63 | .64 |
| success on hard starts | .26 | .37 | .50 | .54 |

Gain H2 → H8: easy +.07, hard +.17. Hard starts are solved late (block 12 vs 8.5 at H8), and 65% of H8 solves happen after block 6, so a 6-block trial never sees them. Scoring the one-plan check on simulator-hard starts only (`analyze8.py`) removes the short bias: it picks H8 for 21 of 24 models (lost .032, the same as always-H8 .030).

## Round 8 (2026-11-30): lengths up to 16, and the promise test

Full MPC at H12 and H16 for the 24 planning models (`longep.jsonl`, run per offset to stay under 10 s; one run 12.9 s). Now the best length varies: good models peak at 8-16, weak ones at 4 and fall by .1-.3 at 16 (mean success H1..H16 .33/.48/.57/.59/.56/.52; best-length counts 1/2/9/4/6/2). `analyze9.py`-`analyze14.py`.

Gain from planning long (success H12 − H4), Spearman across 24 models: kept share at H4 +.82, 3-move error +.85, disk error +.83, growth err3/err1 +.09. Leave-one-out threshold rule "plan long if score ≥ t": success lost .024 (kept share), .026 (err3), .039 (always H8); gaps are inside the ±.04 noise of 128 episodes, so no measure picks the length clearly better than model quality does.

New: the promised progress of a 16-block plan alone (imagination only, no real execution) ranks MPC success over 37 models at +.94/+.94/+.92/+.94 (H1/2/4/8), close to kept share (+.94 to +.97), and its growth P16/P4 tracks the gain from long planning at +.89, the best of all measures. Reason: real progress of one plan is about the same for every model (.03-.05 at H4-H16), while promised progress ranges .03-.16; weak models promise more the longer they plan, good ones less. Risk: a model that predicts too little motion would promise little and look good. Round 9 tests this.

## Round 9 (2026-11-30): over-promising is a cause, and shrinking it is a fix

Question: kept share and the promise test reward a model that promises little. Are they fooled by a model that is only scaled wrong? Test: after training, multiply the model's predicted disk change per step by a scale d (d < 1 promises less, d > 1 promises more). The agent's predicted motion is unchanged. Scripts: `analyze15.py` (6 base models x 9 scales), `analyze16.py` (d = 0.1 on all 37 models, and 16-block plans). Data: `damp.jsonl` (tags damp, dampmpc, damp16, fix37, simdamp).

Full MPC success, H4/H8, 6 base models (steps, lr, roll, noise):

| model | d 0.1 | d 0.25 | d 0.5 | d 0.75 | d 1 | d 1.5 | d 2 |
|---|---|---|---|---|---|---|---|
| 1000, .001, 1, 0 | .72/.85 | .65/.86 | .65/.80 | .77/.86 | .69/.87 | .70/.83 | .65/.65 |
| 500, .003, 1, 0 | .88/.97 | .81/.91 | .79/.92 | .84/.92 | .77/.91 | .71/.78 | .67/.66 |
| 300, .003, 1, 0 | .70/.83 | .61/.81 | .68/.79 | .70/.79 | .75/.74 | .52/.58 | .44/.38 |
| 200, .003, 1, 0 | .63/.66 | .62/.69 | .55/.66 | .61/.62 | .55/.59 | .51/.35 | .38/.26 |
| 150, .003, 1, 0 | .60/.42 | .61/.47 | .55/.50 | .57/.47 | .48/.44 | .42/.28 | .29/.18 |
| 500, .003, 1, 0.1 | .80/.76 | .72/.73 | .74/.61 | .59/.55 | .48/.33 | .27/.23 | .21/.12 |
| simulator | .90/.97 | | .87/1.00 | | .84/.95 | .85/.95 | .84/.96 |

d = 0.01 gives the same as d = 0.1 (200: .64/.69; 500 noise: .74/.72).

Findings:
1. **Promising more hurts, promising less helps, for learned models only.** From d 1 to d 2, H8 success falls by .22 on average; from d 1 to d 0.1 it rises. The simulator moves by at most .05 at H8 over the same scales. So the harm comes from the model's own over-promising (every model has kept share below 1, from .07 to .79), not from the planner's cost.
2. **The magnitude of predicted disk motion barely matters below 0.5; the direction is what the planner needs.** d 0.01 ≈ d 0.1 ≈ d 0.25. With tiny imagined motion, CEM ranks plans by which one pushes the disk most toward the goal.
3. **The fix on all 37 models (d = 0.1):** H8 success .42 → .57 (mean +.15); 29 models gain more than .05, none lose more than .02; largest gain +.43 (500 steps, noise 0.1: .33 → .76). H4: .41 → .52.
4. **The fix makes long plans pay again.** H8 beats H4 in 26 of 37 models after the fix vs 17 before. At 16 blocks: 500 noise model .24 → .52, 200-step model .47 → .65, 300-step model .69 → .86; the 300-step model's best length moves from 4 to 16.
5. **The check still ranks models after the fix.** Kept share of the unfixed model ranks fixed MPC success at +.91 (H8) and +.85 (H4), vs +.96/+.94 before. It does not predict who gains from the fix (+.04): gains are largest for middle models (kept share .3-.5), small for good models and for broken ones.
6. **Calibration stress test of the measures (30 variants, 6 models x 5 scales).** Kept share ranks MPC success at H8 +.85 over all variants and +.87 within each model across scales; it is not fooled, because in this task promising less is in fact better. Chosen-plan error +.94, promised progress at 16 blocks +.93. Scale-free measures (rank agreement of imagined vs real progress over starts) do worse within a model (+.33 to +.50).

Takeaway: the one-plan check measures over-promising, and over-promising is a cause of planning failure, not only a sign of it: shrinking a trained model's predicted disk motion raises full MPC success for 29 of 37 models and lets them plan longer.

Limits: one task, one cost (disk-goal distance), one planner (CEM). The fix is the scale on the object's predicted motion only; d near 0 needs the agent to reach the disk first, which hurts the simulator at H1 (.55 → .09 at d 0.01). Runs were 2-9 s.

## Round 10 (2026-11-30): why over-promising hurts, and a second task

Data: `mech.jsonl` (push strength and per-block progress, H8), `task2.jsonl` (tasks small and wind). `hz.py` now logs, per executed block, the first action's size (push strength), the real drop in disk-goal distance, and the model's imagined drop.

Mechanism, push task, H8 full MPC:

| model | d | success | push strength | real progress per block | imagined first-block progress |
|---|---|---|---|---|---|
| 500 steps | 2 / 1 / 0.5 / 0.1 | .66 / .91 / .92 / .97 | .63 / .68 / .73 / .75 | .012 / .022 / .023 / .023 | .027 / .025 / .016 / .004 |
| 200 steps | 2 / 1 / 0.5 / 0.1 | .26 / .59 / .66 / .66 | .61 / .63 / .65 / .65 | .006 / .011 / .012 / .012 | .022 / .017 / .010 / .002 |
| 500 steps, noise .1 | 2 / 1 / 0.5 / 0.1 | .12 / .33 / .61 / .76 | .62 / .66 / .68 / .70 | .005 / .007 / .011 / .014 | .026 / .017 / .011 / .002 |
| simulator | 1 / 0.1 | .95 / .97 | .68 / .73 | .029 / .023 | |

Finding: push strength changes little (.61 to .75); what changes is the direction. At d 1 the noisy model promises .017 per block and delivers .007; at d 0.1 it delivers .014, twice as much, with the same push strength. An over-promising model makes the planner choose plans that move the disk only in imagination; with shrunk imagined motion the planner only compares which plan pushes the disk most toward the goal, and those plans also move it in reality.

Second task, wind (the disk also drifts around the centre by itself), 5 models, H4/H8:

| model (steps, noise) | kept share H8 (d 1) | MPC d 1 | MPC d 0.1 |
|---|---|---|---|
| 500, 0 | .96 | 1.00/.97 | .97/.99 |
| 300, 0 | .72 | .93/.90 | .89/.91 |
| 200, 0 | .60 | .80/.80 | .85/.84 |
| 500, .1 | .52 | .78/.70 | .91/.91 |
| 300, .1 | .38 | .52/.35 | .52/.41 |
| simulator | | .95/.68 | .88/.98 |

Findings: (1) kept share orders the 5 models exactly as H8 MPC success does (Spearman 1.0); (2) the shrink fix helps the over-promising middle models (500 noise .1: .70 → .91 at H8) and leaves the best model flat, as on push, even though it also shrinks the predicted drift.

Task small (smaller disk plus 6 distractor numbers): every learned model fails (success ≤ .05 with or without the fix), and runs took 10-16 s. Not informative at this training budget; dropped.

Takeaway: the check replicates on a second task, and over-promising hurts because it steers the planner toward pushes that only work in imagination, not because it makes pushes weaker.

## Round 11 (2026-11-30): a second planner (MPPI)

`hz.py --planner mppi --lam 0.3`: each iteration takes a softmax-weighted mean over all 64 plans, temperature = 0.3 x the cost spread of that episode's plans. Simulator: CEM .84/.95, MPPI .91/.99 (lam .1: .95/.98; lam 1: .85/.72). Data: `mppi.jsonl`.

Full MPC success with MPPI, H4/H8, push task:

| model (steps, noise) | kept share H8 (MPPI one plan) | d 2 | d 1 | d 0.1 | CEM d 1 (round 9) |
|---|---|---|---|---|---|
| 1000, 0 | .71 | .88/.69 | .96/.95 | .91/.84 | .69/.87 |
| 500, 0 | .64 | .85/.70 | .98/.95 | .95/.94 | .77/.91 |
| 300, 0 | .59 | .66/.45 | .89/.89 | .87/.91 | .75/.74 |
| 200, 0 | .51 | .54/.32 | .77/.80 | .85/.90 | .55/.59 |
| 150, 0 | .38 | .30/.06 | .50/.41 | .55/.45 | .48/.44 |
| 500, .1 | .18 | .25/.15 | .58/.45 | .80/.75 | .48/.33 |

Findings:
1. Promising more (d 2) hurts MPPI as much as CEM: H8 drops by .27 on average.
2. Shrinking (d 0.1) helps the over-promising models (500 noise .1: .45 → .75; 200 steps: .80 → .90) and costs the best model .11 at H8 (1000 steps: .95 → .84). With MPPI the fix is not free for good models, unlike CEM.
3. Kept share from an MPPI one-plan run ranks MPPI success at +.93 (H8) and +.94 (H4) over the 6 models, and here it also predicts who gains from the fix: Spearman of kept share with the gain is -.94 at H8 (low kept share, large gain).
4. MPPI beats CEM on every learned model at d 1 (mean H8 .74 vs .65).

Takeaway: over-promising hurts a second planner the same way, and the one-plan check tells which models need their promises shrunk. Limits: 6 models only; runs for the noisy model took 10-15 s at machine load 6-8.

## Round 12 (2026-11-30): when to shrink, decided by the check (MPPI, 37 models)

MPPI (lam 0.3), H8, all 37 models, motion scale 1 vs 0.1, plus the MPPI one-plan check at scale 1. Script `analyze17.py`, data `mppi37.jsonl`.

| rule | mean H8 success |
|---|---|
| never shrink | .490 |
| always shrink (scale 0.1) | .599 |
| shrink when kept share < t, t chosen leave-one-out | .605 |
| best of the two per model (oracle) | .607 |

Findings:
1. Kept share ranks MPPI success at +.95 over 37 models.
2. Shrinking raises 22 models by more than .05 (max +.37: 500 steps, roll 4, noise .1, .43 → .79) and lowers 3 by more than .05. Those 3 are the three models with the highest kept share (.67-.71; 1000 steps .95 → .84).
3. The threshold fit on all models is kept share < .64, which shrinks 32 of 37 models. Leave-one-out, the rule gets .605 of the .607 oracle.
4. Among the 24 models that plan at all (success > .3), kept share predicts the gain from shrinking at -.82.

Takeaway: one number from one plan per start both ranks models and says whether to shrink their promised motion; the rule recovers almost all of the per-model best choice.

Limits: the threshold (.64) is fit on this task and planner; the gap between rule and always-shrink is .006 here and only matters for the best models. Runs 3-10 s at machine load 7-11.

## Round 13: does the rule transfer? (2026-11-30)

Scripts: `analyze18.py` (CEM, push, 37 models), `analyze19.py` (wind, 13 models, CEM H8). Data: `damp.jsonl` fix37, `task2.jsonl`.

CEM on push, no refitting:

| H | never | always shrink | rule t=.5 | rule t=.64 | rule t=.75 | oracle |
|---|---|---|---|---|---|---|
| H4 | .412 | .518 | .478 | .503 | .506 | .522 |
| H8 | .419 | .567 | .535 | .549 | .563 | .568 |

Wind task, 13 models (steps 150-500, roll 1/4, noise 0/.1), CEM H8:

| | value |
|---|---|
| kept share vs success at scale 1 | Pearson +.86, Spearman +.88 |
| kept share vs success at scale 0.1 | Spearman +.80 |
| mean success, scale 1 → 0.1 | .660 → .734 |
| models gaining > .05 / losing > .02 | 7 / 0 |
| max gain | +.22 (500 steps, roll 1, noise .1: .70 → .91) |
| rule t=.64 / always / oracle | .721 / .734 / .734 |

Findings:
1. Kept share ranks models on the wind task too (+.86 over 13 models).
2. With CEM, shrinking never costs more than .02, on push (37 models) or wind (13 models). Always shrinking is within .004 of the oracle, so the threshold rule adds nothing for CEM.
3. The threshold rule matters only for MPPI, where the best models lose up to .11 when shrunk.

Takeaway: the paper's practical claim is "shrink predicted object motion"; kept share ranks models and, for MPPI, flags the few models that should not be shrunk.

## Round 14: two disks, and which model errors shrinking fixes (2026-11-30)

Task `push2` (world.py): one dot, two disks (state 6 numbers), the disks push each other apart. Each disk's goal is 0.1-0.2 away in a random direction; success = sum of the two disk distances < 0.10. Scale d applies to both predicted disk motions. Scripts: `analyze20.py` (phantom motion and direction cosine), `analyze21.py` (push2 table), `analyze22.py` (blurred contact in push models). Data: `push2.jsonl` (tag p2b), `plant.jsonl`, `phantom.jsonl`, `contact.jsonl`. Episodes: 64 (eps 32 x 2 offsets), H8, CEM. Machine load was 8-11 from other jobs, so some runs took 10-24 s planning and up to 14 s training (over the 10 s target).

**Data fix.** The first expert pushed disk A first, so disk B was in contact in 4.5% of blocks vs 20.7% for A, and models under-predicted B's motion 14x (cosine ~.5). The expert now picks which disk goes first from the goal's digits: contact 13.0% / 13.3%, expert success .95-.97. All numbers below use the balanced data (tag p2b). Simulator H8: 1.00.

12 models, kept share at d=1 vs MPC success:

| steps/roll/noise | kept | d1 | d0.1 | d0.5 |
|---|---|---|---|---|
| 1500/1/0 | .88 | .73 | .75 | .81 |
| 1500/2/0 | .79 | .70 | .72 | .84 |
| 1000/4/0 | .71 | .70 | .64 | .77 |
| 1000/1/0 | .70 | .75 | .77 | .88 |
| 1000/2/0 | .70 | .69 | .59 | .73 |
| 700/1/0 | .66 | .41 | .47 | .45 |
| 700/4/0 | .49 | .56 | .56 | .59 |
| 1500/1/.1 | .43 | .19 | .08 | .19 |
| 500/1/0 | .33 | .09 | .09 | .08 |
| 1000/1/.1 | .17 | .05 | .03 | .09 |
| 300/1/0 | .16 | .02 | .00 | .02 |
| 500/1/.1 | -.19 | .02 | .00 | .00 |

- Kept share vs success: Pearson +.90, Spearman +.95.
- d=0.1: mean .409 → .392; 1 model gains > .05, 3 lose > .05 (max loss .11).
- d=0.5: mean .409 → .454; no model loses more than .02; max gain +.14. Models that plan at all (d1 > .3, n=7): .650 → .725.
- Direction cosine between predicted and real disk motion on contact blocks: push2 .56-.89, push .88-.99.

**Planted errors.** The simulator plans with a planted error in its imagination only: `--sim_k` (disk motion x k, over-size), `--sim_rot` (disk motion rotated, direction), `--sim_reach` (imagined contact starts farther out, blurred contact). Push, eps 64, H8:

| imagination | d1 | d0.1 |
|---|---|---|
| exact | .95 | .97 |
| x3 | .92 | .97 |
| rot 30° | .98 | .52 |
| rot 60° | .02 | .04 |
| x3 + rot 30° | .84 | .48 |
| x3 + rot 60° | .33 | .02 |
| reach +.02 | .98 | .99 |
| reach +.04 | .96 | 1.00 |
| reach +.06 | .57 | .98 |
| reach +.08 | .02 | .88 |

Push2, eps 32:

| imagination | d1 | d0.1 | d0.25 | d0.5 |
|---|---|---|---|---|
| exact | 1.00 | .69 | .94 | .95 |
| reach +.06 | .41 | .91 | .92 | .91 |
| rot 30° | .92 | .53 | | |
| x3 | .78 | .91 | | |
| reach +.08 | .28 | .89 | | |

**Blurred contact in learned push models** (held-out blocks binned by the dot-to-disk gap at block start; pred = mean predicted disk move, real = mean real move; false = share of blocks where the disk stays still but the model predicts a move > .005):

| model | pred, gap .15-.25 (real .001) | pred, gap .25-.35 (real 0) | false, gap .25-.35 | false, gap > .35 |
|---|---|---|---|---|
| 150/1/0 | .012 | .009 | .75 | .58 |
| 300/1/0 | .008 | .005 | .41 | .20 |
| 500/1/.1 | .008 | .006 | .55 | .44 |
| 500/1/0 | .006 | .004 | .24 | .10 |
| 1000/1/0 | .005 | .003 | .14 | .04 |

Findings:
1. Kept share ranks models on two disks too (Spearman .95).
2. Shrinking fixes two of the three planted errors: blurred contact (push reach +.06: .57 → .98; push2: .41 → .91) and over-size (push2 x3: .78 → .91). It hurts direction errors (push rot 30°: .98 → .52).
3. Why blurred contact over-promises: at d=1 the imagined disk keeps a small motion from far away, so plans that never touch it look good. Shrunk, only plans that really approach the disk raise the predicted push.
4. Weak and noisy learned models have this error: at gaps where the real disk never moves, the 150-step model predicts motion in 75% of blocks, the 1,000-step model in 14%.
5. On two disks d=0.1 overshoots (simulator 1.00 → .69): both disks must be in place at once, and the linear ranking ignores overshoot. d=0.5 keeps the simulator at .95 and is the safe default across both tasks (push 6-model means: d1 .647, d0.5 .713, d0.1 .748).

Takeaway: shrinking helps because the dominant error of small models is blurred contact and over-size, not wrong direction; on multi-object tasks use d=0.5.

## Round 15: stop at the goal, and a dead zone (2026-11-30)

Two tests of the overshoot limit, and a new fix.
- `--hold` (hz.py): the episode keeps planning after the disk first reaches the goal; success = disk within .06 at the end of the budget. The `passed` field keeps the old lenient rate.
- Task `slide` (world.py): contact gives the disk a velocity (KICK .3) that decays by FR .8 per step; state 6 numbers; distance is measured from the goal to the rest point b + v/(1−FR), so pushing too hard overshoots. Expert 1.00 / .98.
- Dead zone `--tau` (hz.py): each predicted disk move per block shorter than tau (table units) becomes 0, a longer one is shortened by tau (soft threshold). On slide the velocity change gets the same factor; on push2 each disk has its own. Scaling shrinks every move by a factor; the dead zone shrinks every move by a fixed amount, so small phantom moves vanish and real pushes keep their size.

Data: `stop.jsonl` (tags holdsim, slidesim, slidesim2, hold6, slide6, plantdz, dz37, dzn), `push2.jsonl` and `plant.jsonl` (tag p2dz). Script: `analyze23.py`. Episodes 128 (push, slide) and 64 (push2), H8, CEM, shape 0. Load 4-10 from other jobs; most runs took 10-30 s (over the 10 s target).

**Push, simulator, hold (stop at the goal):** d1 .98, d0.5 .98, d0.25 .50, d0.1 .34; tau .005 .96, .01 .95, .02 .96. At d0.1 the lenient rate stays .85-.92: the disk reaches the goal and is then pushed past it.

**Push, 6 learned models, hold:**

| model (steps/noise) | d1 | d0.5 | d0.25 | d0.1 | tau .01 | tau .02 |
|---|---|---|---|---|---|---|
| 1000/0 | .85 | .80 | .42 | .26 | 1.00 | .98 |
| 500/0 | .88 | .89 | .59 | .39 | .99 | .95 |
| 300/0 | .75 | .73 | .53 | .34 | .99 | .97 |
| 200/0 | .53 | .52 | | | .88 | |
| 150/0 | .41 | .37 | | | .34 | .20 |
| 500/.1 | .29 | .47 | | | .52 | .40 |

Means: d1 .618, d0.5 .630, tau .01 .787.

**Push, planted blurred contact (simulator, reach +.06, lenient):** tau 0 .57, .01 .86, .02 .89, .04 .93.

**Push, 37 models, lenient rule (analyze23):** mean d1 .419, ×0.1 .567, tau .01 .564, best of the two .614. The dead zone gains > .05 on 25 models and loses at most .01 on any. Clean models (n=21): d1 .600, ×0.1 .729, tau .789. Noise-trained models (n=16): .181, .354, .269. The dead zone's lead over ×0.1 rises with kept share (Spearman +.60).

**Slide, simulator, end-of-episode success:** d1 .94, d0.5 .91, d0.25 .68, d0.1 .73; tau .01 .95, .02 .97. With planted reach +.06: .07; tau .01 .19, tau .03 .55, d0.5 .88. Reach +.03: .91; tau .01 .92; d0.5 .92.

**Slide, 5 learned models:**

| model (steps/noise) | d1 | d0.5 | d0.1 | tau .01 | tau .01 + d0.5 |
|---|---|---|---|---|---|
| 1000/0 | .66 | .68 | .69 | .89 | |
| 500/0 | .68 | .66 | .77 | .90 | |
| 300/0 | .84 | .84 | .86 | .89 | |
| 200/0 | .77 | .76 | .77 | .88 | .73 |
| 500/.1 | .34 | .46 | .57 | .62 | .67 |

Means: d1 .658, d0.5 .680, d0.1 .732, tau .01 .836.

**Two disks (push2), 12 models, tau .01** (d1, d0.1, d0.5 from round 14):

| model | d1 | d0.1 | d0.5 | tau .01 | tau .01 + d0.5 |
|---|---|---|---|---|---|
| 1500/1/0 | .73 | .75 | .81 | .94 | .89 |
| 1500/2/0 | .70 | .72 | .84 | .92 | .83 |
| 1000/4/0 | .70 | .64 | .77 | .84 | |
| 1000/1/0 | .75 | .77 | .88 | .94 | .83 |
| 1000/2/0 | .69 | .59 | .73 | .83 | |
| 700/1/0 | .41 | .47 | .45 | .62 | .53 |
| 700/4/0 | .56 | .56 | .59 | .78 | |
| 1500/1/.1 | .19 | .08 | .19 | .31 | |
| 500/1/0 | .09 | .09 | .08 | .25 | |
| 1000/1/.1 | .05 | .03 | .09 | .09 | |
| 300/1/0 | .02 | .00 | .02 | .09 | |
| 500/1/.1 | .02 | .00 | .00 | .06 | |

Means: d1 .409, d0.1 .392, d0.5 .454, tau .01 .556. All 12 models gain; none loses. Simulator with reach +.06: d1 .41, tau .01 .52, tau .02 .70 (d0.1 .91).

Literature check (2 searches, 2026-11-30): no paper found that thresholds small predicted object moves in a learned world model before planning; contact-aware world models (ChronoDreamer, arXiv 2512.18619) and contact predictors in the MPC cost (WorldDP) are the nearest.

Findings:
1. Stopping at the goal breaks strong scaling: push simulator d0.1 .98 → .34, slide d0.1 .73, learned push models d0.1 .26-.39 with hold. The overshoot limit is real.
2. The dead zone does not overshoot: simulator .95-.97 on both stop tasks, because real pushes keep their full size.
3. The dead zone beats scaling wherever the dominant error is blurred contact: push hold 6-model mean .787 vs .630 (best scale), slide .836 vs .732, two disks .556 vs .454, all models gaining on slide and two disks.
4. Scaling still wins on noise-trained models on the lenient push rule (.354 vs .269): those models also get direction and size wrong, which a fixed-amount cut does not touch.
5. tau .01 (a sixth of the success radius) worked on every task without tuning; tau .02 is within .03 on clean models.

Takeaway: cut each predicted object move by a fixed small amount instead of by a factor; it removes the phantom moves of blurred contact, keeps real pushes, and works when the object must stop at the goal.

## Next

Round 13 answered both open questions: the .64 threshold is not needed with CEM (always shrinking is within .004 of the oracle) and the wind task replicates ranking and fix. Paper written 2026-11-30: `PAPER.pdf` (ICML preprint, 11 pages with appendix after round 15), source `paper/main.tex`, figures from `figs.py`.

1. Image world model (DINO features): does the shrink fix and the kept-share ranking hold when the model sees pixels?
2. Two objects: done in round 14 (ranking holds, d=0.5 helps, d=0.1 overshoots).
3. Stop at the goal: done in round 15 (scaling overshoots; the dead zone fixes it).
4. Dead zone on an image world model.
5. Dead zone with MPPI (does it avoid the losses on the three best models?) and on wind: untested, listed in Limits.

Paper finished 2026-11-30: appendix C gives every dead-zone model (stop, slide, two disks, 37-model summary); Section 8 states tau was not tuned (simulator .96/.95/.96 at tau .005/.01/.02); Limits add "dead zone tested with CEM only". Abstract 171 words, main text about 4,070 words, 6 figures, 11 pages; arXiv package rebuilt and checked to compile on its own.
