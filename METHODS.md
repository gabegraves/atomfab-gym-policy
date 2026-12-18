# Experiment notes and credits

## The experiment

I used [AtomFab Gym 0.6.3 and its starter notebook](https://github.com/glorenz1/atomfab-gym/tree/28e3492c5cb6b50b943d418387cbcced1f6af98b/hackathon) for the hybrid environment, controls and paired evaluation. The target is a six-silicon hexagon at sites `(22, 23, 37, 38, 39, 40)` on a 5 × 4 periodic graphene sheet. Sites `2` and `3` are protected. Sites `16` and `21` have elevated damage risk (`sensitive`). Starting configurations are sampled at exact minimum matching distance `5` swaps, with `7` allowed actions and `24` exposure units. The same task, backend (`backend="hybrid"`), and limits apply to every controller.

The simulator draws each step's outcome (intended exchange, unintended slip, miss, or damage) from the requested destination site and exposure level. On an ordinary site the intended exchange probability rises from `38%` to `80%` to `92%` at exposure levels `1`, `2`, and `3`, while damage probability rises from `0.8%` to `1.6%` to `3.5%`. Every proposed swap runs four `0.25 fs` JAX-MD steps with Tersoff forces before checking site assignments and bond topology. Misses and synthetic damage skip relaxation. Synthetic exposure has no conversion to physical microscope dwell time, and the site rate table cannot predict an unstable MD relaxation.

## Scoring the next move

For each legal neighbor, the [policy](hybrid_policies.py) recomputes a minimum-cost assignment between the six silicon atoms and the six target sites. The cost is shortest path distance. It also checks whether penalizing entry to sensitive sites increases that minimum. The fitted value table uses three indices, the number of remaining commands, the minimum total distance and the sensitive-site flag. See the [training record](TRAINING.md) for the sample counts, seeds and fit settings.

For each exposure level, the controller scores the intended arrangement, the unchanged arrangement and the alternatives for an unintended swap. It takes their probability-weighted continuation values, adds the terminal reward for completion where applicable and deducts the expected damage, exposure and action costs. A route that needs more swaps than shots left cannot finish. The controller treats these states separately, using a fixed continuation cost for low-exposure shots. The zero-table control keeps these rules and clears the learned values.

The two afterstate policies differ in how they fit that table. Fitted value iteration backs up expected returns from states sampled during hybrid training. Policy iteration uses observed returns. Double fitted Q iteration learns directly from observed actions and outcomes. It uses a binary sensitivity flag from the public damage rates but does not compute a probability-weighted expectation over next states at inference.

## How the shot budget changes the decision

When exactly as many shots remained as swaps were needed, FVI used the highest level on 430 of 439 decisions. With two spare shots it did so on 113 of 1,047. On all 65 decisions where completion was already impossible, it used the lowest exposure. The [figure data](figures/paired.csv) and [results](results.json) let readers compare these choices with greedy placement and risk planning.

The original PPO policy chose level two on all 1,822 shots. It requested 40 immediate reversals compared with two for FVI. A reversal here means consecutive commands requesting opposite swaps of the same silicon atom. The count describes requests, including those whose realized outcome differed.

## Separate planning comparison

The [joint planner](exact_joint_dp.py) uses backward induction on configurations and remaining budgets. It knows the public outcome rates and pools unreachable states. Its calculation is exact for that reduced site model. It cannot predict a failed relaxation. On these trials it completed 240 rings without training. FVI completed 237. The methods disagreed on 11 outcomes, with four completions unique to FVI and seven unique to the planner.

## Evaluation draws and novel-start accounting

All `13` controllers are evaluated on identical paired starts and per-decision random streams across three `backend="hybrid"` draws totaling `320` episodes (`297` distinct initial configurations):
1. **`demo` (seed `845319`, `128` episodes, `123` distinct starts):** Root `report.json` / `report.html` in `fabrication.zip` (examined during development).
2. **`repeat` (seed `3182026`, `64` episodes, `64` distinct starts):** `repeat/report.json` / `repeat/report.html` (second draw used during development).
3. **`unseen` (seed `20261218`, `128` episodes, `126` distinct starts):** `unseen/report.json` / `unseen/report.html` (new evaluation draw).

Only FVI, PI and Double FQI have training-start records. For other controllers, the overlap and novel-start fields are omitted. For these three fits, `results.json` records both full-draw results and novel-start-only performance excluding any start visited during training (`checkpoints/train_starts.json`). On the `128` pooled evaluation episodes whose starting configuration never appeared in `Hybrid-Afterstate-FVI`'s training rollouts, `Hybrid-Afterstate-FVI` achieved `96/128` completions (`75.0%`), `24` damaged sheets (`18.8%`), and mean $J = +0.5267$ (including `37/46 = 80.4%`, `6` damaged, $J = +0.6290$ on novel starts in `unseen`). All `4,160` evaluated trajectories across all controllers were valid with zero MD instability rejections.

## Contributions

**Gabe Graves** is the sole entrant. This entry covers the target and budgets, hybrid RL controllers (`Hybrid-Afterstate-FVI`, `Hybrid-Afterstate-PI`, `Hybrid-MF-DoubleFQI`, `Untrained V=0` ablation), historical `MF-EdgePPO`, exact joint planner, reward comparison, and analysis.

**Gregory Lorenz** provided AtomFab Gym, the starter workflow, the environment, the upstream agents, the evaluator, and the offline viewer. The upstream project is [MIT licensed](https://github.com/glorenz1/atomfab-gym/blob/28e3492c5cb6b50b943d418387cbcced1f6af98b/LICENSE).

## Offline replay verification (December 17, 2026)

From a freshly extracted `fabrication.zip`, running `JAX_PLATFORMS=cpu python fabrication_policy.py` verified all `4,160` hybrid trajectories (`320` paired episodes across `demo`, `repeat`, and `unseen` × `13` controllers), matching every recorded frame, `evaluation_seed`, `declaration_sha256`, `training` metadata, `coverage` dictionary, and non-timing metric with zero invalid trials.

The verification ran on CPU (`JAX_PLATFORMS=cpu`, single-threaded XLA/BLAS per worker, up to 13 concurrent controllers at a worker limit of 16, CUDA disabled) with Python 3.12.12, AtomFab Gym 0.6.3, NumPy 2.5.5, SciPy 1.18.1, JAX 0.8.3, and JAX-MD 0.2.29 (see [replay-versions.txt](replay-versions.txt)). Measured wall-clock time was `114.24 s` (`1:54.24`), with maximum per-process resident memory `704 MiB` (`721,268 KiB` reported by GNU time). In the same extracted folder, `fabrication_policy.train_agent(env, seed=17, learner="fvi", episodes=4)` trained directly against `FabricationEnv(..., backend="hybrid")` (`18` hybrid steps, `13` relaxed MD swaps, `0` instabilities) and returned a valid action. All three offline HTML viewers (`report.html`, `repeat/report.html`, `unseen/report.html`) rendered cleanly without external dependencies.
