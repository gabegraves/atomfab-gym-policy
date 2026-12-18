# What the beam controller optimizes

The target is a ring at sites 22, 23, 37, 38, 39 and 40 on a periodic 5 × 4 graphene sheet. Two sites are protected and two have a higher damage rate. Each start has a minimum joint assignment distance of five swaps. Seven commands at three exposure units apiece can use at most 21 of the 24 available units.

The controller sees the occupied sites, neighbors, target and protected masks, remaining budgets, legal commands and public site rates. It chooses one silicon atom, a neighboring carbon site and an exposure level. The simulator samples the outcome and checks each proposed exchange with four 0.25 fs steps of molecular dynamics. A damaged sheet ends the trial.

## Comparing trajectories

For every controller, the [notebook](atomfab_submission.ipynb) recomputes the same return from recorded events.

$$J = \mathbf{1}_{\mathrm{complete}} - 0.85\,\mathbf{1}_{\mathrm{damage}} - 0.004 E - 0.002 N$$

Here $E$ is total synthetic exposure and $N$ is the number of shots. Completion requires all six sites simultaneously. Mean occupancy gives partial credit on failed trials. We report the components separately because the relative cost of a damaged sheet is a design choice.

## What was learned

- Fitted value iteration estimates continuation values on states sampled from the hybrid environment. Policy iteration uses sampled returns. Both use public probabilities to score one command at a time. Clearing the learned table while retaining the terminal rules reduced completions from 237 to 34 in 320 trials.
- Double fitted Q iteration estimates action values from observed transitions. It uses a sensitivity flag derived from the site's damage rate. It does not weight possible outcomes with a transition model at inference.
- The earlier PPO controller used a distance potential and a curriculum with several damage weights. The exposure learner chooses the dose for a greedy placement. Their training budgets and choices differ.
- The sparse starter Q reward pays one for completion. The shaped variant pays ten for completion and deducts eight for damage, 0.08 per exposure unit and 0.02 per command. Both use seed 17 and 1,536 steps. This comparison holds the learning method and budget fixed.

## What happens if damage costs more?

The separate joint planner uses backward induction. In the [sweep](pareto_sweep.json), only its damage penalty changes. All runs use identical seeds, budgets and hybrid physics within each draw.

| Damage weight | Completed / 128 | Damaged / 128 | Completed / 64 | Damaged / 64 |
|---:|---:|---:|---:|---:|
| 0.20 | 96 | 29 | 49 | 13 |
| 0.50 | 95 | 26 | 49 | 11 |
| 0.85 | 96 | 24 | 48 | 10 |
| 1.40 | 95 | 23 | 48 | 9 |
| 2.50 | 88 | 20 | 47 | 6 |

![Completion and damage counts for two draws. Numbers beside joint planner settings give the damage penalty.](figures/pareto.png)

The largest penalty spared nine sheets and cost eight completed rings on the first draw relative to the smallest penalty. The learned policies were held fixed in this analysis. These probabilities describe a simulator. A microscope would require measured exchange and damage rates at each beam setting.
