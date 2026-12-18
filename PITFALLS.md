# Reading the paired trials

## An intended exchange can undo the previous shot

Open trial 79 in the root viewer from [fabrication.zip](fabrication.zip). The PPO controller gets all seven requested exchanges. Its final five commands move the same atom between sites 37 and 38. It uses exposure level two on all 1,822 shots across the three draws. The new learner recomputes a joint assignment after each candidate exchange and chooses all three exposure levels. It finishes this example in five shots at level two. The route alone differs here. Multiple aspects of training and control change in the full comparison.

## A counterexample

On trial 8 in the third viewer, an unintended swap interrupts the FVI route on shot two. It runs out of shots. The exposure learner uses level three throughout and completes the ring. The [notebook](atomfab_submission.ipynb) prints both traces. Over 320 matched trials, only FVI completed 46, only the exposure learner completed 22, both completed 191 and neither completed 61.

## What the aggregate can hide

- A completed ring requires all six atoms in place. Mean final occupancy can stay high even when a controller repeatedly misses one site.
- Damage stops an episode. Low average exposure or few commands can reflect early failure.
- A fresh seed can repeat training configurations. In the third draw, 82 of 128 trials began at a configuration sampled during FVI training. The comparison on the remaining 46 is descriptive.
- The fitted table and the joint planner both use public synthetic probabilities. The planner computes the future explicitly. The three-ring difference on this sample is too small to support an equivalence claim.
- The molecular dynamics check lasts 1 fs per proposed swap. It cannot establish long-term stability or predict a safe physical beam dose.
