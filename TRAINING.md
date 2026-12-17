# Training and selection of the silicon placement policy

The PPO policy, the three short control fits and the joint planner are different experiments. The PPO policy learned a choice over legal exchanges and exposure levels. The supplied exposure learner chose only the exposure, leaving placement to a greedy rule. The joint planner used the given transition probabilities directly. A comparison between those controllers changes the available decisions along with the method.

## Training resources

The December 16 run used the hybrid AtomFab environment with JAX on CPU, CUDA disabled and one PyTorch thread per fit. Six processes ran the two longer budgets and three seeds concurrently. The seed 17 fit at 196,608 interactions recorded 4,050.46 seconds of elapsed time including development checks. This is the duration of one job in that pool. The original timing file does not identify a processor model or give peak memory. The [separate CPU replay](METHODS.md#offline-replay-on-december-17-2026) gives its own measurements.

The archived environment uses Python 3.12.12, AtomFab Gym 0.6.3 at revision 28e3492, PyTorch 2.15.0, NumPy 2.5.5, SciPy 1.18.1, Gymnasium 1.4.0, ASE 3.30.0, JAX 0.8.3 and JAX-MD 0.2.29. Training uses a single-precision network and double-precision molecular dynamics. The selected run sent 168,586 exchanges through the stability check. None triggered an instability rejection. Damage is a separate simulator event.

## Optimizer and policy

The [actor](edge_policy.py) scores legal commands using local features, the other moves of the same atom and the moves of all atoms. Training adds a value head. The exported actor has 22,337 parameters. The checkpoint omits the optimizer and critic. It supports inference, while a new fit starts from initialization.

In the largest fit, PPO collected 1,024 transitions per update, standardized advantages and used minibatches of 256. Updates ran for up to four epochs with a clipping range of 0.15, discount 1, advantage decay 0.95 and a target KL divergence of 0.02. Adam used epsilon 0.00001 and a cosine schedule from 0.0003 toward 0.000045. The entropy coefficient declined linearly from 0.015 toward 0.002. The smooth L1 loss for the value estimate had a breakpoint of 0.2 and an effective weight of 0.25. The gradient norm limit was 0.5.

## Why seed 17

During training, a small development subset selected a checkpoint within each fit. We then scored the selected checkpoints on 256 development starts in each of two settings, a hexagon with a tight action limit and a corridor with damage-sensitive sites. The site model evaluates the expected objective over possible outcomes. Regret is 100 times the difference between the optimal expected objective and the policy's expected objective. It includes costs, so it is distinct from a ring completion rate. We weighted the two settings equally. Smaller values are better.

| Interactions per fit | Seed 17 | Seed 29 | Seed 41 | Median |
|---:|---:|---:|---:|---:|
| 12,288 | 59.058 | 59.932 | 44.557 | 59.058 |
| 49,152 | 18.850 | 55.992 | 43.230 | 43.230 |
| 196,608 | 18.103 | 16.239 | 18.432 | 18.103 |

We chose the budget with the lowest median regret and retained its middle seed. Seed 29 had the lowest individual regret at that budget. The paper reports a single selected policy, so the two public trial series do not measure variation across training seeds. See the [per-fit records](fits.json) for checkpoint identifiers, recorded timing and selection scores. The field best_dev_neg_regret is the earlier checkpoint selection statistic on the smaller subset.

## Reward comparison

The two tabular controls used the same learning rate (0.2), discount (0.95), exploration probability (0.25), seed (17) and budget (1,536 interactions). With only a completion bonus of one, all 882 stored states retained zero action values. With a bonus of ten, a damage cost of eight, a charge of 0.08 per unit of exposure and 0.02 per shot, the policy made some different choices.

In the first 128 trials neither policy finished a ring. Adding costs changed mean final occupancy from 52.5% to 52.1%, mean exposure from 5.80 to 6.30 and the number of damaged sheets from 38 to 36. The second table lacked an entry at 675 of 752 decisions. Charging for dose did not reduce mean exposure in this run. The simultaneous change in bonus and penalties prevents attribution to any single term. One short fit per reward gives little information about performance after longer training.

## Reproduction

The [training instructions](training/README.md) cover the 32-step smoke run, a full fit and the three-seed development selector. The short run reproduced the original loop's seven exported arrays and metadata exactly in our test environment. The long run was not repeated for this packaging check. The [notebook](atomfab_submission.ipynb) refits the three short controls and reads the existing PPO weights. Only the stored policy and its summary accompany the notebook. The other eight PPO checkpoints are identified by their hashes.
