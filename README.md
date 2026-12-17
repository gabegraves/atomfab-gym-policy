# Learning and planning for simulated silicon placement in graphene

**Gabe Graves · Microscopy Hackathon 3.18 · AtomFab Gym**

[Two-page report](SUMMARY.pdf) · [Narrated film](demo_318_atomfab.mp4) · [Captions](demo_318_atomfab.vtt) · [Executed notebook](atomfab_submission.ipynb) · [Fabrication archive](fabrication.zip) · [Methods and credits](METHODS.md)

In trial 79, every beam command moves a silicon atom to the requested site. Five shots in a row move the same atom between sites 37 and 38. The ring stays open.

![Trial 79. The learned policy and the joint planner make the same first swap. Their paths diverge on shot two. Amber disks are silicon, green circles are targets and arrows mark the latest swap.](figures/trial79.png)

The **submitted reinforcement learning agent** is MF-EdgePPO, labeled `policy` in the viewer. It chooses the silicon atom, target neighbor and exposure. In these two series it chose level two on all 1,079 shots. It closed 70 of 128 rings. The starter’s exposure learner, with greedy placement, closed 82 and damaged 12 more sheets.

The **joint planner** (`joint_dp`) works backward from the last shot with the simulator’s public transition probabilities. It closed 96 rings without training. Both approaches use the same observations. The planner explicitly calculates future outcomes. Its score measures planning under known rules.

## Replay the submission

Download and extract [fabrication.zip](fabrication.zip). Open `report.html` locally, choose episode **79**, and switch between `policy`, `joint_dp` and the upstream risk planner (`planner`). Try episode **10** to see the network finish when the joint planner fails. The second viewer is in `repeat/report.html`. The viewers need no installation or network.

To rerun the simulator from this repository, use a CPU and [uv](https://docs.astral.sh/uv/). The commands below use the tested Python version and upstream revision.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "atomfab-gym[notebook,physics] @ git+https://github.com/glorenz1/atomfab-gym.git@28e3492c5cb6b50b943d418387cbcced1f6af98b" numpy==2.5.5 gymnasium==1.4.0 ase==3.30.0
export JAX_PLATFORMS=cpu
unzip -q fabrication.zip -d replay
(cd replay && python fabrication_policy.py)
```

Expect `Verified 1728 hybrid trajectories including frames and non-timing metrics`. This covers nine controllers on 128 and 64 trials. The script checks successes, failures and the upstream baselines. Wall times vary.

To refit the two Q tables and the exposure learner and rebuild both experiments, run the notebook from the repository root in the same environment.

```bash
jupyter nbconvert --to notebook --execute atomfab_submission.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=1800
```

The notebook reloads the trained network, checks every recorded frame against the submitted archive and writes `fabrication-rerun.zip`. It does not repeat the long PPO training run.

## Fit the learned policy

The selected PPO run took 67.5 minutes with one PyTorch CPU thread. The [optional training supplement](training/README.md) includes the trainer and the two development tasks. The [training record](TRAINING.md) explains the computation, checkpoint selection and reward comparison. The notebook needs only the saved PPO weights.

## Reproduce the paper

The [figure script](make_figure.py) reads trial 79 from the enclosed archive. In the environment above, with Lato installed, run `uv run --active --no-project --with pillow==13.0.0 python make_figure.py`. Run `pdflatex -halt-on-error SUMMARY.tex` twice from the project root to compile the [paper](SUMMARY.tex). An [editable copy](SUMMARY.docx) is included.

## Read the comparison

The target is one silicon hexagon at sites 22, 23, 37, 38, 39 and 40 on a 5 × 4 periodic graphene sheet. The minimum matching distance starts at five swaps. Seven shots are available. At most 21 of the 24 synthetic exposure units can be spent, so the effective constraint is the shot count.

| Controller | Built / 128 | Damage / 128 | Accuracy | Exposure | Shots | Built / 64 | Damage / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MF-EdgePPO | 70 | 29 | 89.1% | 11.08 | 5.54 | 37 | 9 |
| Learned exposure | 82 | 41 | 86.7% | 13.04 | 4.60 | 47 | 16 |
| Joint planner | 96 | 24 | 90.2% | 12.80 | 5.45 | 48 | 10 |
| Upstream risk planner | 79 | 18 | 89.2% | 11.45 | 5.64 | 41 | 7 |
| Dose-aware | 73 | 33 | 89.2% | 11.02 | 5.41 | 39 | 10 |
| Greedy | 6 | 17 | 68.1% | 6.46 | 6.46 | 4 | 11 |
| Random | 0 | 31 | 47.1% | 11.93 | 6.16 | 0 | 11 |
| Q learning, sparse | 0 | 38 | 52.5% | 5.80 | 5.80 | 0 | 20 |
| Q learning, costs included | 0 | 36 | 52.1% | 6.30 | 5.88 | 0 | 20 |

The first five columns use 128 paired trials on the previously used seed 845319, with 123 distinct starts. The last two columns use a new public draw after tuning, seed 3182026. All 64 starts were distinct within that draw. Four also appeared in the first. Accuracy is mean final target occupancy. Damage counts trials. Mean exposure and shots include failures, which can stop early. All trials were valid. [Full results](results.json) include both sets of means.

The network trained for 196,608 hybrid interactions. Each Q learner and the learned exposure baseline trained for 1,536. All four fits here use seed 17. Only the two Q learners isolate a reward change. Neither finished a ring. See the [methods](METHODS.md) for the coverage check and the different training budgets.

These are synthetic exchanges checked by short molecular dynamics simulations. The results say nothing about calibrated microscope dwell times or long-term stability.

## Damage-penalty Pareto frontier (supplementary reward analysis)

To isolate how the reward weight changes completion versus damage without coverage collapse, [pareto_sweep.py](pareto_sweep.py) varies only the damage penalty $\lambda_{\text{dmg}}$ in `ExactJointDPController` (holding exposure weight `0.004`, shot weight `0.002`, starts, and the hybrid JAX MD backend fixed; outputs saved in [pareto_sweep.json](pareto_sweep.json)):

| Damage penalty $\lambda_{\text{dmg}}$ | Built / 128 | Damage / 128 | Accuracy (128) | Exposure (128) | Shots (128) | Built / 64 | Damage / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 96 | 29 | 90.62% | 13.02 | 5.02 | 49 | 13 |
| 0.50 | 95 | 26 | 89.71% | 12.84 | 5.23 | 49 | 11 |
| **0.85 (submitted)** | **96** | **24** | **90.23%** | **12.80** | **5.45** | **48** | **10** |
| 1.40 | 95 | 23 | 89.71% | 12.73 | 5.46 | 48 | 9 |
| 2.50 | 88 | 20 | 87.24% | 11.55 | 5.61 | 47 | 6 |

Raising $\lambda_{\text{dmg}}$ from `0.20` to `2.50` monotonically lowers sheet damage (`29 → 20` on the 128-trial draw; `13 → 6` on the fresh 64-trial draw) by spending extra shots at lower exposure. Run `JAX_PLATFORMS=cpu python pareto_sweep.py` in the environment above to reproduce this table.

## Reward card, pitfalls and next physical experiment

- [Reward card](REWARD_CARD.md) documents the state/action space, reward formulations, Pareto tradeoff, independent hybrid verification, and transfer limits.
- [Pitfalls and pre-checks](PITFALLS.md) records the observed RL exposure collapse, Q-table coverage failure, single-run vs. aggregate reversal, zero-rejection MD caveat, and known-model dependency.
- **Next physical experiment:** Calibrate empirical Si–C exchange, unintended-hop, and knock-on damage probabilities versus beam dwell time on a physical aberration-corrected STEM (for example through UTK/ORNL's ATHENA direct atomic fabrication program) and test whether risk-weighted non-myopic planning transfers under measured transition uncertainty.
