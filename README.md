# Learning to close a silicon ring in seven simulated beam shots

Gabe Graves (Trained Matter) · Microscopy Hackathon 3 · [Challenge 3.18](https://github.com/glorenz1/atomfab-gym/tree/28e3492c5cb6b50b943d418387cbcced1f6af98b/hackathon)

[![Watch the narrated AtomFab demonstration](figures/poster.jpg)](https://youtu.be/5TCfkq-j6uI)

[Two-page report](SUMMARY.pdf) · [Watch on YouTube](https://youtu.be/5TCfkq-j6uI) · [Download film](demo_318_atomfab.mp4) · [Captions](demo_318_atomfab.vtt) · [Transcript](TRANSCRIPT.md) · [Executed notebook](atomfab_submission.ipynb) · [Fabrication archive](fabrication.zip)

The beam makes every swap the first controller asks for in trial 79. The last five commands shuttle the same atom between sites 37 and 38. The ring stays open. Starting from the same six silicon atoms, the new controller moves the atom at 39 to 38 first and finishes the ring in five shots.

![Trial 79 from the demonstration draw. The original PPO policy oscillates while fitted value iteration closes the ring.](figures/trial79.png)

## What changed

The submitted learner uses **afterstate fitted value iteration** (FVI). For each possible swap it recomputes the shortest assignment of all six atoms to the target sites. A table fitted from 10,946 hybrid simulator steps estimates how much can still be achieved from each resulting arrangement. The controller combines those estimates with the simulator's probabilities of a hit, an unintended swap, a miss or damage. The [policy code](hybrid_policies.py) shows how it selects both a neighbor and an exposure.

I evaluated every controller on the same 320 trials, including failures. FVI finished **24 more rings with 40 fewer damaged sheets** than the starter agent that learns exposure and uses greedy placement. FVI took 0.94 more shots per trial. Damage can end a trial early.

| Controller | Rings / 320 | Damaged / 320 | Mean occupancy | Exposure | Shots | Mean return |
|---|---:|---:|---:|---:|---:|---:|
| Fitted value iteration | 237 | 57 | 90.94% | 13.33 | 5.61 | 0.5247 |
| Policy iteration | 230 | 61 | 90.26% | 13.11 | 5.45 | 0.4934 |
| Double fitted Q iteration | 229 | 66 | 89.48% | 12.92 | 5.38 | 0.4779 |
| Earlier PPO policy | 176 | 63 | 90.00% | 11.39 | 5.69 | 0.3257 |
| Zero continuation table | 34 | 30 | 66.93% | 8.94 | 6.66 | −0.0225 |
| Learned exposure | 213 | 97 | 88.02% | 13.26 | 4.67 | 0.3456 |
| Upstream risk planner | 193 | 41 | 89.43% | 11.64 | 5.78 | 0.4361 |
| Dose-aware | 189 | 68 | 90.10% | 11.35 | 5.59 | 0.3534 |
| Greedy | 12 | 51 | 67.14% | 6.39 | 6.39 | −0.1363 |
| Joint planner, no training | 240 | 58 | 91.35% | 13.04 | 5.52 | 0.5327 |

The [joint planner](exact_joint_dp.py) computes future outcomes under known transition rules. It finished three more rings than FVI. The risk planner damaged 16 fewer sheets than FVI but completed 44 fewer rings. The [reward definition](REWARD_CARD.md) gives the weights for those tradeoffs. Return is our comparison criterion. These are local simulations, with no physical calibration of beam exposure or damage.

### Three paired draws

| Seed | Trials | Distinct starts | FVI rings | Exposure learner rings | Joint planner rings |
|---|---:|---:|---:|---:|---:|
| 845319 | 128 | 123 | 96 | 82 | 96 |
| 3182026 | 64 | 64 | 46 | 47 | 48 |
| 20261218 | 128 | 126 | 95 | 84 | 96 |

The first two draws informed development. The third used a new evaluation seed. Of those 128 trials, 46 began in arrangements absent from the FVI training starts. FVI closed 37 of those 46 rings. Across all three draws the 320 trials used 297 distinct starts. The [full results](results.json) include all 13 controllers, including random actions and the two starter Q learners. See the [failure analysis](PITFALLS.md) for paired wins and losses.

## Replay the submission

Download and extract [fabrication.zip](fabrication.zip). Open `report.html` locally. Choose trial 79 and switch between `mf_edge_ppo`, `policy` (FVI) and `joint_dp`. Open `unseen/report.html` at trial 8 for a case where the exposure learner finishes and FVI fails. The three HTML viewers work offline.

For a CPU replay, run the following from the repository root with [uv](https://docs.astral.sh/uv/). The commands pin the AtomFab Gym revision used for training and evaluation.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "atomfab-gym[notebook,physics] @ git+https://github.com/glorenz1/atomfab-gym.git@28e3492c5cb6b50b943d418387cbcced1f6af98b" numpy==2.5.5 gymnasium==1.4.0 ase==3.30.0
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unzip -q fabrication.zip -d replay
(cd replay && python fabrication_policy.py)
```

The verifier reloads the saved policies and checks every frame and non-timing metric in 4,160 trajectories. Pass `--workers 1` for serial replay. The notebook also runs the verifier, reconstructs the metrics from final site occupancy, traces two paired cases and compares rewards.

```bash
jupyter nbconvert --to notebook --execute atomfab_submission.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=3600
```

### Training and figures

The [training record](TRAINING.md) and [methods](METHODS.md) document the fits, seeds and selection criteria. To train the three new learners on the hybrid backend in a separate output directory, run the first command below. The other commands rebuild the paper figures and the [planner comparison](figures/pareto.png) from the published data.

```bash
python training/train_hybrid_rl.py --workers 16 --out-dir training_runs/hybrid_rl
python make_figure.py
python make_pareto.py
```

[pareto_sweep.py](pareto_sweep.py) reruns the planner at five damage penalties on the first two draws. The [notebook](atomfab_submission.ipynb) checks the shared setting against the archive. [package_archive.py](package_archive.py) rebuilds the archive and results from the released checkpoints.

## Contributions and prior work

Gabe Graves developed this entry at Trained Matter. Before the December 15 kickoff I installed AtomFab Gym, tested the ring and shot budget, ran initial baselines and explored assignment, Bellman planning and reinforcement learning prototypes. The submitted FVI, policy iteration and Double FQI fits, the comparison with the earlier PPO agent, and the matched replays were developed during the hackathon.

Gregory Lorenz provided [AtomFab Gym](https://github.com/glorenz1/atomfab-gym), its starter notebook, environment, reference controllers, evaluation code and offline viewer. The simulator generates the data.
