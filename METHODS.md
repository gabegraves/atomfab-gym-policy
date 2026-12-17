# Experiment notes and credits

## The experiment

I used [AtomFab Gym 0.6.3 and its starter notebook](https://github.com/glorenz1/atomfab-gym/tree/28e3492c5cb6b50b943d418387cbcced1f6af98b/hackathon) for the hybrid environment, controls and paired evaluation. The target has six adjacent silicon pairs. Sites 2 and 3 are protected. Sites 16 and 21 have greater damage risk. The same task and limits apply to every controller. The [notebook](atomfab_submission.ipynb) follows the starter workflow with the design in code.

The simulator draws the outcome according to the requested site and exposure. On an ordinary site the intended exchange probability rises from 38% to 80% to 92% at levels one, two and three. Damage rises from 0.8% to 1.6% to 3.5%. A proposed exchange gets four 0.25 fs steps of JAX MD relaxation with Tersoff forces. A miss or synthetic damage skips relaxation. Exposure has no conversion to dwell time. The site model cannot predict an unstable relaxation.

## What the network learned

The deployed [policy](edge_policy.py) assigns each silicon atom to a target by minimum total graph distance. For each legal command it uses the distance change to the assigned target, target occupancy, neighborhood, outcome probabilities, expected progress and immediate cost. Six global features describe the remaining budgets and damage penalty. A shared network combines features by mean and maximum across commands and atoms. It takes the highest scoring legal action, rounding scores to six decimals and breaking ties by action index. Matching uses SciPy. Network inference uses NumPy. No planner values enter the actor.

The [checkpoint](mf_edge_ppo.npz) includes a short run summary in `metadata_json`. The recorded fit used seed 17 and 196,608 hybrid steps, including 168,586 relaxed swaps. The training curriculum varied displacement from one to five, translated the target, changed the sensitive sites and varied both budgets. The damage penalty varied over 0.20, 0.50, 0.85, 1.40 and 2.50. Deployment fixes it at 0.85.

Each step paid one for success, minus the damage penalty for damage or instability, 0.004 per exposure unit and 0.002 per shot. Progress shaping added the change in a potential equal to 0.95 times the positive fraction of initial matching distance removed. The potential is zero on termination, truncation or an unreachable target. The [reward functions](fabrication_policy.py) show the formulas.

Training used PyTorch PPO with a separate value head, 1,024-step rollouts, minibatches of 256, up to four epochs per update, a 0.15 clip range, discount 1 and advantage decay 0.95. The critic also received distances and absolute budgets. Development compared budgets and seeds 17, 29 and 41 using a site-level model of two task settings. The selected fit represents the median seed by development score at the selected budget. Its saved step is 196,608. Reported trials evaluate this one checkpoint. The [training supplement](training/README.md) provides the extracted PPO loop and development selector. The notebook reloads this policy and refits the short controls.

## Two ways to account for risk

The [joint planner](exact_joint_dp.py) values complete configurations with the remaining action and exposure budgets. It sums over exchange, slip, miss and damage outcomes for each legal choice. Completion earns one, damage costs 0.85, exposure costs 0.004 per unit and each shot costs 0.002. It groups positions too far from the target to finish within budget and accounts for their remaining costs. It plans with the site model and executes on the hybrid simulator. The number of possible joint configurations grows rapidly with target size.

The upstream risk planner weights graph paths by local exposure, slip and damage costs and scores a single command at a time. It completed 79 of 128 attempts with 18 damaged trials. Joint planning completed 96 with 24 damaged. In the paired comparison, only the joint planner finished in 23 trials, only the upstream risk planner finished in six, and their completion outcomes agreed in 99. The result describes this task and its chosen penalties. There is no universal best trade between yield and damage.

## What changing reward did

Both upstream Q agents used seed 17, 1,536 hybrid steps, learning rate 0.2, discount 0.95 and exploration probability 0.25. One earned one only for completion. The other earned ten for completion and paid eight for damage, 0.08 per exposure unit and 0.02 per shot. Both had zero completions in each draw. Their tables key on silicon sites in persistent slot order. On the 128-trial draw the sparse table lacked entries on 657 of 742 decisions. The cost-sensitive table lacked entries on 675 of 752. In those cases the upstream agent takes the first legal command. Coverage limits what these runs say about reward design.

The upstream exposure learner uses the cost-sensitive reward with greedy placement. It chooses exposure by learned immediate reward for ordinary and sensitive sites. It closed more rings than PPO on both draws, at higher damage and exposure. The comparison changes the number of learned choices, training time and reward together.

## Trial selection and evidence

Both draws use the official paired evaluator with independently generated episode seeds within each draw. The first seed was used in development. The second draw followed controller selection and used unchanged settings. Both are public simulation examples. No claim depends on unseen jury data. The archive includes the two evaluation plans, reports, offline viewers, a training summary, learned weights and replay source. The root report is the film sample. The second is in `repeat/`. Trial numbers start at one. Durations in the reports measure computation.

Trial 79 is the only failed network build in the first sample with seven intended exchanges. An immediate return to the previous occupancy occurred in 22 of 128 network trials, eight of which still finished. The demonstration illustrates one failure. It cannot establish what caused the other failures. Trial 10 shows the opposite outcome. Both policies requested 24 to 23 and landed at 25. The network recovered in seven shots. The joint planner took damage on the final request from 56 to 39. The [film transcript](TRANSCRIPT.md) maps the scenes to those records.

## Contributions

**Gabe Graves** is the sole entrant. This entry covers the target and budgets, learned edge policy, joint planner, reward comparison and analysis. AI coding assistants helped develop the controllers, training experiments and checks. GPT-6.3 Astra rebuilt the public comparison, wrote the notebook, report and narration, and assembled the film. Inkling v4.2 and Smaug assisted with editing the paper. The voice is synthetic, generated locally with Chatterbox at its native speed. Whisper large-v3 checked the spoken words. No language or speech model controls the beam.

**Gregory Lorenz** provided AtomFab Gym, the starter workflow, the environment, the upstream agents, the evaluator and the offline viewer. The upstream project is [MIT licensed](https://github.com/glorenz1/atomfab-gym/blob/28e3492c5cb6b50b943d418387cbcced1f6af98b/LICENSE). The demonstration uses projected simulator site coordinates. Motion between recorded states is illustrative.

## Offline replay on December 17, 2026

From the extracted fabrication archive, the replay checked 1,728 trajectories and matched their frames and all non-timing metrics. The program loads the saved policies. This measurement excludes the notebook refits and PPO training.

We ran `python fabrication_policy.py` on a shared Linux workstation with one 64-core AMD engineering-sample processor (family 25, model 1, 128 logical CPUs) and 503 GiB of usable RAM. The process had a six-CPU quota and a 24 GiB memory limit. CUDA was disabled. The measurements include a new Python process on each run and exclude installation. Other jobs were active.

The elapsed time was 478.28 s. Peak resident memory reported by GNU time was 742 MiB. These timings describe this replay on a shared machine. They are unsuitable for comparing controller speed across projects.

The replay used Python 3.12.12, AtomFab Gym 0.6.3, NumPy 2.5.5, JAX 0.8.3 and JAX-MD 0.2.29. The [installed package list](replay-versions.txt) records the environment used for this check.
