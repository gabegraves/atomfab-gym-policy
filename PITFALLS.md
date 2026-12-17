# Pitfalls and Executable Pre-Checks · Project 3.18 AtomFab Gym

Observed learning, planning, and simulation pitfalls in AtomFab Gym and the concrete verification checks built into the submission and supplementary Pareto sweep.

1. **Model-free RL policy collapse under tight shot budgets (exposure collapse & oscillation).**
   - *Observed failure:* After 196,608 hybrid interactions, MF-EdgePPO chose exposure level 2 on all 1,079 evaluation shots (failing to adapt dose to risk) and spent five consecutive shots oscillating one atom between sites 37 and 38 in trial 79 (`figures/trial79.png`), closing only `70/128` rings vs `96/128` for zero-training backward induction.
   - *Executable check:* Always benchmark RL policies against exact finite-horizon planning (`exact_joint_dp.py`) and inspect per-exposure action histograms alongside aggregate completion counts.

2. **Tabular Q-learning coverage collapse invalidates isolated Q reward comparisons.**
   - *Observed failure:* Both 1,536-step tabular Q learners closed `0/128` rings; the sparse table retained zero values across all 882 stored states, and the cost-shaped table lacked entries for `675/752` decisions (actually raising mean exposure from `5.80` to `6.30`).
   - *Executable check:* Report `state_coverage` explicitly (`fabrication_policy.py`) and isolate reward-weight sensitivity using a zero-coverage-gap planner sweep (`pareto_sweep.py` → `pareto_sweep.json`).

3. **Unintended-swap risk and single-run cherry-picking (Trial 10 vs. 128-trial aggregate).**
   - *Observed behavior:* In trial 10, both controllers suffer an unintended exchange; PPO recovers while `joint_dp` ($\lambda_{\text{dmg}}=0.85$) raises exposure on its final shot and damages the sheet. Looking at trial 10 alone reverses the aggregate conclusion (`96/128` vs `70/128`).
   - *Executable check:* Pair single-trajectory illustrations (`report.html` episode 10 & 79) with full paired-trial tables and a fresh post-tuning draw (`repeat/`, seed `3182026`).

4. **Hybrid MD stability check never rejected an exchange in this regime.**
   - *Observed behavior:* Across all `168,586` training relaxations and all `1,728` packaged evaluation trajectories, `unstable_count == 0`, meaning the 1 fs Tersoff relaxation did not filter outcomes in these runs.
   - *Executable check:* Log `unstable_count` explicitly (`TRAINING.md`) rather than assuming short MD checks constrain physical stability.

5. **Synthetic transition probabilities vs. physical STEM calibration.**
   - *Observed limitation:* `ExactJointDPController` assumes known exact swap/damage probabilities from the simulator's `site_rates`.
   - *Executable check:* Before running on a physical STEM, measure empirical swap/damage rates across beam dwell times and evaluate planner robustness under perturbed/uncertain transition tables.
