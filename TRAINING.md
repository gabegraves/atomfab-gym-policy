# Training and selection of the silicon placement policies

This repository compares three new hybrid-trained reinforcement learning controllers (`Hybrid-Afterstate-FVI`, `Hybrid-Afterstate-PI`, and `Hybrid-MF-DoubleFQI`) alongside an untrained value ablation (`V = 0`), the historical `MF-EdgePPO` checkpoint, the exact finite-horizon joint planner (`ExactJointDPController`), three short starter controls (`exposure`, `sparse`, `shaped`), and four upstream baselines (`random`, `greedy`, `dose_aware`, `planner`).

All learned controllers train strictly through `env.reset()` and `env.step()` on `FabricationEnv(TARGET, BUDGET, backend="hybrid")`, where every proposed swap runs four 0.25 fs JAX-MD steps with Tersoff forces before site-occupancy and bond-topology checks.

## Primary hybrid RL suite (December 17, 2026)

### Shared objective and state representation

All three new hybrid RL controllers optimize the same per-step fabrication objective ($\lambda_{\text{dmg}} = 0.85$, $\lambda_{\text{exp}} = 0.004$, $\lambda_{\text{act}} = 0.002$):

$$r_t = \mathbf{1}[\text{complete}] - 0.85\,\mathbf{1}[\text{damage or unstable}] - 0.004\,\text{exposure}_t - 0.002.$$

The target is the 6-silicon hexagon at sites `(22, 23, 37, 38, 39, 40)` on a 5 × 4 periodic graphene sheet (`protected = (2, 3)`, `sensitive = (16, 21)`, `displacement = 5`, `actions = 7`, `exposure = 24`). Every controller reads only public observation fields (`si_at_site`, `target_si`, `protected`, `atom_at_site`, `neighbors`, `budget`, `site_rates`, `action_mask`).

- **`Hybrid-Afterstate-FVI` (primary submitted policy, `checkpoints/hybrid_afterstate_fvi.json`):** Learns a compact value table $V[a, D, b]$ indexed by remaining actions $a \in \{1,\dots,7\}$, exact minimum matching distance $D \in \{1,\dots,a\}$, and a sensitive-detour indicator $b = \mathbf{1}[D_w > D]$. It collects 2,048 hybrid episodes (`10,946` steps, `9,818` relaxed MD swaps, `0` instabilities, `1,253` distinct starts, seed base `710_000`) and performs a single backward fitted Bellman pass over up to 400 hybrid-visited states per $(a, D, b)$ bucket (`4.30 s` fit time). At inference it evaluates 1-step expectations using the public `obs["site_rates"]` table (the same public rate table used by upstream `dose_aware` and `planner`) without graph enumeration or multi-step tree search.
- **`Hybrid-Afterstate-PI` (`checkpoints/hybrid_afterstate_pi.json`):** Uses the same value table $V[a, D, b]$ and 1-step inference rule, but updates $V$ strictly from observed hybrid Monte-Carlo returns $G_t$ across 4 policy-iteration rounds (`4 × 2,048 = 8,192` hybrid episodes, `45,545` steps, `40,541` relaxed MD swaps, `0` instabilities, `2,116` distinct starts, seed bases `710_000..740_000`, `192.52 s` wall time, Polyak blend $\alpha = 0.7$ after iteration 0, exploration $\epsilon \in \{0.12, 0.05, 0.02\}$).
- **`Hybrid-MF-DoubleFQI` (`checkpoints/hybrid_mf_double_fqi.json`):** Model-free cross-fitted Double Backward Fitted Q-Iteration over compact state-action keys $(a, D, b, \Delta D, b_{\text{hit}}, \text{is\_sens}, \text{alt\_sig}, \text{level})$ (`837` learned keys plus coarse shrinkage prior $m = 8$). It collects 2 rounds × 10,240 hybrid episodes (`20,480` episodes, `122,310` steps, `99,168` relaxed MD swaps, `0` instabilities, `2,280` distinct starts, seed bases `750_000, 760_000`, `168.47 s` wall time). It uses no transition-model Bellman backups and no 1-step probability expectation at inference; it derives only the binary sensitive-site indicator via `obs["site_rates"][:, 0, 2] > 0.05`.
- **`Untrained V=0 ablation` (`checkpoints/untrained_v0_ablation.json`):** Identical `HybridAfterstatePolicy` inference code with $V[a, D, b] = 0$ for all $D > 0$ (`0` training steps). Isolates the contribution of learned multi-step value estimates from the 1-step rate expectation.

### Training resources and development diagnostics

The bundled December 17 sprint checkpoints were trained on CPU (`JAX_PLATFORMS=cpu`, single-threaded XLA/BLAS per process) with 32 workers across 32 logical shards (`64` episodes/shard per afterstate iteration, `320` episodes/shard per MF-DoubleFQI round, `40` FVI samples/shard per bucket capped at `400` total; `693.09 s` total wall time including diagnostics). The portable trainer `training/train_hybrid_rl.py` preserves those exact 32 logical shards and deterministic aggregation order while capping concurrent processes at `--workers <= 16`.

| Model | Hybrid episodes | Hybrid steps | Relaxed MD swaps | Unstable | Distinct train starts | Dev-256 regret (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Hybrid-Afterstate-FVI` (primary) | 2,048 | 10,946 | 9,818 | 0 | 1,253 | 0.904 |
| `Hybrid-Afterstate-PI` | 8,192 | 45,545 | 40,541 | 0 | 2,116 | 2.373 |
| `Hybrid-MF-DoubleFQI` | 20,480 | 122,310 | 99,168 | 0 | 2,280 | 2.899 |
| `Untrained V=0 ablation` | 0 | 0 | 0 | 0 | 0 | 58.324 |

Development regret is the shortfall in expected return relative to the joint planner, multiplied by 100. FVI had the smallest shortfall among the three learners on the 256-start `hex_tight_actions` exact-chain benchmark (`checkpoints/train_summary.json`). Training used seed bases `710_000..760_000`, disjoint from the three evaluation draws (`demo` 845319, `repeat` 3182026, and new draw `unseen` 20261218). Because the 5-hop initial configuration space on this 5 × 4 lattice is finite, random training starts partially overlap the evaluation draws; `results.json` reports both full-draw metrics and novel-start-only subsets (`checkpoints/train_starts.json`). On the 128 novel evaluation episodes not seen in FVI's 1,253 training starts, `Hybrid-Afterstate-FVI` achieved `96/128` completions (`75.0%`), `24` damaged sheets (`18.8%`), and mean $J = +0.5267$, compared with its overall 320-trial rate (`237/320 = 74.1%`, $J = +0.5247$).

## Historical MF-EdgePPO baseline (December 16, 2026)

The earlier policy (`mf_edge_ppo.npz`, `edge_policy.py`) is retained in both the repository and `fabrication.zip` under the key `mf_edge_ppo` to document what changed and why.

The December 16 run trained a 22,337-parameter PyTorch actor-critic network on CPU (`JAX_PLATFORMS=cpu`, CUDA disabled, one PyTorch thread per fit). Six processes ran the two longer budgets and three seeds (`17, 29, 41`) concurrently. The selected seed-17 checkpoint at `196,608` hybrid interactions (`168,586` relaxed MD swaps, `0` instabilities) recorded `4,050.46 s` elapsed time including development checks. PPO used `1,024`-step rollouts, minibatches of `256`, up to `4` epochs per update, clip range `0.15`, discount `1.0`, GAE $\lambda = 0.95$, target KL `0.02`, Adam ($\epsilon = 10^{-5}$, cosine LR `3e-4 -> 4.5e-5`), linear entropy decay `0.015 -> 0.002`, smooth L1 value loss (weight `0.25`), and gradient-norm clipping `0.5`.

| Interactions per fit | Seed 17 | Seed 29 | Seed 41 | Median dev regret (pp) |
| --- | ---: | ---: | ---: | ---: |
| 12,288 | 59.058 | 59.932 | 44.557 | 59.058 |
| 49,152 | 18.850 | 55.992 | 43.230 | 43.230 |
| 196,608 | 18.103 | 16.239 | 18.432 | 18.103 |

See `fits.json` for per-fit hashes, timings, and development scores. Across all 320 paired hybrid evaluation episodes, `mf_edge_ppo` collapsed to exposure level 2 on all `1,822/1,822` shots (including `200` shots from unreachable dead states), requested `40` immediate reversals of the preceding command, and completed `176/320` rings ($J = +0.3257$). Moving to exact joint-matching afterstate value estimation (`Hybrid-Afterstate-FVI`) eliminated dose collapse (`[67, 988, 741]` across levels 1/2/3), cut reversals to `2`, lifted completion to `237/320` ($J = +0.5247$), and used about one eighteenth as many hybrid steps (`10,946` vs. `196,608`).

## Starter Q-learning reward comparison

The two upstream tabular Q agents (`sparse-agent.json`, `shaped-agent.json`) and the upstream exposure learner (`exposure-agent.json`) used seed `17`, `1,536` hybrid steps (`887`, `1,024`, and `1,192` relaxed swaps respectively). The Q tables used learning rate `0.2`, discount `0.95`, and $\epsilon = 0.25$. Both tabular Q tables key on persistent slot-ordered configurations and missed `88.2%–90.9%` of decision states across all three evaluation draws, yielding `0/320` completions for both `sparse` and `shaped`. The upstream `exposure` learner paired greedy placement with learned exposure selection and completed `213/320` rings at high sheet damage (`97/320`, `30.3%`, $J = +0.3456$).

## Reproduction

- **Direct `train_agent(env)` API & smoke check:** See [training/README.md](training/README.md). `JAX_PLATFORMS=cpu python training/train_hybrid_rl.py --smoke` runs `train_agent(env)` for FVI, PI, and DoubleFQI on `FabricationEnv(..., backend="hybrid")`.
- **Full 32-shard hybrid RL refit:** `JAX_PLATFORMS=cpu python training/train_hybrid_rl.py --workers 16 --out-dir training_runs/hybrid_full`.
- **Historical MF-EdgePPO trainer:** `training/train_mf_edge_ppo.py` (optional PyTorch dependency in `training/requirements.txt`).
- **Offline verification:** Extract `fabrication.zip` and run `python fabrication_policy.py` to verify all `4,160` hybrid trajectories (`320` episodes × `13` controllers).
