# MF-EdgePPO Training Supplement

Optional, self-contained PyTorch training code for the bundled `mf_edge_ppo.npz` policy. Replay and short control refits in the main repository do not require this folder or PyTorch.

This supplement imports the actor-critic architecture and feature extractor directly from the repository root's `edge_policy.py` and trains against the public `atomfab_gym` hybrid simulator (`FabricationEnv(..., backend="hybrid")`). It contains only the public training curriculum and site-level development selector; no evaluation, test, or holdout splits are included.

## Layout

- `train_mf_edge_ppo.py` — hybrid PPO trainer, multi-regime curriculum, CLI, and optional multi-seed median selection on the development stream.
- `dev_eval.py` — exact site-level Markov-chain evaluator for periodic checkpoint selection and median-seed selection across the two 5 × 4 development settings (`hex_tight_actions` and `sensitive_corridor`).
- `requirements.txt` — PyTorch dependency on top of the base replay environment.

## Setup

Create the base CPU environment from the repository root using [uv](https://docs.astral.sh/uv/), then install PyTorch.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "atomfab-gym[notebook,physics] @ git+https://github.com/glorenz1/atomfab-gym.git@28e3492c5cb6b50b943d418387cbcced1f6af98b" numpy==2.5.5 gymnasium==1.4.0 ase==3.30.0
uv pip install -r training/requirements.txt
export JAX_PLATFORMS=cpu
```

On Linux or Windows machines without CUDA, you can use the CPU wheel index.

```bash
uv pip install --index-url https://download.pytorch.org/whl/cpu -r training/requirements.txt
```

Tested package versions: Python 3.12.12, `atomfab-gym==0.6.3` (commit `28e3492c5cb6b50b943d418387cbcced1f6af98b`), `numpy==2.5.5`, `scipy==1.18.1`, `gymnasium==1.4.0`, `ase==3.30.0`, `jax==0.8.3`, `jax-md==0.2.29`, and `torch==2.15.0`.

## Quick CPU smoke check

Verify imports, hybrid simulator stepping, PPO gradient updates, development scoring, and `.npz` export on the CPU.

```bash
JAX_PLATFORMS=cpu python training/train_mf_edge_ppo.py \
  --arm-name MF_smoke \
  --seeds 17 \
  --steps 32 \
  --rollout-steps 16 \
  --minibatch-size 8 \
  --eval-every 32 \
  --dev-eval-n 2 \
  --out-dir training_runs/smoke
```

This writes `training_runs/smoke/MF_smoke_seed17.npz` and `training_runs/smoke/training_summary.json`. The exported `.npz` loads directly with `PureNumpyEdgePolicy.load(...)` from the repository root's `edge_policy.py`.

## Reproducing the bundled checkpoint settings

The checkpoint metadata identifies MF_hybrid_196k, seed 17, 196,608 hybrid steps and progress shaping. The original training driver supplied the 1,024-step rollout, minibatch size 256, checkpoint period 32,768 and development subset size 16. The corridor check used eight starts.

Use the following command for the selected seed.

```bash
JAX_PLATFORMS=cpu python training/train_mf_edge_ppo.py \
  --arm-name MF_hybrid_196k \
  --seeds 17 \
  --steps 196608 \
  --rollout-steps 1024 \
  --minibatch-size 256 \
  --eval-every 32768 \
  --out-dir training_runs/mf_196k
```

This version repeats the three-seed development selection (`17, 29, 41`) and export the median seed by mean development regret across `hex_tight_actions` and `sensitive_corridor` (256 development starts each, `lam_dmg=0.85`).

```bash
JAX_PLATFORMS=cpu python training/train_mf_edge_ppo.py \
  --arm-name MF_hybrid_196k \
  --seeds 17 29 41 \
  --steps 196608 \
  --rollout-steps 1024 \
  --minibatch-size 256 \
  --eval-every 32768 \
  --select-median \
  --out-dir training_runs/mf_196k_3seed
```

The two shorter runs used smaller budgets and more frequent checks.

- **12,288 steps:** `--arm-name MF_hybrid_12k --steps 12288 --rollout-steps 512 --minibatch-size 128 --eval-every 4096`
- **49,152 steps:** `--arm-name MF_hybrid_49k --steps 49152 --rollout-steps 1024 --minibatch-size 256 --eval-every 12288`
- **Shaping ablation (`Phi = 0`):** add `--no-pbrs`

## Notes on reproducibility

- Training runs strictly on the hybrid backend (`FabricationEnv(..., backend="hybrid")`). Every swap triggers four 0.25 fs JAX-MD relaxation steps.
- Setting `--torch-threads 1` (the default) and running on CPU keeps rollout and gradient math deterministic for a fixed software stack, though exact floating-point agreement across different PyTorch, JAX, or CPU BLAS builds is not guaranteed.
- Keep each run in its own output directory. The single-seed example writes to `training_runs/mf_196k`.
