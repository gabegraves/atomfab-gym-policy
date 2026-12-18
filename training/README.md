# Training Supplement (`training/`)

Portable CPU training code for both the **primary hybrid RL controllers** (`train_hybrid_rl.py`) and the **historical MF-EdgePPO baseline** (`train_mf_edge_ppo.py`). Replay of the bundled checkpoints and `fabrication.zip` does not require this folder or PyTorch.

Every trainer calls `env.reset()` and `env.step()` on `FabricationEnv(..., backend="hybrid")`, running the full 1 fs Tersoff JAX-MD relaxation check on every proposed exchange.

## Layout

- `train_hybrid_rl.py` — Portable CPU hybrid RL trainer for `Hybrid-Afterstate-FVI` (primary), `Hybrid-Afterstate-PI`, `Hybrid-MF-DoubleFQI`, and the `Untrained V=0` ablation. Uses pure NumPy/SciPy + `atomfab_gym` (no PyTorch required).
- `train_mf_edge_ppo.py` — Historical PyTorch PPO trainer, multi-regime curriculum, and multi-seed median selector for `mf_edge_ppo.npz`.
- `dev_eval.py` — Exact site-level Markov-chain evaluator for development diagnostics (`hex_tight_actions`, `sensitive_corridor`).
- `requirements.txt` — Optional PyTorch dependency needed only for `train_mf_edge_ppo.py`.

## Setup

Create the base CPU environment from the repository root using [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "atomfab-gym[notebook,physics] @ git+https://github.com/glorenz1/atomfab-gym.git@28e3492c5cb6b50b943d418387cbcced1f6af98b" numpy==2.5.5 gymnasium==1.4.0 ase==3.30.0
export JAX_PLATFORMS=cpu
```

Only `train_mf_edge_ppo.py` additionally requires PyTorch:

```bash
uv pip install --index-url https://download.pytorch.org/whl/cpu -r training/requirements.txt
```

## 1. Hybrid RL Suite (`train_hybrid_rl.py` and `fabrication_policy.train_agent`)

### Fast single-environment smoke check (`train_agent(env)`)

Verifies `train_agent(env)` directly on a supplied `FabricationEnv(..., backend="hybrid")` for FVI, PI, and DoubleFQI:

```bash
JAX_PLATFORMS=cpu python training/train_hybrid_rl.py --smoke --out-dir training_runs/hybrid_smoke
```

You can also call `train_agent(env, ...)` directly from Python or a notebook on any `FabricationEnv(..., backend="hybrid")`:

```python
from atomfab_gym import FabricationEnv
from fabrication_policy import TARGET, BUDGET, train_agent

with FabricationEnv(TARGET, BUDGET, backend="hybrid") as env:
    policy = train_agent(env, seed=17, learner="fvi", episodes=256)
```

### Full 32-shard CPU refit (reproducing bundled `checkpoints/`)

The full refit uses **32 fixed logical shards** (`64` episodes/shard per afterstate iteration, `320` episodes/shard per MF-DoubleFQI round, `40` FVI samples/shard per `(a, D, b)` bucket capped at `400` total) with deterministic shard-order aggregation decoupled from the CPU worker pool size (`--workers <= 16`, single-threaded XLA/BLAS):

```bash
JAX_PLATFORMS=cpu python training/train_hybrid_rl.py \
  --workers 16 \
  --out-dir training_runs/hybrid_full
```

Training uses disjoint seed bases (`710_000..760_000`), separate from the three evaluation draws (`demo` 845319, `repeat` 3182026, and fresh post-selection draw `unseen` 20261218).

## 2. Historical MF-EdgePPO Baseline (`train_mf_edge_ppo.py`)

### Quick CPU smoke check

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

### Reproducing the historical bundled checkpoint (`mf_edge_ppo.npz`)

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

For three-seed median selection (`17, 29, 41`), pass `--seeds 17 29 41 --select-median`.
