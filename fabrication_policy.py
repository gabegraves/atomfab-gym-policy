"""Train hybrid RL policies or replay the verified AtomFab 3.18 trials on CPU.

Self-contained entry point shipped both at repository root and inside
`fabrication.zip`. Supports:
  - Reloading all verified hybrid RL checkpoints (`Hybrid-Afterstate-FVI`,
    `Hybrid-Afterstate-PI`, `Hybrid-MF-DoubleFQI`, `Untrained V=0 ablation`),
    historical `MF-EdgePPO`, `ExactJointDPController`, starter controls
    (`exposure`, `sparse`, `shaped`), and upstream baselines
    (`random`, `greedy`, `dose_aware`, `planner`).
  - `train_agent(env, ...)` calling `env.reset()` and `env.step()` directly on
    any supplied `FabricationEnv(..., backend="hybrid")`.
  - Offline verification (`python fabrication_policy.py`) across all 320 paired
    hybrid trajectories (`demo` 128, `repeat` 64, `unseen` 128) × 13 controllers
    = 4,160 trajectories with <= 16 single-threaded CPU workers.
"""
from __future__ import annotations

import os

# Configure single-threaded CPU execution before importing JAX/SciPy/NumPy.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse.csgraph import connected_components

from atomfab_gym import FabricationEnv, RunSettings, StructureDesign
from atomfab_gym.agents.reference import ExposureAgent, baseline
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.environments.actions import silicon_sites
from atomfab_gym.evaluation.policy import (
    EvaluationPlan,
    _compare,
    _episode,
    evaluate,
    export_report,
    state_coverage,
    summarize,
)
from atomfab_gym.simulation.training_transitions import (
    FABRICATION_RATES,
    SENSITIVE_RATES,
    STOCHASTIC,
)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from edge_policy import PureNumpyEdgePolicy
from exact_joint_dp import ExactJointDPController
from hybrid_policies import (
    LAM_ACT,
    LAM_DMG_DEFAULT,
    LAM_EXP,
    HybridAfterstatePolicy,
    HybridModelFreeFQIPolicy,
    StaticGraphCache,
    compact_mf_key,
    compute_move_context,
)

SEED = 17
STEPS = 1536
LAM_DMG = LAM_DMG_DEFAULT
MAX_WORKERS = 16
BASELINES = ("random", "greedy", "dose_aware", "planner")
STUDIES: dict[str, tuple[int, int]] = {
    "demo": (845319, 128),
    "repeat": (3182026, 64),
    "unseen": (20261218, 128),
}
TARGET = StructureDesign(
    "Seven shots to close a ring",
    5,
    4,
    target=(22, 23, 37, 38, 39, 40),
    protected=(2, 3),
    sensitive=(16, 21),
)
BUDGET = RunSettings(displacement=5, actions=7, exposure=24)

CONTROLLER_ORDER: tuple[str, ...] = (
    "policy",
    "afterstate_pi",
    "double_fqi",
    "v0_ablation",
    "mf_edge_ppo",
    "joint_dp",
    "exposure",
    "sparse",
    "shaped",
    *BASELINES,
)

CONTROLLER_LABELS: dict[str, str] = {
    "policy": "Hybrid-Afterstate-FVI",
    "afterstate_pi": "Hybrid-Afterstate-PI",
    "double_fqi": "Hybrid-MF-DoubleFQI",
    "v0_ablation": "Untrained V=0 ablation",
    "mf_edge_ppo": "MF-EdgePPO (historical)",
    "joint_dp": "Exact Joint DP",
    "exposure": "Learned exposure",
    "sparse": "Tabular Q (sparse)",
    "shaped": "Tabular Q (shaped)",
    "random": "Random",
    "greedy": "Greedy",
    "dose_aware": "Dose-aware",
    "planner": "Upstream risk planner",
}


def sparse(t) -> float:
    return float(t.info["success"])


def shaped(t) -> dict[str, float]:
    """Reward used for the two cost-sensitive starter fits."""
    i = t.info
    return dict(
        completion=10.0 * i["success"],
        damage=-8.0 * (i["event"] == "damage"),
        exposure=-0.08 * i["step_exposure"],
        action=-0.02,
    )


def hybrid_objective_reward(
    info: dict[str, Any],
    lam_dmg: float = LAM_DMG,
    lam_exp: float = LAM_EXP,
    lam_act: float = LAM_ACT,
) -> float:
    """Shared per-step fabrication objective used by all hybrid RL controllers."""
    return (
        float(info["success"])
        - lam_dmg * float(info["event"] in ("damage", "unstable"))
        - lam_exp * float(info["step_exposure"])
        - lam_act
    )


def edge_reward(info, penalty, before_phi, after_phi) -> float:
    """Historical PPO training reward with precomputed progress potentials."""
    return (
        float(info["success"])
        - penalty * (info["event"] in ("damage", "unstable"))
        - LAM_EXP * info["step_exposure"]
        - LAM_ACT
        + after_phi
        - before_phi
    )


def progress(distance, start_distance, actions, exposure, done) -> float:
    if done or not 0 < distance <= min(actions, exposure):
        return 0.0
    return 0.95 * max(0.0, 1 - distance / start_distance)


def _snapshot_ctx(ctx: dict[str, Any]) -> dict[str, Any]:
    """Keep only the lightweight fields required for fitted Bellman backup."""
    return {
        "a_rem": ctx["a_rem"],
        "D_now": ctx["D_now"],
        "b_now": ctx["b_now"],
        "D_sp": ctx["D_sp"].copy(),
        "b_sp": ctx["b_sp"].copy(),
        "e_sp": ctx["e_sp"].copy(),
        "sp_sl": ctx["sp_sl"].copy(),
        "sp_dst": ctx["sp_dst"].copy(),
        "lvl_idx": ctx["lvl_idx"].copy(),
        "by_sl": {k: list(v) for k, v in ctx["by_sl"].items()},
        "legal_actions": ctx["legal_actions"].copy(),
        "sr": ctx["sr"],
    }


def _fit_double_fqi_tables(
    transitions: list[tuple[int, tuple[int, ...], float, bool, list[tuple[int, ...]], int]],
    A: int,
    shrink_m: float = 8.0,
) -> tuple[dict[tuple[int, ...], float], dict[tuple[int, ...], float]]:
    """Cross-fitted Double Backward FQI across an A-step finite horizon."""
    by_a = [defaultdict(list), defaultdict(list)]
    for tr in transitions:
        by_a[tr[5] & 1][tr[0]].append(tr)

    Qs: list[dict[tuple[int, ...], float]] = [{}, {}]
    Qcs: list[dict[tuple[int, ...], float]] = [{}, {}]

    def lookup(qd, qcd, k):
        v = qd.get(k)
        if v is not None:
            return v
        return qcd.get(HybridModelFreeFQIPolicy.coarse(k), -0.5)

    for a in range(1, A + 1):
        for h in (0, 1):
            other = 1 - h
            sums: dict[tuple[int, ...], float] = defaultdict(float)
            cnts: dict[tuple[int, ...], int] = defaultdict(int)
            csums: dict[tuple[int, ...], float] = defaultdict(float)
            ccnts: dict[tuple[int, ...], int] = defaultdict(int)
            for _, key, r, done, next_keys, _ in by_a[h][a]:
                if done or not next_keys:
                    y = r
                else:
                    best_k = max(next_keys, key=lambda nk: lookup(Qs[h], Qcs[h], nk))
                    y = r + lookup(Qs[other], Qcs[other], best_k)
                sums[key] += y
                cnts[key] += 1
                ck = HybridModelFreeFQIPolicy.coarse(key)
                csums[ck] += y
                ccnts[ck] += 1
            for ck, s in csums.items():
                Qcs[h][ck] = s / ccnts[ck]
            for k, s in sums.items():
                n = cnts[k]
                prior = Qcs[h][HybridModelFreeFQIPolicy.coarse(k)]
                Qs[h][k] = (s + shrink_m * prior) / (n + shrink_m)

    all_keys = set(Qs[0]) | set(Qs[1])
    Q_mean = {
        k: (0.5 * (Qs[0][k] + Qs[1][k]) if (k in Qs[0] and k in Qs[1]) else Qs[0].get(k, Qs[1].get(k)))
        for k in all_keys
    }
    all_ck = set(Qcs[0]) | set(Qcs[1])
    Qc_mean = {
        ck: (0.5 * (Qcs[0][ck] + Qcs[1][ck]) if (ck in Qcs[0] and ck in Qcs[1]) else Qcs[0].get(ck, Qcs[1].get(ck)))
        for ck in all_ck
    }
    return Q_mean, Qc_mean


def train_agent(
    env: FabricationEnv,
    seed: int = SEED,
    learner: Any = None,
    *,
    episodes: int = 256,
    lam_dmg: float = LAM_DMG,
    max_samples_per_bucket: int = 400,
):
    """Train a controller strictly via `env.reset()` and `env.step()` on `env`.

    - Default (`learner=None` or `"fvi"`): trains `HybridAfterstatePolicy` via
      Hybrid-Afterstate-FVI over states visited on the supplied hybrid `env`.
    - `learner="pi"`: trains `HybridAfterstatePolicy` via empirical hybrid
      Monte-Carlo policy iteration (`Hybrid-Afterstate-PI`).
    - `learner="double_fqi"`: trains model-free `HybridModelFreeFQIPolicy`
      via cross-fitted Double Backward FQI (`Hybrid-MF-DoubleFQI`).
    - `learner=Agent` or `ExposureAgent`: runs the upstream starter trainer for
      reproducing the baseline controls (`sparse`, `shaped`, `exposure`).
    """
    if learner is not None and not isinstance(learner, str) and hasattr(learner, "train"):
        return learner.train(env, steps=STEPS, seed=seed)

    method = "fvi" if learner is None else str(learner).lower()
    if method not in ("fvi", "pi", "double_fqi"):
        raise ValueError(f"Unsupported learner/method: {learner!r}")

    rng = np.random.default_rng(seed)
    gcache = StaticGraphCache()
    A = int(env.settings.actions)
    hybrid_steps = 0
    relaxed_swaps = 0
    unstable_count = 0
    starts_seen: set[tuple[int, ...]] = set()

    backend_name = getattr(
        getattr(env, "sim", None),
        "mode",
        "hybrid" if "positions" in getattr(getattr(env, "observation_space", None), "spaces", {}) else "unknown",
    )

    if method == "fvi":
        buckets: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
        for ep in range(episodes):
            obs, _ = env.reset(seed=int(seed * 100_000 + ep))
            starts_seen.add(tuple(sorted(int(x) for x in silicon_sites(obs))))
            done = False
            while not done:
                ctx = compute_move_context(obs, gcache)
                a, D, b = ctx["a_rem"], ctx["D_now"], ctx["b_now"]
                if 0 < D <= a and len(buckets[(a, D, b)]) < max_samples_per_bucket:
                    buckets[(a, D, b)].append(_snapshot_ctx(ctx))
                legal = ctx["legal_actions"]
                if D <= a:
                    ord_imp = [
                        k for k in range(len(legal))
                        if ctx["D_sp"][ctx["e_sp"][k]] < D
                        and ctx["sens_sp"][ctx["e_sp"][k]] == 0
                        and ctx["lvl_idx"][k] >= 1
                    ]
                    any_imp = [
                        k for k in range(len(legal))
                        if ctx["D_sp"][ctx["e_sp"][k]] < D and ctx["lvl_idx"][k] >= 1
                    ]
                    pool = ord_imp if ord_imp else (any_imp if any_imp else list(range(len(legal))))
                    e_i = int(pool[int(rng.integers(len(pool)))])
                else:
                    e_i = int(rng.integers(len(legal)))
                obs, _, term, trunc, info = env.step(int(legal[e_i]))
                hybrid_steps += 1
                relaxed_swaps += int(info.get("relaxation_fs", 0.0) > 0.0)
                unstable_count += int(info["event"] == "unstable")
                done = bool(term or trunc)

        V = np.zeros((A + 1, A + 1, 2), dtype=np.float64)
        V[:, 0, :] = 1.0
        pol = HybridAfterstatePolicy(V, lam_dmg=lam_dmg)
        for a in range(1, A + 1):
            for D in range(1, a + 1):
                for b in (0, 1):
                    samples = buckets.get((a, D, b), [])
                    if samples:
                        V[a, D, b] = float(np.mean([float(np.max(pol.q_values(c))) for c in samples]))
                if not buckets.get((a, D, 1)):
                    V[a, D, 1] = V[a, D, 0]
        return HybridAfterstatePolicy(
            V,
            lam_dmg=lam_dmg,
            metadata={
                "algorithm": "Hybrid-Afterstate-FVI (fitted value iteration over hybrid-visited states)",
                "backend": backend_name,
                "episodes": int(episodes),
                "hybrid_steps": hybrid_steps,
                "relaxed_swaps": relaxed_swaps,
                "unstable_count": unstable_count,
                "distinct_train_starts": len(starts_seen),
                "seed": int(seed),
            },
        )

    if method == "pi":
        V = np.zeros((A + 1, A + 1, 2), dtype=np.float64)
        V[:, 0, :] = 1.0
        n_iters = 4
        eps_per_iter = max(1, episodes // n_iters)
        schedule = [0.0, 0.12, 0.05, 0.02]
        for it_idx, eps_ex in enumerate(schedule):
            pi_cur = None if it_idx == 0 else HybridAfterstatePolicy(V, lam_dmg=lam_dmg)
            sums = np.zeros((A + 1, A + 1, 2), dtype=np.float64)
            cnts = np.zeros((A + 1, A + 1, 2), dtype=np.int64)
            for ep in range(eps_per_iter):
                obs, _ = env.reset(seed=int(seed * 100_000 + it_idx * 10_000 + ep))
                starts_seen.add(tuple(sorted(int(x) for x in silicon_sites(obs))))
                traj = []
                done = False
                while not done:
                    ctx = compute_move_context(obs, gcache)
                    a, D, b = ctx["a_rem"], ctx["D_now"], ctx["b_now"]
                    legal = ctx["legal_actions"]
                    if pi_cur is None:
                        if D <= a:
                            ord_imp = [
                                k for k in range(len(legal))
                                if ctx["D_sp"][ctx["e_sp"][k]] < D
                                and ctx["sens_sp"][ctx["e_sp"][k]] == 0
                                and ctx["lvl_idx"][k] >= 1
                            ]
                            any_imp = [
                                k for k in range(len(legal))
                                if ctx["D_sp"][ctx["e_sp"][k]] < D and ctx["lvl_idx"][k] >= 1
                            ]
                            pool = ord_imp if ord_imp else (any_imp if any_imp else list(range(len(legal))))
                            e_i = int(pool[int(rng.integers(len(pool)))])
                        else:
                            e_i = int(rng.integers(len(legal)))
                    elif rng.random() < eps_ex:
                        e_i = int(rng.integers(len(legal)))
                    else:
                        e_i = int(np.argmax(np.round(pi_cur.q_values(ctx), 12)))
                    obs, _, term, trunc, info = env.step(int(legal[e_i]))
                    hybrid_steps += 1
                    relaxed_swaps += int(info.get("relaxation_fs", 0.0) > 0.0)
                    unstable_count += int(info["event"] == "unstable")
                    done = bool(term or trunc)
                    traj.append((a, D, b, hybrid_objective_reward(info, lam_dmg=lam_dmg)))
                G = 0.0
                for a, D, b, r in reversed(traj):
                    G += r
                    if 0 < D <= a:
                        sums[a, D, b] += G
                        cnts[a, D, b] += 1
            V_new = np.zeros((A + 1, A + 1, 2), dtype=np.float64)
            V_new[:, 0, :] = 1.0
            for a in range(1, A + 1):
                for D in range(1, a + 1):
                    for b in (0, 1):
                        if cnts[a, D, b] > 0:
                            V_new[a, D, b] = sums[a, D, b] / cnts[a, D, b]
                        elif it_idx > 0:
                            V_new[a, D, b] = V[a, D, b]
                    if cnts[a, D, 1] == 0:
                        V_new[a, D, 1] = V_new[a, D, 0]
            alpha = 1.0 if it_idx == 0 else 0.7
            V = (1.0 - alpha) * V + alpha * V_new
            V[:, 0, :] = 1.0
        return HybridAfterstatePolicy(
            V,
            lam_dmg=lam_dmg,
            metadata={
                "algorithm": "Hybrid-Afterstate-PI (empirical hybrid Monte-Carlo policy iteration)",
                "backend": backend_name,
                "episodes": int(eps_per_iter * n_iters),
                "hybrid_steps": hybrid_steps,
                "relaxed_swaps": relaxed_swaps,
                "unstable_count": unstable_count,
                "distinct_train_starts": len(starts_seen),
                "seed": int(seed),
            },
        )

    # method == "double_fqi"
    all_transitions = []
    pol_mf: HybridModelFreeFQIPolicy | None = None
    eps_per_round = max(2, episodes // 2)
    ep_counter = 0
    for rd, eps_ex in enumerate((1.0, 0.25)):
        for ep in range(eps_per_round):
            obs, _ = env.reset(seed=int(seed * 100_000 + rd * 50_000 + ep))
            starts_seen.add(tuple(sorted(int(x) for x in silicon_sites(obs))))
            ctx = compute_move_context(obs, gcache)
            done = False
            while not done:
                a, D = ctx["a_rem"], ctx["D_now"]
                legal = ctx["legal_actions"]
                if pol_mf is None:
                    if D <= a and rng.random() < 0.85:
                        ord_imp = [
                            k for k in range(len(legal))
                            if ctx["D_sp"][ctx["e_sp"][k]] < D and ctx["sens_sp"][ctx["e_sp"][k]] == 0
                        ]
                        any_imp = [k for k in range(len(legal)) if ctx["D_sp"][ctx["e_sp"][k]] < D]
                        pool = (
                            ord_imp
                            if (ord_imp and rng.random() < 0.85)
                            else (any_imp if any_imp else list(range(len(legal))))
                        )
                        e_i = int(pool[int(rng.integers(len(pool)))])
                    else:
                        e_i = int(rng.integers(len(legal)))
                elif rng.random() < eps_ex:
                    if D <= a and rng.random() < 0.7:
                        imp = [k for k in range(len(legal)) if ctx["D_sp"][ctx["e_sp"][k]] < D]
                        e_i = int(imp[int(rng.integers(len(imp)))]) if imp else int(rng.integers(len(legal)))
                    else:
                        e_i = int(rng.integers(len(legal)))
                else:
                    best_q = -1e18
                    e_i = 0
                    for k in range(len(legal)):
                        q = pol_mf.q_val(compact_mf_key(ctx, k))
                        if q > best_q + 1e-12:
                            best_q = q
                            e_i = k
                key = compact_mf_key(ctx, e_i)
                next_obs, _, term, trunc, info = env.step(int(legal[e_i]))
                hybrid_steps += 1
                relaxed_swaps += int(info.get("relaxation_fs", 0.0) > 0.0)
                unstable_count += int(info["event"] == "unstable")
                done = bool(term or trunc)
                r = hybrid_objective_reward(info, lam_dmg=lam_dmg)
                if done:
                    next_keys: list[tuple[int, ...]] = []
                    nctx = None
                else:
                    nctx = compute_move_context(next_obs, gcache)
                    next_keys = list({compact_mf_key(nctx, j) for j in range(len(nctx["legal_actions"]))})
                all_transitions.append((a, key, r, done, next_keys, ep_counter))
                ctx = nctx
            ep_counter += 1
        Q_cur, Qc_cur = _fit_double_fqi_tables(all_transitions, A=A, shrink_m=8.0)
        pol_mf = HybridModelFreeFQIPolicy(Q_cur, Qc_cur)

    assert pol_mf is not None
    pol_mf.metadata = {
        "algorithm": "Hybrid-MF-DoubleFQI (model-free cross-fitted double backward FQI)",
        "backend": backend_name,
        "episodes": int(ep_counter),
        "hybrid_steps": hybrid_steps,
        "relaxed_swaps": relaxed_swaps,
        "unstable_count": unstable_count,
        "distinct_train_starts": len(starts_seen),
        "q_keys": len(pol_mf.Q),
        "seed": int(seed),
    }
    return pol_mf


def fit_controls(directory: Path) -> dict[str, int]:
    """Hold the seed, task, algorithm and interactions fixed for the Q reward comparison."""
    counts = {}
    for name, learner, reward in (
        ("sparse", Agent, sparse),
        ("shaped", Agent, shaped),
        ("exposure", ExposureAgent, shaped),
    ):
        def record(t):
            nonlocal swaps
            swaps += int(t.info["relaxation_fs"] > 0)
            return reward(t)

        swaps = 0
        with FabricationEnv(TARGET, BUDGET, backend="hybrid", reward_fn=record) as env:
            fitted = train_agent(env, SEED, learner)
        fitted.save(directory / f"{name}-agent.json")
        counts[name] = swaps
        print(name, swaps, "relaxed swaps", flush=True)
    return counts


def _ckpt_path(directory: Path, filename: str) -> Path:
    candidate = directory / "checkpoints" / filename
    return candidate if candidate.exists() else directory / filename


def controllers(directory: Path) -> dict[str, Any]:
    return {
        "policy": HybridAfterstatePolicy.load(_ckpt_path(directory, "hybrid_afterstate_fvi.json")),
        "afterstate_pi": HybridAfterstatePolicy.load(_ckpt_path(directory, "hybrid_afterstate_pi.json")),
        "double_fqi": HybridModelFreeFQIPolicy.load(_ckpt_path(directory, "hybrid_mf_double_fqi.json")),
        "v0_ablation": HybridAfterstatePolicy.load(_ckpt_path(directory, "untrained_v0_ablation.json")),
        "mf_edge_ppo": PureNumpyEdgePolicy.load(directory / "mf_edge_ppo.npz", lam_dmg=LAM_DMG),
        "joint_dp": ExactJointDPController(dmg_pen=LAM_DMG),
        "exposure": ExposureAgent.load(directory / "exposure-agent.json"),
        "sparse": Agent.load(directory / "sparse-agent.json"),
        "shaped": Agent.load(directory / "shaped-agent.json"),
    }


def _eval_controller_worker(args: tuple[str, dict[str, Any], int, str]) -> tuple[str, list[dict[str, Any]]]:
    directory_str, plan_doc, seed, name = args
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    directory = Path(directory_str)
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

    plan = EvaluationPlan(
        StructureDesign(**plan_doc["structure"]),
        RunSettings(**plan_doc["settings"]),
        episodes=plan_doc["episodes"],
        si_slots=plan_doc["si_slots"],
        manual=plan_doc.get("manual", False),
        backend=plan_doc.get("backend", "fast"),
    )
    seeds = [
        int(s.generate_state(1, dtype=np.uint64)[0])
        for s in np.random.SeedSequence(seed).spawn(plan.episodes)
    ]

    fixed_ctrl = None if name in BASELINES else controllers(directory)[name]
    rows: list[dict[str, Any]] = []
    with FabricationEnv(
        plan.structure,
        plan.settings,
        si_slots=plan.si_slots,
        manual=plan.manual,
        backend=plan.backend,
    ) as env:
        for i, ep_seed in enumerate(seeds):
            ctrl = baseline(name, seed=i) if fixed_ctrl is None else fixed_ctrl
            rows.append(_episode(env, plan, ctrl, ep_seed))
    return name, rows


def _assemble_report(
    directory: Path,
    plan: EvaluationPlan,
    seed: int,
    training: dict[str, Any],
    runs: dict[str, list[dict[str, Any]]],
    agent_description: str,
) -> dict[str, Any]:
    """Assemble an exact `atomfab-evaluation-v1` report matching `evaluate()`."""
    training_clean = json.loads(json.dumps(training, allow_nan=False))
    fingerprint = plan.digest
    # Verify paired starting configurations across all controllers.
    ref_initials = [row["initial"] for row in runs["policy"]]
    for name, rows in runs.items():
        if name == "policy":
            continue
        for i, row in enumerate(rows):
            if row["initial"] != ref_initials[i]:
                raise RuntimeError(f"Controller {name} received a different start on trial {i + 1}")

    with FabricationEnv(
        plan.structure,
        plan.settings,
        si_slots=plan.si_slots,
        manual=plan.manual,
        backend="fast",
    ) as env:
        sites = list(plan.structure.target)
        graph = env.lattice.topology[sites][:, sites]
        groups, labels = connected_components(graph, directed=False)
        target_geometry = dict(
            silicon_count=len(sites),
            adjacent_si_pairs=int(graph.nnz // 2),
            connected_si_groups=int(groups),
            largest_si_group=int(np.bincount(labels).max()),
        )

    try:
        package_version = version("atomfab-gym")
    except PackageNotFoundError:
        package_version = None

    report = dict(
        format="atomfab-evaluation-v1",
        package_version=package_version,
        numpy_version=np.__version__,
        declaration=plan.document(),
        declaration_sha256=fingerprint,
        target_geometry=target_geometry,
        evaluation_seed=seed,
        agent_description=agent_description,
        training=training_clean,
        simulator=(
            "synthetic exchanges with JAX MD relaxation"
            if plan.backend == "hybrid"
            else "fast synthetic site exchanges"
        ),
        timing_model=None,
        exposure_unit="synthetic exposure unit",
        distance_unit="editable graph hop",
        ordinary_rates=asdict(
            FABRICATION_RATES if plan.settings.scenario == "fabrication" else STOCHASTIC
        ),
        sensitive_rates=asdict(SENSITIVE_RATES),
        baseline_policy_seeds=list(range(plan.episodes)),
        runs=runs,
        summaries={name: summarize(rows) for name, rows in runs.items()},
        comparisons={name: _compare(runs["policy"], runs[name]) for name in runs if name != "policy"},
    )
    agents = controllers(directory)
    report["coverage"] = {}
    for key in ("sparse", "shaped"):
        states = [tuple(map(int, row.split(","))) for row in agents[key].q]
        report["coverage"][key] = state_coverage(report["runs"][key], states)
    return report


def default_workers(requested: int | None = None) -> int:
    avail = max(1, os.cpu_count() or 1)
    cap = min(MAX_WORKERS, avail)
    if requested is None:
        return cap
    return max(1, min(MAX_WORKERS, int(requested)))


def run(
    directory: Path,
    plan: EvaluationPlan,
    seed: int,
    training: dict[str, Any],
    *,
    workers: int | None = None,
) -> dict[str, Any]:
    agent_description = "Hybrid-Afterstate-FVI (compact learned afterstate value policy)"
    n_workers = default_workers(workers)
    if n_workers == 1:
        agents = controllers(directory)
        report = evaluate(
            plan,
            agents.pop("policy"),
            seed=seed,
            comparators=agents,
            baselines=BASELINES,
            agent_description=agent_description,
            training=training,
        )
        report["coverage"] = {}
        for key in ("sparse", "shaped"):
            states = [tuple(map(int, row.split(","))) for row in agents[key].q]
            report["coverage"][key] = state_coverage(report["runs"][key], states)
        return report

    plan_doc = plan.document()
    tasks = [(str(directory), plan_doc, seed, name) for name in CONTROLLER_ORDER]
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(min(n_workers, len(tasks))) as pool:
        results = pool.map(_eval_controller_worker, tasks)
    runs_by_name = dict(results)
    ordered_runs = {name: runs_by_name[name] for name in CONTROLLER_ORDER}
    return _assemble_report(directory, plan, seed, training, ordered_runs, agent_description)


def build_training_metadata(directory: Path, control_counts: dict[str, int]) -> dict[str, Any]:
    fvi = HybridAfterstatePolicy.load(_ckpt_path(directory, "hybrid_afterstate_fvi.json"))
    pi = HybridAfterstatePolicy.load(_ckpt_path(directory, "hybrid_afterstate_pi.json"))
    fqi = HybridModelFreeFQIPolicy.load(_ckpt_path(directory, "hybrid_mf_double_fqi.json"))
    v0 = HybridAfterstatePolicy.load(_ckpt_path(directory, "untrained_v0_ablation.json"))
    with np.load(directory / "mf_edge_ppo.npz", allow_pickle=False) as weights:
        ppo_meta = json.loads(str(weights["metadata_json"]))
    return dict(
        backend="hybrid",
        objective=dict(completion=1.0, damage=-LAM_DMG, exposure=-LAM_EXP, action=-LAM_ACT),
        policy=fvi.metadata,
        afterstate_pi=pi.metadata,
        double_fqi=fqi.metadata,
        v0_ablation=v0.metadata,
        mf_edge_ppo=ppo_meta,
        joint_dp=dict(training_steps=0, damage_penalty=LAM_DMG),
        controls=dict(
            seed=SEED,
            steps_per_fit=STEPS,
            relaxed_swaps=control_counts,
            rewards=dict(exposure="shaped", sparse="sparse", shaped="shaped"),
            q_learning=dict(alpha=0.2, gamma=0.95, epsilon=0.25),
        ),
    )


def build(
    directory: Path,
    *,
    fit_starter_controls: bool = True,
    control_counts: dict[str, int] | None = None,
    workers: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Build target.json, training.json, and all three official hybrid evaluation reports."""
    directory = Path(directory)
    if fit_starter_controls:
        counts = fit_controls(directory)
    else:
        counts = dict(control_counts or {"sparse": 887, "shaped": 1024, "exposure": 1192})

    training = build_training_metadata(directory, counts)
    (directory / "training.json").write_text(json.dumps(training, indent=2) + "\n", encoding="utf-8")
    TARGET.save(directory / "target.json")

    reports: dict[str, dict[str, Any]] = {}
    for study, (seed, trials) in STUDIES.items():
        folder = directory if study == "demo" else directory / study
        folder.mkdir(parents=True, exist_ok=True)
        plan = EvaluationPlan(TARGET, BUDGET, episodes=trials, backend="hybrid")
        plan.save(folder / "evaluation-plan.json")
        report = run(directory, plan, seed, training, workers=workers)
        export_report(report, folder)
        reports[study] = report
        print(
            study,
            seed,
            trials,
            "policy=",
            sum(r["metrics"]["exact_completion"] for r in report["runs"]["policy"]),
            "/",
            trials,
            "coverage=",
            report["coverage"],
            flush=True,
        )
    return reports


def verify(
    directory: Path = HERE,
    *,
    workers: int | None = None,
    studies: tuple[str, ...] | None = None,
) -> int:
    directory = Path(directory)
    training = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    selected = studies if studies is not None else tuple(STUDIES.keys())
    n_workers = default_workers(workers)
    count = 0

    for study in selected:
        seed, trials = STUDIES[study]
        folder = directory if study == "demo" else directory / study
        saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        plan = EvaluationPlan.load(folder / "evaluation-plan.json")
        if plan != EvaluationPlan(TARGET, BUDGET, episodes=trials, backend="hybrid"):
            raise ValueError(f"Unexpected task in {study}")
        replay = run(directory, plan, seed, training, workers=n_workers)
        for key in ("evaluation_seed", "declaration_sha256", "training", "coverage"):
            if saved[key] != replay[key]:
                raise ValueError(f"Mismatch in {study} {key}")
        if list(replay["runs"].keys()) != list(saved["runs"].keys()):
            raise ValueError(f"Controller list changed in {study}")
        for name, rows in replay["runs"].items():
            for i, (actual, expected) in enumerate(zip(rows, saved["runs"][name], strict=True)):
                for row in (actual, expected):
                    for field in ("simulator_s", "episode_s", "inference_s"):
                        row["metrics"].pop(field, None)
                if actual != expected or not actual["metrics"]["valid"]:
                    raise ValueError(f"Mismatch or invalid trial in {study} {name} {i + 1}")
                count += 1
            comp = sum(row["metrics"]["exact_completion"] for row in rows)
            dmg = sum(row["metrics"]["damage_events"] > 0 for row in rows)
            print(f"{study:6s} {name:14s} {comp:3d}/{trials:<3d} complete  {dmg:2d} dmg", flush=True)

    print(
        f"Verified {count} hybrid trajectories including frames and non-timing metrics "
        f"(workers={n_workers})",
        flush=True,
    )
    return count


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify AtomFab 3.18 hybrid submission trajectories.")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"CPU worker processes (1..{MAX_WORKERS}, default: min({MAX_WORKERS}, cpu_count)).",
    )
    parser.add_argument(
        "--study",
        choices=tuple(STUDIES.keys()),
        default=None,
        help="Optional single study to verify (default: all three studies).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    verify(HERE, workers=args.workers, studies=(args.study,) if args.study else None)
