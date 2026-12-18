"""Portable CPU hybrid RL training driver for AtomFab Gym 3.18.

Strictly complies with `atomfab-gym/hackathon/README.md`:
  - Every training interaction calls `env.reset()` and `env.step()` on
    `FabricationEnv(..., backend="hybrid")` (with 1 fs Tersoff JAX-MD checks).
  - Exposes `train_agent(env, ...)` for direct single-environment training
    on any supplied hybrid `FabricationEnv`.
  - Full refit uses 32 fixed logical shards (`64` episodes/shard per afterstate
    iteration; `320` episodes/shard per MF-DoubleFQI round) with identical seed
    streams and deterministic shard-order aggregation regardless of the CPU pool
    size (`--workers <= 16`, `JAX_PLATFORMS=cpu`, single-threaded BLAS/XLA).
  - Training uses disjoint seed bases (`710_000..760_000`) separate from the
    evaluation draws (`demo` 845319, `repeat` 3182026, and fresh post-selection
    draw `unseen` 20261218).
"""
from __future__ import annotations

import os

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
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atomfab_gym import FabricationEnv
from atomfab_gym.environments.actions import silicon_sites
from fabrication_policy import (
    BUDGET,
    LAM_DMG,
    MAX_WORKERS,
    TARGET,
    _fit_double_fqi_tables,
    _snapshot_ctx,
    hybrid_objective_reward,
    train_agent,
)
from hybrid_policies import (
    HybridAfterstatePolicy,
    HybridModelFreeFQIPolicy,
    StaticGraphCache,
    compact_mf_key,
    compute_move_context,
)

NUM_SHARDS = 32
AFTERSTATE_EPS_PER_SHARD = 64
FQI_EPS_PER_SHARD = 320
FVI_MAX_SAMPLES_PER_SHARD = 40
FVI_MAX_SAMPLES_TOTAL = 400


def _init_worker_env() -> None:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def _worker_afterstate_rollouts(args: tuple) -> dict[str, Any]:
    wid, n_eps, seed_base, mode, V_list, eps_explore, collect_fvi, lam_dmg = args
    _init_worker_env()

    env = FabricationEnv(TARGET, BUDGET, backend="hybrid")
    gcache = StaticGraphCache()
    rng = np.random.default_rng(seed_base + wid * 10007)
    A = int(BUDGET.actions)
    pi = HybridAfterstatePolicy(np.asarray(V_list, dtype=np.float64), lam_dmg=lam_dmg) if V_list is not None else None

    sums = np.zeros((A + 1, A + 1, 2), dtype=np.float64)
    cnts = np.zeros((A + 1, A + 1, 2), dtype=np.int64)
    fvi_samples: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)

    hybrid_steps = relaxed_swaps = unstable_count = comp_count = dmg_count = 0
    starts_seen: set[tuple[int, ...]] = set()

    for i in range(n_eps):
        ep_seed = int(seed_base + wid * 100_000 + i)
        obs, _ = env.reset(seed=ep_seed)
        starts_seen.add(tuple(sorted(int(x) for x in silicon_sites(obs))))
        traj = []
        done = False
        while not done:
            ctx = compute_move_context(obs, gcache)
            a, D, b = ctx["a_rem"], ctx["D_now"], ctx["b_now"]
            if collect_fvi and 0 < D <= a and len(fvi_samples[(a, D, b)]) < FVI_MAX_SAMPLES_PER_SHARD:
                fvi_samples[(a, D, b)].append(_snapshot_ctx(ctx))
            legal = ctx["legal_actions"]
            if mode == "explore_init":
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
            elif rng.random() < eps_explore:
                e_i = int(rng.integers(len(legal)))
            else:
                assert pi is not None
                e_i = int(np.argmax(np.round(pi.q_values(ctx), 12)))

            obs, _, term, trunc, info = env.step(int(legal[e_i]))
            hybrid_steps += 1
            relaxed_swaps += int(info.get("relaxation_fs", 0.0) > 0.0)
            unstable_count += int(info["event"] == "unstable")
            done = bool(term or trunc)
            traj.append((a, D, b, hybrid_objective_reward(info, lam_dmg=lam_dmg)))
        comp_count += int(info["success"])
        dmg_count += int(info["event"] in ("damage", "unstable"))
        G = 0.0
        for a, D, b, r in reversed(traj):
            G += r
            if 0 < D <= a:
                sums[a, D, b] += G
                cnts[a, D, b] += 1

    env.close()
    return {
        "sums": sums,
        "cnts": cnts,
        "fvi_samples": dict(fvi_samples),
        "hybrid_steps": hybrid_steps,
        "relaxed_swaps": relaxed_swaps,
        "unstable_count": unstable_count,
        "comp_count": comp_count,
        "dmg_count": dmg_count,
        "n_eps": n_eps,
        "starts_seen": starts_seen,
    }


def _worker_mf_fqi_rollouts(args: tuple) -> dict[str, Any]:
    wid, n_eps, seed_base, Q_dict, Qc_dict, eps_explore, lam_dmg = args
    _init_worker_env()

    env = FabricationEnv(TARGET, BUDGET, backend="hybrid")
    gcache = StaticGraphCache()
    rng = np.random.default_rng(seed_base + wid * 10009)
    pol = HybridModelFreeFQIPolicy(Q_dict, Qc_dict) if Q_dict is not None else None

    transitions = []
    hybrid_steps = relaxed_swaps = unstable_count = 0
    starts_seen: set[tuple[int, ...]] = set()

    for i in range(n_eps):
        ep_id = wid * n_eps + i
        ep_seed = int(seed_base + wid * 100_000 + i)
        obs, _ = env.reset(seed=ep_seed)
        starts_seen.add(tuple(sorted(int(x) for x in silicon_sites(obs))))
        ctx = compute_move_context(obs, gcache)
        done = False
        while not done:
            a, D = ctx["a_rem"], ctx["D_now"]
            legal = ctx["legal_actions"]
            if pol is None:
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
            elif rng.random() < eps_explore:
                if D <= a and rng.random() < 0.7:
                    imp = [k for k in range(len(legal)) if ctx["D_sp"][ctx["e_sp"][k]] < D]
                    e_i = int(imp[int(rng.integers(len(imp)))]) if imp else int(rng.integers(len(legal)))
                else:
                    e_i = int(rng.integers(len(legal)))
            else:
                best_q = -1e18
                e_i = 0
                for k in range(len(legal)):
                    q = pol.q_val(compact_mf_key(ctx, k))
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
            transitions.append((a, key, r, done, next_keys, ep_id))
            ctx = nctx

    env.close()
    return {
        "transitions": transitions,
        "hybrid_steps": hybrid_steps,
        "relaxed_swaps": relaxed_swaps,
        "unstable_count": unstable_count,
        "n_eps": n_eps,
        "starts_seen": starts_seen,
    }


def run_parallel_suite(
    out_dir: Path,
    *,
    workers: int = 16,
    num_shards: int = NUM_SHARDS,
    afterstate_eps_per_shard: int = AFTERSTATE_EPS_PER_SHARD,
    fqi_eps_per_shard: int = FQI_EPS_PER_SHARD,
    lam_dmg: float = LAM_DMG,
) -> dict[str, Any]:
    """Reproduce V=0, Afterstate-FVI, Afterstate-PI, and MF-DoubleFQI with fixed logical shards.

    Decouples the logical shard count (`num_shards=32` by default) from the CPU worker
    pool size (`workers <= 16`) so identical seed streams and aggregation order reproduce
    the bundled checkpoints regardless of worker count.
    """
    t_all = time.perf_counter()
    n_workers = max(1, min(MAX_WORKERS, workers, os.cpu_count() or 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    A = int(BUDGET.actions)
    summary: dict[str, Any] = {
        "n_workers": n_workers,
        "num_shards": num_shards,
        "lam_dmg": lam_dmg,
        "models": {},
    }

    # 0. Untrained V=0 ablation
    V_zero = np.zeros((A + 1, A + 1, 2), dtype=np.float64)
    V_zero[:, 0, :] = 1.0
    pol_v0 = HybridAfterstatePolicy(
        V_zero, lam_dmg=lam_dmg, metadata={"algorithm": "untrained_V0_ablation", "hybrid_steps": 0}
    )
    pol_v0.save(out_dir / "untrained_v0_ablation.json")
    summary["models"]["untrained_v0_ablation"] = {"checkpoint": "untrained_v0_ablation.json", "hybrid_steps": 0}

    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(n_workers) as pool:
        # 1. Hybrid-Afterstate-PI + Hybrid-Afterstate-FVI (32 fixed shards x 64 eps/iter)
        t1 = time.perf_counter()
        V_pi = np.zeros((A + 1, A + 1, 2), dtype=np.float64)
        V_pi[:, 0, :] = 1.0
        tot_steps_pi = tot_swaps_pi = tot_unst_pi = 0
        pi_starts: set[tuple[int, ...]] = set()
        fvi_pool: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
        fvi_steps = fvi_swaps = fvi_unst = 0
        fvi_starts: set[tuple[int, ...]] = set()

        schedule = [
            ("explore_init", 0.0, afterstate_eps_per_shard, 710_000, True),
            ("policy", 0.12, afterstate_eps_per_shard, 720_000, False),
            ("policy", 0.05, afterstate_eps_per_shard, 730_000, False),
            ("policy", 0.02, afterstate_eps_per_shard, 740_000, False),
        ]
        for it_idx, (mode, eps_ex, ep_shard, sbase, grab_fvi) in enumerate(schedule):
            v_arg = None if mode == "explore_init" else V_pi.tolist()
            # Deterministic shard order 0..num_shards-1 independent of n_workers
            res = pool.map(
                _worker_afterstate_rollouts,
                [(shard_id, ep_shard, sbase, mode, v_arg, eps_ex, grab_fvi, lam_dmg) for shard_id in range(num_shards)],
            )
            sums = sum(r["sums"] for r in res)
            cnts = sum(r["cnts"] for r in res)
            st_it = sum(r["hybrid_steps"] for r in res)
            sw_it = sum(r["relaxed_swaps"] for r in res)
            un_it = sum(r["unstable_count"] for r in res)
            for r in res:
                pi_starts.update(r["starts_seen"])
            tot_steps_pi += st_it
            tot_swaps_pi += sw_it
            tot_unst_pi += un_it
            if grab_fvi:
                fvi_steps, fvi_swaps, fvi_unst = st_it, sw_it, un_it
                fvi_starts = set(pi_starts)
                for r in res:
                    for k, lst in r["fvi_samples"].items():
                        fvi_pool[k].extend(lst)

            V_new = np.zeros((A + 1, A + 1, 2), dtype=np.float64)
            V_new[:, 0, :] = 1.0
            for a in range(1, A + 1):
                for D in range(1, a + 1):
                    for b in (0, 1):
                        if cnts[a, D, b] > 0:
                            V_new[a, D, b] = sums[a, D, b] / cnts[a, D, b]
                        elif it_idx > 0:
                            V_new[a, D, b] = V_pi[a, D, b]
                    if cnts[a, D, 1] == 0:
                        V_new[a, D, 1] = V_new[a, D, 0]
            alpha = 1.0 if it_idx == 0 else 0.7
            V_pi = (1.0 - alpha) * V_pi + alpha * V_new
            V_pi[:, 0, :] = 1.0

        wall_pi = time.perf_counter() - t1
        pol_pi = HybridAfterstatePolicy(
            V_pi,
            lam_dmg=lam_dmg,
            metadata={
                "algorithm": "Hybrid-Afterstate-PI (empirical hybrid Monte-Carlo policy iteration)",
                "backend": "hybrid",
                "episodes": int(num_shards * afterstate_eps_per_shard * len(schedule)),
                "hybrid_steps": tot_steps_pi,
                "relaxed_swaps": tot_swaps_pi,
                "unstable_count": tot_unst_pi,
                "distinct_train_starts": len(pi_starts),
                "wall_seconds": round(wall_pi, 2),
                "train_seed_bases": [x[3] for x in schedule],
            },
        )
        pol_pi.save(out_dir / "hybrid_afterstate_pi.json")
        summary["models"]["hybrid_afterstate_pi"] = {
            "checkpoint": "hybrid_afterstate_pi.json",
            "metadata": pol_pi.metadata,
        }

        # Fit Hybrid-Afterstate-FVI from iter-0 hybrid visited states
        t_fvi = time.perf_counter()
        V_fvi = np.zeros((A + 1, A + 1, 2), dtype=np.float64)
        V_fvi[:, 0, :] = 1.0
        pol_fvi = HybridAfterstatePolicy(V_fvi, lam_dmg=lam_dmg)
        for a in range(1, A + 1):
            for D in range(1, a + 1):
                for b in (0, 1):
                    samples = fvi_pool.get((a, D, b), [])[:FVI_MAX_SAMPLES_TOTAL]
                    if samples:
                        V_fvi[a, D, b] = float(np.mean([float(np.max(pol_fvi.q_values(c))) for c in samples]))
                if not fvi_pool.get((a, D, 1)):
                    V_fvi[a, D, 1] = V_fvi[a, D, 0]
        pol_fvi = HybridAfterstatePolicy(
            V_fvi,
            lam_dmg=lam_dmg,
            metadata={
                "algorithm": "Hybrid-Afterstate-FVI (fitted value iteration over hybrid-visited states)",
                "backend": "hybrid",
                "episodes": int(num_shards * afterstate_eps_per_shard),
                "hybrid_steps": fvi_steps,
                "relaxed_swaps": fvi_swaps,
                "unstable_count": fvi_unst,
                "distinct_train_starts": len(fvi_starts),
                "fit_seconds": round(time.perf_counter() - t_fvi, 2),
                "train_seed_base": 710_000,
            },
        )
        pol_fvi.save(out_dir / "hybrid_afterstate_fvi.json")
        summary["models"]["hybrid_afterstate_fvi"] = {
            "checkpoint": "hybrid_afterstate_fvi.json",
            "metadata": pol_fvi.metadata,
        }

        # 2. Hybrid-MF-DoubleFQI (32 fixed shards x 320 eps/round x 2 rounds)
        t2 = time.perf_counter()
        all_transitions = []
        tot_steps_mf = tot_swaps_mf = tot_unst_mf = 0
        mf_starts: set[tuple[int, ...]] = set()
        Q_cur = Qc_cur = None
        for rd, (sbase, eps_ex) in enumerate(((750_000, 1.0), (760_000, 0.25))):
            res_rd = pool.map(
                _worker_mf_fqi_rollouts,
                [(shard_id, fqi_eps_per_shard, sbase, Q_cur, Qc_cur, eps_ex, lam_dmg) for shard_id in range(num_shards)],
            )
            rd_trans = []
            for r in res_rd:
                rd_trans.extend(r["transitions"])
                tot_steps_mf += r["hybrid_steps"]
                tot_swaps_mf += r["relaxed_swaps"]
                tot_unst_mf += r["unstable_count"]
                mf_starts.update(r["starts_seen"])
            if rd == 0:
                all_transitions = rd_trans
            else:
                all_transitions = all_transitions + [
                    (a, k, r, d, nk, ep + 100_000) for (a, k, r, d, nk, ep) in rd_trans
                ]
            Q_cur, Qc_cur = _fit_double_fqi_tables(all_transitions, A=A, shrink_m=8.0)

        wall_mf = time.perf_counter() - t2
        assert Q_cur is not None and Qc_cur is not None
        pol_mf = HybridModelFreeFQIPolicy(
            Q_cur,
            Qc_cur,
            metadata={
                "algorithm": "Hybrid-MF-DoubleFQI (model-free cross-fitted double backward FQI)",
                "backend": "hybrid",
                "episodes": int(num_shards * fqi_eps_per_shard * 2),
                "hybrid_steps": tot_steps_mf,
                "relaxed_swaps": tot_swaps_mf,
                "unstable_count": tot_unst_mf,
                "distinct_train_starts": len(mf_starts),
                "q_keys": len(Q_cur),
                "wall_seconds": round(wall_mf, 2),
                "train_seed_bases": [750_000, 760_000],
            },
        )
        pol_mf.save(out_dir / "hybrid_mf_double_fqi.json")
        summary["models"]["hybrid_mf_double_fqi"] = {
            "checkpoint": "hybrid_mf_double_fqi.json",
            "metadata": pol_mf.metadata,
        }

    (out_dir / "train_starts.json").write_text(
        json.dumps(
            {
                "afterstate_pi": sorted(list(x) for x in pi_starts),
                "afterstate_fvi": sorted(list(x) for x in fvi_starts),
                "mf_double_fqi": sorted(list(x) for x in mf_starts),
            }
        ),
        encoding="utf-8",
    )
    summary["total_wall_seconds"] = round(time.perf_counter() - t_all, 2)
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Portable CPU hybrid RL trainer for AtomFab Gym 3.18.")
    parser.add_argument("--out-dir", type=Path, default=Path("training_runs/hybrid_rl"))
    parser.add_argument("--workers", type=int, default=min(MAX_WORKERS, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="Fast single-env `train_agent(env)` smoke run.")
    parser.add_argument("--method", choices=("fvi", "pi", "double_fqi", "all"), default="all")
    parser.add_argument("--episodes", type=int, default=64, help="Episodes for single-env mode.")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        with FabricationEnv(TARGET, BUDGET, backend="hybrid") as env:
            pol_fvi = train_agent(env, seed=args.seed, learner="fvi", episodes=8)
            pol_pi = train_agent(env, seed=args.seed + 1, learner="pi", episodes=8)
            pol_fqi = train_agent(env, seed=args.seed + 2, learner="double_fqi", episodes=8)
        pol_fvi.save(args.out_dir / "hybrid_afterstate_fvi.json")
        pol_pi.save(args.out_dir / "hybrid_afterstate_pi.json")
        pol_fqi.save(args.out_dir / "hybrid_mf_double_fqi.json")
        print(
            "Smoke OK:",
            "FVI steps=", pol_fvi.metadata["hybrid_steps"],
            "PI steps=", pol_pi.metadata["hybrid_steps"],
            "DoubleFQI steps=", pol_fqi.metadata["hybrid_steps"],
            flush=True,
        )
        return

    if args.method != "all":
        with FabricationEnv(TARGET, BUDGET, backend="hybrid") as env:
            pol = train_agent(env, seed=args.seed, learner=args.method, episodes=args.episodes)
        out_path = args.out_dir / f"hybrid_{args.method}.json"
        pol.save(out_path)
        print(f"Saved {out_path} ({pol.metadata})", flush=True)
        return

    summary = run_parallel_suite(args.out_dir, workers=args.workers)
    print(f"Completed parallel hybrid RL suite in {summary['total_wall_seconds']:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
