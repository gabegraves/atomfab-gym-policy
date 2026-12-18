"""Evaluate the damage-penalty Pareto frontier of ExactJointDPController on the paired hybrid AtomFab draws.

Holds the task, starting configurations, hybrid JAX MD backend, exposure cost (0.004),
and shot cost (0.002) fixed while varying only the damage penalty lambda_dmg.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate

from exact_joint_dp import ExactJointDPController
from fabrication_policy import BUDGET, STUDIES, TARGET

# Keep the penalty comparison on the original two draws. The third is a
# fresh check of the chosen setting and does not enter this sweep.
SWEEP = {name: STUDIES[name] for name in ("demo", "repeat")}
LAMBDA_GRID = (0.20, 0.50, 0.85, 1.40, 2.50)
OUT_PATH = Path(__file__).resolve().parent / "pareto_sweep.json"


def summarize(rows: list[dict]) -> dict[str, float | int]:
    n = len(rows)
    return {
        "trials": n,
        "built": sum(int(r["metrics"]["exact_completion"]) for r in rows),
        "damage": sum(int(r["metrics"]["damage_events"] > 0) for r in rows),
        "accuracy_pct": round(sum(r["metrics"]["accuracy_pct"] for r in rows) / n, 2),
        "mean_exposure": round(sum(r["metrics"]["exposure"] for r in rows) / n, 2),
        "mean_shots": round(sum(r["metrics"]["actions"] for r in rows) / n, 2),
        "valid": sum(int(r["metrics"]["valid"]) for r in rows),
    }


def _eval_one(task: tuple[str, int, int, float]) -> tuple[str, float, dict[str, float | int]]:
    study, seed, trials, lam = task
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    plan = EvaluationPlan(TARGET, BUDGET, episodes=trials, backend="hybrid")
    ctrl = ExactJointDPController(dmg_pen=lam)
    report = evaluate(
        plan,
        ctrl,
        seed=seed,
        comparators={},
        baselines=(),
        agent_description=f"ExactJointDP(dmg_pen={lam:.2f})",
    )
    rows = next(iter(report["runs"].values()))
    stats = summarize(rows)
    stats["dmg_pen"] = lam
    return study, lam, stats


def main() -> None:
    results: dict[str, dict] = {
        "backend": "hybrid",
        "target": TARGET.name,
        "lam_exp": 0.004,
        "lam_act": 0.002,
        "lambda_grid": list(LAMBDA_GRID),
        "studies": {},
    }
    tasks = [
        (study, seed, trials, lam)
        for study, (seed, trials) in SWEEP.items()
        for lam in LAMBDA_GRID
    ]
    by_study: dict[str, dict[float, dict[str, float | int]]] = {s: {} for s in SWEEP}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for study, lam, stats in pool.map(_eval_one, tasks):
            by_study[study][lam] = stats
            trials = SWEEP[study][1]
            print(
                f"{study:6s} lam={lam:.2f} | built={stats['built']:2d}/{trials} "
                f"damage={stats['damage']:2d}/{trials} acc={stats['accuracy_pct']:5.2f}% "
                f"exp={stats['mean_exposure']:6.3f} shots={stats['mean_shots']:.3f}",
                flush=True,
            )

    for study, (seed, trials) in SWEEP.items():
        results["studies"][study] = {
            "seed": seed,
            "trials": trials,
            "points": [by_study[study][lam] for lam in LAMBDA_GRID],
        }

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
