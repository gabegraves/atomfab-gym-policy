"""Build self-contained `fabrication.zip` and single-source-of-truth `results.json`.

Generates all three official hybrid evaluation reports (`demo` 128, `repeat` 64,
`unseen` 128; 320 paired trials × 13 controllers = 4,160 trajectories), writes
`results.json` directly from the recorded trajectories, packs `fabrication.zip`,
and verifies zero private paths/metadata inside the archive.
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
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atomfab_gym import FabricationEnv
from fabrication_policy import (
    BUDGET,
    CONTROLLER_LABELS,
    CONTROLLER_ORDER,
    LAM_ACT,
    LAM_DMG,
    LAM_EXP,
    STUDIES,
    TARGET,
    build,
    default_workers,
)
from hybrid_policies import StaticGraphCache, _batch_matching_dist

ARCHIVE_FILES = (
    "LICENSE",
    "fabrication_policy.py",
    "hybrid_policies.py",
    "edge_policy.py",
    "exact_joint_dp.py",
    "mf_edge_ppo.npz",
)

CHECKPOINT_FILES = (
    "hybrid_afterstate_fvi.json",
    "hybrid_afterstate_pi.json",
    "hybrid_mf_double_fqi.json",
    "untrained_v0_ablation.json",
    "train_summary.json",
    "train_starts.json",
)

STARTER_CONTROL_FILES = (
    "exposure-agent.json",
    "sparse-agent.json",
    "shaped-agent.json",
)

TRAIN_STARTS_KEY = {
    "policy": "afterstate_fvi",
    "afterstate_pi": "afterstate_pi",
    "double_fqi": "mf_double_fqi",
}


def _compute_static_hops() -> np.ndarray:
    with FabricationEnv(TARGET, BUDGET, backend="fast") as env:
        obs, _ = env.reset(seed=0)
    gcache = StaticGraphCache()
    sens = obs["site_rates"][:, 0, 2] > 0.05
    targets = tuple(int(t) for t in np.flatnonzero(obs["target_si"][0]))
    st = gcache.get(obs["neighbors"], obs["protected"], targets, sens)
    return st["hops"]


def _summarize_controller_rows(
    ctrl_name: str,
    rows: list[dict[str, Any]],
    hops: np.ndarray,
    train_starts: set[tuple[int, ...]] | None,
) -> dict[str, Any]:
    n = len(rows)
    comp = sum(int(r["metrics"]["exact_completion"]) for r in rows)
    dmg = sum(int(r["metrics"]["damage_events"] > 0) for r in rows)
    valid = sum(int(r["metrics"]["valid"]) for r in rows)
    acc = float(np.mean([r["metrics"]["accuracy_pct"] for r in rows]))
    exp = float(np.mean([r["metrics"]["exposure"] for r in rows]))
    act_m = float(np.mean([r["metrics"]["actions"] for r in rows]))
    j_vals = [
        float(r["metrics"]["exact_completion"])
        - LAM_DMG * float(r["metrics"]["damage_events"] > 0)
        - LAM_EXP * float(r["metrics"]["exposure"])
        - LAM_ACT * float(r["metrics"]["actions"])
        for r in rows
    ]
    mean_j = float(np.mean(j_vals))

    lvls = [0, 0, 0]
    dead_lvls = [0, 0, 0]
    s0_lvls = [0, 0, 0]
    s1_lvls = [0, 0, 0]
    s2_lvls = [0, 0, 0]
    reversals = 0
    unstable = 0

    for r in rows:
        frames = r["frames"]
        last_move = None
        for idx in range(1, len(frames)):
            prev_f = frames[idx - 1]
            cur_f = frames[idx]
            if cur_f.get("event") == "unstable":
                unstable += 1
            dose = cur_f.get("requested_exposure")
            if dose is None:
                continue
            dose_idx = int(dose) - 1
            lvls[dose_idx] += 1
            a_rem = int(prev_f["remaining_actions"])
            sites = np.asarray(prev_f["sites_by_slot"], dtype=np.int32)
            D = int(round(float(_batch_matching_dist(hops, sites[None, :])[0])))
            if D > a_rem:
                dead_lvls[dose_idx] += 1
            elif a_rem - D == 0:
                s0_lvls[dose_idx] += 1
            elif a_rem - D == 1:
                s1_lvls[dose_idx] += 1
            else:
                s2_lvls[dose_idx] += 1

            sl = cur_f.get("slot")
            u = cur_f.get("origin")
            dst = cur_f.get("requested_site")
            if sl is not None and u is not None and dst is not None:
                if last_move == (int(sl), int(dst), int(u)):
                    reversals += 1
                last_move = (int(sl), int(u), int(dst))

    summary = {
        "label": CONTROLLER_LABELS[ctrl_name],
        "complete": comp,
        "damage": dmg,
        "valid": valid,
        "unstable": unstable,
        "accuracy": acc,
        "exposure": exp,
        "actions": act_m,
        "mean_J": round(mean_j, 6),
        "lvls": lvls,
        "dead_lvls": dead_lvls,
        "s0_lvls": s0_lvls,
        "s1_lvls": s1_lvls,
        "s2_lvls": s2_lvls,
        "reversals": reversals,
    }
    # Only the three new fits have recorded training starts.
    if train_starts is None:
        return summary
    starts = [tuple(sorted(int(x) for x in r["initial"])) for r in rows]
    novel_idx = [i for i, s in enumerate(starts) if s not in train_starts]
    overlap_n = n - len(novel_idx)
    novel_comp = sum(int(rows[i]["metrics"]["exact_completion"]) for i in novel_idx)
    novel_dmg = sum(int(rows[i]["metrics"]["damage_events"] > 0) for i in novel_idx)
    novel_j = float(np.mean([j_vals[i] for i in novel_idx])) if novel_idx else None

    summary.update({
        "train_overlap_episodes": overlap_n,
        "novel_episodes": len(novel_idx),
        "novel_complete": novel_comp,
        "novel_damage": novel_dmg,
        "novel_mean_J": round(novel_j, 6) if novel_j is not None else None,
    })
    return summary


def build_results_json(
    reports: dict[str, dict[str, Any]],
    train_starts_raw: dict[str, list[list[int]]],
) -> dict[str, Any]:
    hops = _compute_static_hops()
    ts_map = {
        ctrl: {tuple(x) for x in train_starts_raw[key]}
        for ctrl, key in TRAIN_STARTS_KEY.items()
        if key in train_starts_raw
    }

    studies_list = []
    pooled_rows: dict[str, list[dict[str, Any]]] = {c: [] for c in CONTROLLER_ORDER}

    for study, (seed, episodes) in STUDIES.items():
        rep = reports[study]
        ref_rows = rep["runs"]["policy"]
        distinct_starts = len({tuple(sorted(int(x) for x in r["initial"])) for r in ref_rows})
        metrics_map = {}
        for ctrl in CONTROLLER_ORDER:
            rows = rep["runs"][ctrl]
            pooled_rows[ctrl].extend(rows)
            metrics_map[ctrl] = _summarize_controller_rows(
                ctrl, rows, hops, ts_map.get(ctrl)
            )
        studies_list.append(
            {
                "study": study,
                "seed": seed,
                "episodes": episodes,
                "distinct_starts": distinct_starts,
                "metrics": metrics_map,
            }
        )

    pooled_metrics = {
        ctrl: _summarize_controller_rows(ctrl, pooled_rows[ctrl], hops, ts_map.get(ctrl))
        for ctrl in CONTROLLER_ORDER
    }
    pooled_distinct = len(
        {tuple(sorted(int(x) for x in r["initial"])) for r in pooled_rows["policy"]}
    )

    return {
        "schema_version": "2.0",
        "backend": "hybrid",
        "primary_policy": "policy",
        "primary_policy_name": CONTROLLER_LABELS["policy"],
        "objective": {
            "completion": 1.0,
            "damage": -LAM_DMG,
            "exposure": -LAM_EXP,
            "action": -LAM_ACT,
        },
        "studies": studies_list,
        "pooled_320": {
            "episodes": sum(ep for _, ep in STUDIES.values()),
            "distinct_starts": pooled_distinct,
            "studies": list(STUDIES.keys()),
            "metrics": pooled_metrics,
        },
    }


def _scan_for_private_strings(zip_path: Path) -> None:
    forbidden = tuple(
        "/" + seg + "/" for seg in ("home", "users", "root", "mnt")
    ) + ("c:" + "\\" + "users" + "\\",)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.filename.endswith(".npz"):
                continue
            data = zf.read(info.filename).decode("utf-8", errors="ignore")
            lower = data.lower()
            for token in forbidden:
                if token in lower:
                    raise ValueError(f"Private path token {token!r} found inside {zip_path}:{info.filename}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Package fabrication.zip and regenerate results.json.")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument(
        "--refit-controls",
        action="store_true",
        help="Refit starter controls (sparse/shaped/exposure) instead of reusing archived JSONs.",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    n_workers = default_workers(args.workers)
    print(f"Building fabrication.zip and results.json with workers={n_workers}...", flush=True)

    with tempfile.TemporaryDirectory(prefix="atomfab_stage_") as tmp:
        stage = Path(tmp)
        for fname in ARCHIVE_FILES:
            shutil.copy2(REPO_ROOT / fname, stage / fname)
        (stage / "checkpoints").mkdir()
        for fname in CHECKPOINT_FILES:
            shutil.copy2(REPO_ROOT / "checkpoints" / fname, stage / "checkpoints" / fname)

        control_counts = None
        fit_controls_flag = args.refit_controls
        existing_zip = REPO_ROOT / "fabrication.zip"
        if not fit_controls_flag and existing_zip.exists():
            with zipfile.ZipFile(existing_zip, "r") as zf:
                names = set(zf.namelist())
                if all(f in names for f in STARTER_CONTROL_FILES):
                    for f in STARTER_CONTROL_FILES:
                        (stage / f).write_bytes(zf.read(f))
                    if "training.json" in names:
                        old_tr = json.loads(zf.read("training.json").decode("utf-8"))
                        control_counts = old_tr.get("controls", {}).get("relaxed_swaps")
                else:
                    fit_controls_flag = True
        else:
            fit_controls_flag = True

        reports = build(
            stage,
            fit_starter_controls=fit_controls_flag,
            control_counts=control_counts,
            workers=n_workers,
        )

        # Write results.json directly from the built official hybrid reports.
        train_starts_raw = json.loads((stage / "checkpoints" / "train_starts.json").read_text(encoding="utf-8"))
        results_obj = build_results_json(reports, train_starts_raw)
        results_text = json.dumps(results_obj, indent=2) + "\n"
        if ("/" + "home" + "/") in results_text or ("/" + "users" + "/") in results_text.lower():
            raise ValueError("Private path detected in results.json")
        (REPO_ROOT / "results.json").write_text(results_text, encoding="utf-8")

        # Pack self-contained fabrication.zip deterministically (excluding __pycache__).
        tmp_zip = REPO_ROOT / "fabrication.zip.tmp"
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for path in sorted(stage.rglob("*")):
                if path.is_dir() or "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                rel = path.relative_to(stage).as_posix()
                zf.write(path, arcname=rel)

        _scan_for_private_strings(tmp_zip)
        tmp_zip.replace(REPO_ROOT / "fabrication.zip")

    elapsed = time.perf_counter() - t0
    size_mb = (REPO_ROOT / "fabrication.zip").stat().st_size / (1024 * 1024)
    print(f"Wrote fabrication.zip ({size_mb:.2f} MiB) and results.json in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
