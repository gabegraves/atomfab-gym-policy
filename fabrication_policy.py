"""Train starter controls or replay the public AtomFab trials on a CPU."""

import json
from pathlib import Path

import numpy as np
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign
from atomfab_gym.agents.reference import ExposureAgent
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.evaluation.policy import EvaluationPlan, evaluate, export_report, state_coverage

from edge_policy import PureNumpyEdgePolicy
from exact_joint_dp import ExactJointDPController

HERE = Path(__file__).resolve().parent
SEED = 17
STEPS = 1536
BASELINES = ("random", "greedy", "dose_aware", "planner")
STUDIES = {"demo": (845319, 128), "repeat": (3182026, 64)}
TARGET = StructureDesign("Seven shots to close a ring", 5, 4, target=(22, 23, 37, 38, 39, 40),
                         protected=(2, 3), sensitive=(16, 21))
BUDGET = RunSettings(displacement=5, actions=7, exposure=24)


def sparse(t):
    return float(t.info["success"])


def shaped(t):
    """Reward used for the two cost-sensitive starter fits."""
    i = t.info
    return dict(completion=10.0 * i["success"], damage=-8.0 * (i["event"] == "damage"),
                exposure=-0.08 * i["step_exposure"], action=-0.02)


def edge_reward(info, penalty, before_phi, after_phi):
    """PPO training reward, expressed with the two precomputed progress potentials."""
    return (float(info["success"]) - penalty * (info["event"] in ("damage", "unstable"))
            - 0.004 * info["step_exposure"] - 0.002 + after_phi - before_phi)


def progress(distance, start_distance, actions, exposure, done):
    if done or not 0 < distance <= min(actions, exposure):
        return 0.0
    return 0.95 * max(0.0, 1 - distance / start_distance)


def train_agent(env, seed, learner=Agent):
    return learner.train(env, steps=STEPS, seed=seed)


def fit_controls(directory):
    """Hold the seed, task, algorithm and interactions fixed for the Q reward comparison."""
    counts = {}
    for name, learner, reward in (("sparse", Agent, sparse), ("shaped", Agent, shaped),
                                  ("exposure", ExposureAgent, shaped)):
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


def controllers(directory):
    return {
        "policy": PureNumpyEdgePolicy.load(directory / "mf_edge_ppo.npz", lam_dmg=0.85),
        "joint_dp": ExactJointDPController(dmg_pen=0.85),
        "sparse": Agent.load(directory / "sparse-agent.json"),
        "shaped": Agent.load(directory / "shaped-agent.json"),
        "exposure": ExposureAgent.load(directory / "exposure-agent.json"),
    }


def run(directory, plan, seed, training):
    agents = controllers(directory)
    report = evaluate(plan, agents.pop("policy"), seed=seed, comparators=agents, baselines=BASELINES,
                      agent_description="MF-EdgePPO (joint learned policy)", training=training)
    report["coverage"] = {}
    for key in ("sparse", "shaped"):
        states = [tuple(map(int, row.split(","))) for row in agents[key].q]
        report["coverage"][key] = state_coverage(report["runs"][key], states)
    return report


def build(directory):
    """Use the released PPO checkpoint. Fit the short controls from scratch."""
    counts = fit_controls(directory)
    with np.load(directory / "mf_edge_ppo.npz", allow_pickle=False) as weights:
        metadata = json.loads(str(weights["metadata_json"]))
    training = dict(backend="hybrid", policy=metadata, joint_dp=dict(training_steps=0, damage_penalty=0.85),
                    controls=dict(seed=SEED, steps_per_fit=STEPS, relaxed_swaps=counts,
                                  rewards=dict(exposure="shaped", sparse="sparse", shaped="shaped"),
                                  q_learning=dict(alpha=0.2, gamma=0.95, epsilon=0.25)))
    (directory / "training.json").write_text(json.dumps(training, indent=2) + "\n")
    TARGET.save(directory / "target.json")
    for study, (seed, trials) in STUDIES.items():
        folder = directory if study == "demo" else directory / study
        folder.mkdir(exist_ok=True)
        plan = EvaluationPlan(TARGET, BUDGET, episodes=trials, backend="hybrid")
        plan.save(folder / "evaluation-plan.json")
        report = run(directory, plan, seed, training)
        export_report(report, folder)
        print(study, seed, trials, report["coverage"], flush=True)


def verify(directory=HERE):
    training = json.loads((directory / "training.json").read_text())
    count = 0
    for study, (seed, trials) in STUDIES.items():
        folder = directory if study == "demo" else directory / study
        saved = json.loads((folder / "report.json").read_text())
        plan = EvaluationPlan.load(folder / "evaluation-plan.json")
        if plan != EvaluationPlan(TARGET, BUDGET, episodes=trials, backend="hybrid"):
            raise ValueError(f"Unexpected task in {study}")
        replay = run(directory, plan, seed, training)
        for key in ("evaluation_seed", "declaration_sha256", "training", "coverage"):
            if saved[key] != replay[key]:
                raise ValueError(f"Mismatch in {study} {key}")
        if replay["runs"].keys() != saved["runs"].keys():
            raise ValueError("Controller list changed")
        for name, rows in replay["runs"].items():
            for i, (actual, expected) in enumerate(zip(rows, saved["runs"][name], strict=True)):
                for row in (actual, expected):
                    for field in ("simulator_s", "episode_s", "inference_s"):
                        row["metrics"].pop(field)
                if actual != expected or not actual["metrics"]["valid"]:
                    raise ValueError(f"Mismatch or invalid trial in {study} {name} {i + 1}")
                count += 1
            print(study, name, sum(row["metrics"]["exact_completion"] for row in rows),
                  "/", trials, "complete", flush=True)
    print("Verified", count, "hybrid trajectories including frames and non-timing metrics")


if __name__ == "__main__":
    verify()
