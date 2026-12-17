"""Portable public MF-EdgePPO trainer for AtomFab Gym.

Reproduces the model-free hybrid PPO training and development selection procedure used to
produce the bundled `mf_edge_ppo.npz` checkpoint, importing the actor-critic architecture
and feature extractor directly from the repository root's `edge_policy.py`.

Key properties preserved from the original trainer:
- Steps the real hybrid simulator (`FabricationEnv(..., backend="hybrid")`).
- Public multi-regime curriculum over 5x4 periodic graphene layouts (base hexagon + periodic
  translations, two sensitive-site masks, displacement curriculum 1..5, multi-regime budgets,
  and damage penalty grid {0.20, 0.50, 0.85, 1.40, 2.50}).
- Exact objective J: +1 completion, -lam_dmg damage/unstable, -0.004 * dose, -0.002 per step,
  gamma = 1.0, GAE lambda = 0.95, truncation treated as terminal.
- Potential-based reward shaping (PBRS): Phi(s) = 0.95 * (1 - D / D0) on live states, 0 on
  dead or terminal states (can be disabled with `--no-pbrs`).
- Asymmetric actor-critic: actor sees only whitelisted scale-invariant edge features from
  `edge_policy.py`; training-only critic also sees (D/10, a_rem/20, e_rem/30, D/D0).
- Periodic checkpoint selection and optional multi-seed median selection strictly on the
  site-level development stream (no test/evaluation/holdout splits).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Default to CPU execution for JAX-MD before importing atomfab_gym unless caller overrode it.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from atomfab_gym.environments.actions import silicon_sites
from atomfab_gym.environments.design import RunSettings, StructureDesign
from atomfab_gym.environments.fabrication import FabricationEnv

from edge_policy import (
    CRITIC_EXTRA_DIM,
    GLOBAL_FEAT_DIM,
    TOTAL_FEAT_DIM,
    PureNumpyEdgePolicy,
    _HopCache,
    build_torch_actor_critic,
    extract_edge_features,
)

try:
    from training.dev_eval import (
        DEFAULT_DEV_SEED,
        LAM_ACT,
        LAM_EXP,
        LAMBDA_GRID,
        ExactChainDevModel,
        dev_starts,
        evaluate_policy_on_dev,
        standard_dev_regimes,
    )
except ImportError:  # pragma: no cover - direct invocation from inside training/
    from dev_eval import (
        DEFAULT_DEV_SEED,
        LAM_ACT,
        LAM_EXP,
        LAMBDA_GRID,
        ExactChainDevModel,
        dev_starts,
        evaluate_policy_on_dev,
        standard_dev_regimes,
    )

# Periodic (dx, dy) translations on the 5x4 graphene sheet used in the training pool.
# Includes extra weight on the base (0, 0) layout plus five translated layouts.
TRAIN_SHIFTS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 0),
    (1, 1),
)


def _shift_sites(sites: tuple[int, ...], dx: int, dy: int, nx: int = 5, ny: int = 4) -> tuple[int, ...]:
    out = []
    for s in sites:
        col = s // (4 * ny)
        rem = s % (4 * ny)
        row = rem // 4
        sub = rem % 4
        ncol = (col + dx) % nx
        nrow = (row + dy) % ny
        out.append(ncol * (4 * ny) + nrow * 4 + sub)
    return tuple(sorted(out))


def build_train_design_pool() -> list[tuple[str, StructureDesign]]:
    """5x4 K=6 public training pool: base hexagon + periodic shifts across both sensitive masks."""
    base_t = (22, 23, 37, 38, 39, 40)
    base_p = (2, 3)
    base_s_hex = (16, 21)
    base_s_corr = (16, 21, 24, 36, 41)

    pool: list[tuple[str, StructureDesign]] = []
    for dx, dy in TRAIN_SHIFTS:
        pool.append(
            (
                "hex",
                StructureDesign(
                    f"train_hex_{dx}_{dy}",
                    5,
                    4,
                    target=_shift_sites(base_t, dx, dy),
                    protected=_shift_sites(base_p, dx, dy),
                    sensitive=_shift_sites(base_s_hex, dx, dy),
                ),
            )
        )
        pool.append(
            (
                "corr",
                StructureDesign(
                    f"train_corr_{dx}_{dy}",
                    5,
                    4,
                    target=_shift_sites(base_t, dx, dy),
                    protected=_shift_sites(base_p, dx, dy),
                    sensitive=_shift_sites(base_s_corr, dx, dy),
                ),
            )
        )
    return pool


class MultiRegimeHybridEnv:
    """Wrapper over `FabricationEnv(backend='hybrid')` for the multi-regime training curriculum."""

    def __init__(self, *, seed: int, forbidden_starts: set[tuple[int, ...]] | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.forbidden_starts = forbidden_starts or set()
        self.pool = build_train_design_pool()
        self._env: FabricationEnv | None = None
        self._next_design: StructureDesign | None = None
        self.cur_design: StructureDesign | None = None
        self.cur_settings: RunSettings | None = None
        self.cur_lam: float = 0.85
        self.cur_d0: float = 5.0
        self.hybrid_steps = 0
        self.relaxed_swaps = 0
        self.unstable_count = 0
        self.hop_cache = _HopCache(max_entries=64)

    def _get_env(self, design: StructureDesign, settings: RunSettings) -> FabricationEnv:
        # Reuse a single hybrid FabricationEnv across all 5x4 K=6 settings so JAX-MD compiles once.
        if self._env is None:
            self._env = FabricationEnv(
                design=design,
                settings=settings,
                targets=lambda _rng: self._next_design,
                backend="hybrid",
            )
        self._env.settings = settings
        self._env.sim.budget = settings.actions
        return self._env

    def sample_episode(self, progress_frac: float) -> tuple[dict[str, Any], float, float]:
        """Reset into a curriculum-sampled `(design, settings, lam_dmg)` episode."""
        u = float(self.rng.random())
        if progress_frac < 0.08:
            d = int(self.rng.choice([1, 2], p=[0.45, 0.55]))
        elif progress_frac < 0.22:
            d = int(self.rng.choice([2, 3, 4], p=[0.25, 0.40, 0.35]))
        else:
            d = 5 if u < 0.78 else int(self.rng.choice([3, 4]))

        r_u = float(self.rng.random())
        if r_u < 0.44:
            kind_filter = "hex"
            actions = max(d + 1, int(round(1.4 * d)))
            exposure = max(3 * actions + 3, 24) if d == 5 else max(3 * actions + 2, 12)
        elif r_u < 0.86:
            kind_filter = "corr"
            actions = 2 * d
            exposure = max(d + 2, int(round(3.2 * d)))
        else:
            kind_filter = "hex" if self.rng.random() < 0.5 else "corr"
            actions = 4 * d
            exposure = 7 * d

        cands = [des for k, des in self.pool if k == kind_filter]
        design = cands[int(self.rng.integers(len(cands)))]
        settings = RunSettings(d, actions, exposure)
        lam = float(self.rng.choice(LAMBDA_GRID))

        self._next_design = design
        self.cur_design = design
        self.cur_settings = settings
        self.cur_lam = lam
        self.cur_d0 = float(d)

        env = self._get_env(design, settings)
        obs: dict[str, Any] | None = None
        for _ in range(16):
            ep_seed = int(self.rng.integers(1, 2**31 - 1))
            obs, _info = env.reset(seed=ep_seed)
            st = tuple(sorted(silicon_sites(obs)))
            if st not in self.forbidden_starts:
                break
        assert obs is not None
        return obs, lam, float(d)

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Step the hybrid environment and return `(obs, r_true, done_absorbing, info)`."""
        assert self._env is not None
        obs, _default_r, term, trunc, info = self._env.step(int(action))
        self.hybrid_steps += 1
        if info.get("relaxation_fs", 0.0) > 0.0:
            self.relaxed_swaps += 1
        ev = info["event"]
        if ev == "unstable":
            self.unstable_count += 1
        dose = float(info["step_exposure"])
        is_dmg = float(ev in ("damage", "unstable"))
        is_succ = float(info["success"])
        r_true = is_succ - self.cur_lam * is_dmg - LAM_EXP * dose - LAM_ACT
        done = bool(term or trunc)
        return obs, float(r_true), done, info

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None


def potential_phi(D: float, D0: float, a_rem: int, e_rem: int, done: bool, use_pbrs: bool) -> float:
    """Non-negative DP-free progress potential: 0.95 * (1 - D / D0) on live reachable states."""
    if not use_pbrs or done or D <= 0.0 or D > min(a_rem, e_rem):
        return 0.0
    return float(np.clip(0.95 * (1.0 - D / max(D0, 1.0)), 0.0, 0.95))


def critic_extra_vec(D: float, a_rem: int, e_rem: int, D0: float) -> np.ndarray:
    """Training-only Markov state coordinates for the asymmetric critic (discarded at export)."""
    return np.array(
        [D / 10.0, a_rem / 20.0, e_rem / 30.0, D / max(D0, 1.0)],
        dtype=np.float32,
    )


def _pad_batch(
    feats_list: list[dict[str, Any]],
    device: torch.device,
    critic_extra_list: list[np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
    B = len(feats_list)
    E_max = max(len(f["x"]) for f in feats_list)
    K_max = max(f["n_active_atoms"] for f in feats_list)
    xb = np.zeros((B, E_max, TOTAL_FEAT_DIM), dtype=np.float32)
    mb = np.zeros((B, E_max), dtype=bool)
    agb = np.zeros((B, E_max), dtype=np.int64)
    gb = np.zeros((B, GLOBAL_FEAT_DIM), dtype=np.float32)
    ceb = np.zeros((B, CRITIC_EXTRA_DIM), dtype=np.float32)
    for i, f in enumerate(feats_list):
        el = len(f["x"])
        xb[i, :el] = f["x"]
        mb[i, :el] = True
        agb[i, :el] = f["atom_group"]
        gb[i] = f["x_glob"]
        ceb[i] = critic_extra_list[i]
    return (
        torch.from_numpy(xb).to(device),
        torch.from_numpy(mb).to(device),
        torch.from_numpy(agb).to(device),
        torch.from_numpy(gb).to(device),
        K_max,
        torch.from_numpy(ceb).to(device),
    )


def train_mf_edge_ppo(
    *,
    arm_name: str = "MF_hybrid_196k",
    seed: int = 17,
    total_steps: int = 196608,
    use_pbrs: bool = True,
    rollout_steps: int = 1024,
    lr: float = 3e-4,
    ent_start: float = 0.015,
    ent_end: float = 0.002,
    ppo_epochs: int = 4,
    minibatch_size: int = 256,
    target_kl: float = 0.02,
    eval_every: int = 32768,
    dev_eval_n: int = 16,
    dev_starts_n: int = 256,
    dev_seed: int = DEFAULT_DEV_SEED,
    hidden: int = 64,
    save_dir: Path | None = None,
    device_str: str = "cpu",
    torch_threads: int = 1,
    quiet: bool = False,
) -> dict[str, Any]:
    """Train one MF-EdgePPO hybrid seed and save the best development checkpoint as `.npz`."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch_threads > 0:
        torch.set_num_threads(int(torch_threads))
    device = torch.device(device_str)

    # Prepare site-level development slices (excluded from training episode starts).
    regimes = standard_dev_regimes()
    dev_models: dict[str, tuple[ExactChainDevModel, list[tuple[int, ...]]]] = {}
    forbidden_starts: set[tuple[int, ...]] = set()
    for rname, (d, s) in regimes.items():
        ds = dev_starts(d, s, dev_starts_n, dev_seed=dev_seed)
        forbidden_starts.update(ds)
        if dev_eval_n > 0:
            n_sub = dev_eval_n if rname == "hex_tight_actions" else min(dev_eval_n, 8)
            dev_models[rname] = (ExactChainDevModel(d, s), ds[:n_sub])

    net = build_torch_actor_critic(hidden=hidden).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)

    curve: list[dict[str, Any]] = []
    if dev_eval_n > 0:
        step0_eval = evaluate_policy_on_dev(net.to_numpy_policy(lam_dmg=0.85), dev_models, lam_dmg=0.85)
        curve.append({"steps": 0, "wall_s": 0.0, "dev": step0_eval})

    best_dev_score = -1e18
    best_weights = net.export_numpy_weights()
    best_step = 0

    env_wrap = MultiRegimeHybridEnv(seed=seed * 997 + 13, forbidden_starts=forbidden_starts)
    obs, cur_lam, cur_d0 = env_wrap.sample_episode(0.0)
    feats = extract_edge_features(obs, cur_lam, hop_cache=env_wrap.hop_cache)
    phi_cur = potential_phi(feats["D"], cur_d0, int(obs["budget"][0]), int(obs["budget"][1]), False, use_pbrs)

    steps_done = 0
    adv_var_mf_list: list[float] = []
    grad_updates = 0

    try:
        while steps_done < total_steps:
            frac = min(1.0, steps_done / max(total_steps, 1))
            cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            ent_coef = ent_start + (ent_end - ent_start) * frac

            buf_feats: list[dict[str, Any]] = []
            buf_cextra: list[np.ndarray] = []
            buf_act_idx: list[int] = []
            buf_logp: list[float] = []
            buf_val: list[float] = []
            buf_rew_shaped: list[float] = []
            buf_done: list[bool] = []

            batch_n = min(rollout_steps, total_steps - steps_done)
            net.eval()
            for _ in range(batch_n):
                x_t = torch.from_numpy(feats["x"]).to(device)
                ag_t = torch.from_numpy(feats["atom_group"]).long().to(device)
                g_t = torch.from_numpy(feats["x_glob"]).to(device)
                ce_np = critic_extra_vec(feats["D"], int(obs["budget"][0]), int(obs["budget"][1]), cur_d0)
                ce_t = torch.from_numpy(ce_np).to(device)
                with torch.no_grad():
                    logits, val = net.forward_single(x_t, ag_t, feats["n_active_atoms"], g_t, ce_t)
                    probs = torch.softmax(logits, dim=0)
                    dist = torch.distributions.Categorical(probs=probs)
                    act_idx = int(dist.sample().item())
                    logp = float(dist.log_prob(torch.tensor(act_idx, device=device)).item())
                    v_f = float(val.item())

                legal_act = int(feats["legal_actions"][act_idx])
                next_obs, r_true, done, _info = env_wrap.step(legal_act)
                steps_done += 1

                if done:
                    phi_next = 0.0
                    r_shaped = r_true + phi_next - phi_cur
                else:
                    next_feats = extract_edge_features(next_obs, cur_lam, hop_cache=env_wrap.hop_cache)
                    phi_next = potential_phi(
                        next_feats["D"],
                        cur_d0,
                        int(next_obs["budget"][0]),
                        int(next_obs["budget"][1]),
                        False,
                        use_pbrs,
                    )
                    r_shaped = r_true + phi_next - phi_cur

                buf_feats.append(feats)
                buf_cextra.append(ce_np)
                buf_act_idx.append(act_idx)
                buf_logp.append(logp)
                buf_val.append(v_f)
                buf_rew_shaped.append(float(r_shaped))
                buf_done.append(done)

                if done:
                    obs, cur_lam, cur_d0 = env_wrap.sample_episode(min(1.0, steps_done / max(total_steps, 1)))
                    feats = extract_edge_features(obs, cur_lam, hop_cache=env_wrap.hop_cache)
                    phi_cur = potential_phi(
                        feats["D"], cur_d0, int(obs["budget"][0]), int(obs["budget"][1]), False, use_pbrs
                    )
                else:
                    obs = next_obs
                    feats = next_feats
                    phi_cur = phi_next

            # Bootstrap final value only when the last rollout step did not end an episode.
            if buf_done[-1]:
                last_val = 0.0
            else:
                last_ce = critic_extra_vec(feats["D"], int(obs["budget"][0]), int(obs["budget"][1]), cur_d0)
                with torch.no_grad():
                    _, lv = net.forward_single(
                        torch.from_numpy(feats["x"]).to(device),
                        torch.from_numpy(feats["atom_group"]).long().to(device),
                        feats["n_active_atoms"],
                        torch.from_numpy(feats["x_glob"]).to(device),
                        torch.from_numpy(last_ce).to(device),
                    )
                    last_val = float(lv.item())

            # GAE (gamma = 1.0, gae_lambda = 0.95)
            T = len(buf_rew_shaped)
            adv_mf = np.zeros(T, dtype=np.float32)
            gae = 0.0
            for t in range(T - 1, -1, -1):
                next_v = 0.0 if buf_done[t] else (last_val if t == T - 1 else buf_val[t + 1])
                delta = buf_rew_shaped[t] + next_v - buf_val[t]
                gae = delta + (0.0 if buf_done[t] else 0.95 * gae)
                adv_mf[t] = gae
            ret_mf = adv_mf + np.asarray(buf_val, dtype=np.float32)
            adv_var_mf_list.append(float(np.var(adv_mf)))

            xb_all, mb_all, agb_all, gb_all, k_max, ceb_all = _pad_batch(buf_feats, device, buf_cextra)
            act_t_all = torch.tensor(buf_act_idx, dtype=torch.long, device=device)
            old_logp_all = torch.tensor(buf_logp, dtype=torch.float32, device=device)
            adv_mf_norm = (adv_mf - adv_mf.mean()) / (adv_mf.std() + 1e-8)
            adv_t_all = torch.from_numpy(adv_mf_norm).to(device)
            ret_t_all = torch.from_numpy(ret_mf).to(device)

            net.train()
            idxs = np.arange(T)
            for _epoch in range(ppo_epochs):
                np.random.shuffle(idxs)
                kls: list[float] = []
                for s0 in range(0, T, minibatch_size):
                    mb_idx = idxs[s0 : s0 + minibatch_size]
                    mb_t = torch.from_numpy(mb_idx).long().to(device)
                    logits, values = net.forward_batch(
                        xb_all[mb_t], mb_all[mb_t], agb_all[mb_t], gb_all[mb_t], k_max, ceb_all[mb_t]
                    )
                    log_probs_all = F.log_softmax(logits, dim=-1)
                    probs_all = torch.exp(log_probs_all) * mb_all[mb_t].to(logits.dtype)
                    ent = -(probs_all * log_probs_all.masked_fill(~mb_all[mb_t], 0.0)).sum(dim=-1).mean()

                    new_logp = log_probs_all.gather(1, act_t_all[mb_t].unsqueeze(1)).squeeze(1)
                    log_r = new_logp - old_logp_all[mb_t]
                    ratio = torch.exp(log_r)
                    kls.append(float(((ratio - 1.0) - log_r).mean().item()))
                    a_b = adv_t_all[mb_t]
                    surr1 = ratio * a_b
                    surr2 = torch.clamp(ratio, 0.85, 1.15) * a_b
                    pi_loss = -torch.min(surr1, surr2).mean()
                    v_loss = 0.5 * F.smooth_l1_loss(values, ret_t_all[mb_t], beta=0.2)
                    loss = pi_loss + 0.5 * v_loss - ent_coef * ent

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimizer.step()
                    grad_updates += 1
                if kls and float(np.mean(kls)) > target_kl:
                    break

            # Periodic development evaluation and best-checkpoint tracking.
            if dev_eval_n > 0 and ((steps_done % eval_every < batch_n) or (steps_done >= total_steps)):
                net.eval()
                dev_res = evaluate_policy_on_dev(net.to_numpy_policy(lam_dmg=0.85), dev_models, lam_dmg=0.85)
                score = -(
                    dev_res["hex_tight_actions"]["regret_pp"] + dev_res["sensitive_corridor"]["regret_pp"]
                ) * 0.5
                curve.append({"steps": steps_done, "wall_s": round(time.perf_counter() - t0, 2), "dev": dev_res})
                if score > best_dev_score:
                    best_dev_score = score
                    best_weights = net.export_numpy_weights()
                    best_step = steps_done
                if not quiet:
                    print(
                        f"  [{arm_name} s={seed}] step={steps_done:6d}/{total_steps} "
                        f"({time.perf_counter()-t0:5.1f}s) | "
                        f"DEV hex={dev_res['hex_tight_actions']['comp_pct']:5.2f}% "
                        f"(R={dev_res['hex_tight_actions']['regret_pp']:4.2f}pp) | "
                        f"DEV corr={dev_res['sensitive_corridor']['comp_pct']:5.2f}% "
                        f"(R={dev_res['sensitive_corridor']['regret_pp']:4.2f}pp)",
                        flush=True,
                    )
            elif dev_eval_n == 0 and steps_done >= total_steps:
                best_weights = net.export_numpy_weights()
                best_step = steps_done
    finally:
        env_wrap.close()

    ckpt_path = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = save_dir / f"{arm_name}_seed{seed}.npz"
        PureNumpyEdgePolicy(best_weights, lam_dmg=0.85).save(
            ckpt_path,
            metadata={
                "arm": arm_name,
                "mode": "mf",
                "seed": seed,
                "total_steps": total_steps,
                "best_step": best_step,
                "use_pbrs": use_pbrs,
                "hybrid_steps": env_wrap.hybrid_steps,
                "relaxed_swaps": env_wrap.relaxed_swaps,
                "unstable_count": env_wrap.unstable_count,
                "twin_queries": 0,
            },
        )

    return {
        "arm": arm_name,
        "mode": "mf",
        "use_hybrid": True,
        "use_pbrs": use_pbrs,
        "seed": seed,
        "total_steps": total_steps,
        "best_step": best_step,
        "best_dev_neg_regret": round(best_dev_score, 4) if dev_eval_n > 0 else None,
        "hybrid_steps": env_wrap.hybrid_steps,
        "relaxed_swaps": env_wrap.relaxed_swaps,
        "unstable_count": env_wrap.unstable_count,
        "twin_queries": 0,
        "grad_updates": grad_updates,
        "mean_adv_var_mf": float(np.mean(adv_var_mf_list)) if adv_var_mf_list else 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "curve": curve,
    }


def select_median_seed_on_dev(
    runs: list[dict[str, Any]],
    *,
    dev_starts_n: int = 256,
    dev_seed: int = DEFAULT_DEV_SEED,
    lam_dmg: float = 0.85,
    quiet: bool = False,
) -> dict[str, Any]:
    """Evaluate trained checkpoints on the full development start stream and return the median seed."""
    regimes = standard_dev_regimes()
    full_dev_models = {
        rname: (ExactChainDevModel(d, s), dev_starts(d, s, dev_starts_n, dev_seed=dev_seed))
        for rname, (d, s) in regimes.items()
    }
    scored: list[dict[str, Any]] = []
    for run in runs:
        ckpt = run["checkpoint"]
        if not ckpt:
            continue
        pol = PureNumpyEdgePolicy.load(ckpt, lam_dmg=lam_dmg)
        dev_res = evaluate_policy_on_dev(pol, full_dev_models, lam_dmg=lam_dmg)
        mean_regret_pp = 0.5 * (
            dev_res["hex_tight_actions"]["regret_pp"] + dev_res["sensitive_corridor"]["regret_pp"]
        )
        entry = {
            "seed": run["seed"],
            "checkpoint": ckpt,
            "dev_hex": dev_res["hex_tight_actions"],
            "dev_corr": dev_res["sensitive_corridor"],
            "mean_regret_pp": round(mean_regret_pp, 4),
        }
        scored.append(entry)
        if not quiet:
            print(
                f"  [DEV-{dev_starts_n}] {run['arm']} s={run['seed']} | "
                f"hex={entry['dev_hex']['comp_pct']:5.2f}% (R={entry['dev_hex']['regret_pp']:4.2f}pp) | "
                f"corr={entry['dev_corr']['comp_pct']:5.2f}% (R={entry['dev_corr']['regret_pp']:4.2f}pp) | "
                f"mean_R={entry['mean_regret_pp']:4.2f}pp",
                flush=True,
            )

    if not scored:
        raise ValueError("No saved checkpoints available for median-seed selection.")
    scored.sort(key=lambda row: row["mean_regret_pp"])
    median_entry = scored[len(scored) // 2]
    return {
        "dev_starts_n": dev_starts_n,
        "dev_seed": dev_seed,
        "lam_dmg": lam_dmg,
        "ranked_by_dev_regret": scored,
        "selected_median": median_entry,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Portable public MF-EdgePPO trainer for AtomFab Gym (hybrid simulator, CPU-compatible)."
    )
    ap.add_argument("--arm-name", default="MF_hybrid_196k", help="Run/checkpoint name prefix.")
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[17],
        help="One or more RNG seeds (original 3-seed development selection used: 17 29 41).",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=196608,
        help="Total hybrid simulator steps per seed (default: 196608, matching mf_edge_ppo.npz).",
    )
    ap.add_argument("--rollout-steps", type=int, default=1024, help="Steps per PPO rollout update.")
    ap.add_argument("--minibatch-size", type=int, default=256, help="PPO minibatch size.")
    ap.add_argument("--ppo-epochs", type=int, default=4, help="Max PPO optimization epochs per rollout.")
    ap.add_argument("--lr", type=float, default=3e-4, help="Initial Adam learning rate (cosine-decayed to 15%%).")
    ap.add_argument("--ent-start", type=float, default=0.015, help="Initial entropy bonus coefficient.")
    ap.add_argument("--ent-end", type=float, default=0.002, help="Final entropy bonus coefficient.")
    ap.add_argument("--target-kl", type=float, default=0.02, help="Early-stop KL threshold per rollout.")
    ap.add_argument(
        "--eval-every",
        type=int,
        default=32768,
        help="Evaluate on the site-level development subset every N steps.",
    )
    ap.add_argument(
        "--dev-eval-n",
        type=int,
        default=16,
        help="Number of development starts for periodic hex eval (corridor uses min(n, 8); 0 disables periodic eval).",
    )
    ap.add_argument(
        "--dev-starts-n",
        type=int,
        default=256,
        help="Size of the development start stream excluded from training and used by --select-median.",
    )
    ap.add_argument("--dev-seed", type=int, default=DEFAULT_DEV_SEED, help="Seed for the development start stream.")
    ap.add_argument("--hidden", type=int, default=64, help="Hidden width of EdgeActorCritic.")
    ap.add_argument("--no-pbrs", action="store_true", help="Disable progress potential shaping (Phi = 0 ablation).")
    ap.add_argument("--device", default="cpu", help="PyTorch device (default: cpu).")
    ap.add_argument("--torch-threads", type=int, default=1, help="PyTorch intra-op CPU thread count.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("training_runs"),
        help="Output directory for checkpoints and training_summary.json.",
    )
    ap.add_argument(
        "--select-median",
        action="store_true",
        help="After training all --seeds, rank checkpoints on the full development stream and copy the median seed to mf_edge_ppo.npz in --out-dir.",
    )
    ap.add_argument("--quiet", action="store_true", help="Suppress per-checkpoint progress prints.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for sd in args.seeds:
        res = train_mf_edge_ppo(
            arm_name=args.arm_name,
            seed=sd,
            total_steps=args.steps,
            use_pbrs=not args.no_pbrs,
            rollout_steps=args.rollout_steps,
            lr=args.lr,
            ent_start=args.ent_start,
            ent_end=args.ent_end,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
            target_kl=args.target_kl,
            eval_every=args.eval_every,
            dev_eval_n=args.dev_eval_n,
            dev_starts_n=args.dev_starts_n,
            dev_seed=args.dev_seed,
            hidden=args.hidden,
            save_dir=out_dir,
            device_str=args.device,
            torch_threads=args.torch_threads,
            quiet=args.quiet,
        )
        runs.append(res)

    summary: dict[str, Any] = {"runs": runs}
    if args.select_median:
        sel = select_median_seed_on_dev(
            runs,
            dev_starts_n=args.dev_starts_n,
            dev_seed=args.dev_seed,
            lam_dmg=0.85,
            quiet=args.quiet,
        )
        selected_ckpt = Path(sel["selected_median"]["checkpoint"])
        exported = out_dir / "mf_edge_ppo.npz"
        shutil.copy2(selected_ckpt, exported)
        sel["exported_checkpoint"] = str(exported)
        summary["dev_selection"] = sel

    summary_path = out_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    compact = {
        "summary_path": str(summary_path),
        "runs": [{k: v for k, v in r.items() if k != "curve"} for r in runs],
    }
    if "dev_selection" in summary:
        compact["selected_median"] = summary["dev_selection"]["selected_median"]
        compact["exported_checkpoint"] = summary["dev_selection"]["exported_checkpoint"]
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
