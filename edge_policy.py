"""MF-EdgePPO feature extraction and inference. Training used the optional PyTorch
actor-critic below. Replay requires NumPy and SciPy. The network pools features
across legal commands and across silicon atoms. It receives no planner values."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from atomfab_gym.environments.actions import silicon_sites

FEATURE_VERSION = "v2.1-canonical-lsa"
EDGE_FEAT_DIM = 20
GLOBAL_FEAT_DIM = 6
TOTAL_FEAT_DIM = EDGE_FEAT_DIM + GLOBAL_FEAT_DIM

WHITELIST_FEATURE_NAMES: tuple[str, ...] = (
    # Per-edge features (20)
    "delta_hop",
    "is_progress",
    "is_regress",
    "u_on_assigned",
    "dst_on_assigned",
    "u_on_any_target",
    "dst_on_any_target",
    "p_hit",
    "p_slip_eff",
    "p_dmg",
    "p_miss_eff",
    "dose_1",
    "dose_2",
    "dose_3",
    "is_sensitive",
    "n_alts_norm",
    "mean_alt_delta",
    "si_nbrs_at_dst",
    "exp_progress",
    "imm_cost",
    # Global ratio/preference features (6)
    "a_slack_rel",
    "e_slack_rel",
    "e_per_a",
    "is_dead",
    "lam_dmg",
    "log1p_lam",
)


class _HopCache:
    """Cache unweighted editable shortest-path distance matrix `(N, K)` per static target design."""

    def __init__(self, max_entries: int = 32) -> None:
        self._cache: dict[tuple, dict[str, Any]] = {}
        self._max_entries = max_entries

    def get(self, nbrs: np.ndarray, prot: np.ndarray, targets: tuple[int, ...]) -> dict[str, Any]:
        key = (nbrs.tobytes(), prot.tobytes(), targets)
        entry = self._cache.get(key)
        if entry is not None:
            return entry
        t0 = time.perf_counter()
        n = len(nbrs)
        editable = ~prot.astype(bool)
        origins, dirs = np.where(nbrs >= 0)
        dests = nbrs[origins, dirs]
        ok = editable[origins] & editable[dests]
        g = csr_matrix((np.ones(int(ok.sum())), (origins[ok], dests[ok])), shape=(n, n))
        hops = shortest_path(g, directed=False, unweighted=True, indices=list(targets)).T
        hops_f32 = np.where(np.isfinite(hops), hops, 1e4).astype(np.float32)
        target_mask = np.zeros(n, dtype=np.float32)
        target_mask[list(targets)] = 1.0
        entry = {
            "hops": hops_f32,
            "editable": editable,
            "target_mask": target_mask,
            "build_ms": (time.perf_counter() - t0) * 1000.0,
        }
        if len(self._cache) >= self._max_entries:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = entry
        return entry


_HOP_CACHE = _HopCache()


def extract_edge_features(
    obs: dict[str, Any],
    lam_dmg: float,
    *,
    hop_cache: _HopCache | None = None,
) -> dict[str, Any]:
    """Vectorized O(K) feature extraction strictly respecting the Experiment Card whitelist.

    Reads ONLY: `si_at_site`, `target_si`, `protected`, `atom_at_site`, `neighbors`,
    `budget`, `site_rates`, `action_mask` (never `positions`, `velocities`, `forces`).
    """
    cache = _HOP_CACHE if hop_cache is None else hop_cache
    nbrs = obs["neighbors"]
    prot = obs["protected"]
    target_row = obs["target_si"][0]
    targets = tuple(int(t) for t in np.flatnonzero(target_row))
    st = cache.get(nbrs, prot, targets)
    hops = st["hops"]          # (N, K) float32
    editable = st["editable"]  # (N,) bool
    tmask = st["target_mask"]  # (N,) float32

    si_at_site = obs["si_at_site"].astype(bool)
    sites = np.asarray(silicon_sites(obs), dtype=np.int32)  # (K,) in persistent slot order
    K = len(sites)
    a_rem = int(obs["budget"][0])
    e_rem = int(obs["budget"][1])
    sr = obs["site_rates"]  # (N, 3, 4) float32
    mask = obs["action_mask"].astype(bool)

    # ONE canonical assignment per step (sort rows by site order ONLY for tie-breaking invariance;
    # zero site IDs are ever passed into any feature! Guarantees exact Si-slot permutation equivariance.)
    cost_mat = hops[sites]  # (K, K)
    order = np.argsort(sites)
    _, col_ord = linear_sum_assignment(cost_mat[order])
    col_ind = col_ord[np.argsort(order)]
    row_ind = np.arange(K, dtype=np.int32)
    d_u = cost_mat[row_ind, col_ind]  # (K,) float32
    D = float(d_u.sum())

    # Spatial legal neighbors for every Si atom: shape (K, 3)
    nbrs_u = nbrs[sites]  # (K, 3)
    legal_sp = (nbrs_u >= 0) & editable[np.maximum(nbrs_u, 0)] & (~si_at_site[np.maximum(nbrs_u, 0)])
    safe_dst = np.maximum(nbrs_u, 0)

    # Hop change to atom's assigned target: delta = d_u - d_dst in {-1, 0, +1}
    d_dst = hops[safe_dst, col_ind[:, None]]  # (K, 3)
    delta = d_u[:, None] - d_dst              # (K, 3)

    # Slip alternatives per (K, 3)
    n_legal = legal_sp.sum(axis=1, keepdims=True)  # (K, 1)
    n_alts = np.maximum(n_legal - legal_sp.astype(np.int32), 0)  # (K, 3) in {0, 1, 2}
    alt_delta_sum = (delta * legal_sp).sum(axis=1, keepdims=True) - delta * legal_sp
    mean_alt_delta = np.where(n_alts > 0, alt_delta_sum / np.maximum(n_alts, 1), 0.0).astype(np.float32)

    # Si-neighbor count at dst excluding u: shape (K, 3)
    nbrs_dst = nbrs[safe_dst]  # (K, 3, 3)
    valid_nd = nbrs_dst >= 0
    si_at_nd = si_at_site[np.maximum(nbrs_dst, 0)] & valid_nd
    # u is always a neighbor of dst, so subtract 1
    si_nbrs_dst = np.maximum(si_at_nd.sum(axis=2) - 1, 0).astype(np.float32) * 0.5

    # On-target flags: shape (K, 3)
    u_on_assigned = np.broadcast_to((d_u == 0.0).astype(np.float32)[:, None], (K, 3))
    dst_on_assigned = (d_dst == 0.0).astype(np.float32)
    u_on_any = np.broadcast_to(tmask[sites][:, None], (K, 3))
    dst_on_any = tmask[safe_dst]

    # Legal action mask over (K, 3, 3) -> extract only legal edges!
    # Note: FabricationEnv may reserve si_slots >= K; slice [: 9 * K]
    mask_3d = mask[: 9 * K].reshape(K, 3, 3)
    sl_idx, dir_idx, lvl_idx = np.nonzero(mask_3d)
    E_act = len(sl_idx)
    legal_actions = (9 * sl_idx + 3 * dir_idx + lvl_idx).astype(np.int32)

    if E_act == 0:
        return {
            "x": np.zeros((0, TOTAL_FEAT_DIM), dtype=np.float32),
            "x_glob": np.zeros((GLOBAL_FEAT_DIM,), dtype=np.float32),
            "atom_group": np.zeros((0,), dtype=np.int32),
            "n_active_atoms": 0,
            "legal_actions": legal_actions,
            "D": D,
        }

    # Compact 0..K_act-1 group indices for per-atom pooling (sl_idx is sorted ascending -> O(E) no sort!)
    is_new = np.empty(E_act, dtype=bool)
    is_new[0] = False
    is_new[1:] = sl_idx[1:] != sl_idx[:-1]
    atom_group = np.cumsum(is_new, dtype=np.int32)
    n_active_atoms = int(atom_group[-1]) + 1

    dst_e = safe_dst[sl_idx, dir_idx]
    rates_e = sr[dst_e, lvl_idx]  # (E_act, 4): hit, slip, dmg, miss
    n_alts_e = n_alts[sl_idx, dir_idx]
    has_alt = n_alts_e > 0

    p_hit = rates_e[:, 0]
    p_slip_raw = rates_e[:, 1]
    p_dmg = rates_e[:, 2]
    p_miss_raw = rates_e[:, 3]
    p_slip_eff = np.where(has_alt, p_slip_raw, 0.0).astype(np.float32)
    p_miss_eff = np.where(has_alt, p_miss_raw, p_miss_raw + p_slip_raw).astype(np.float32)

    delta_e = delta[sl_idx, dir_idx].astype(np.float32)
    mean_alt_e = mean_alt_delta[sl_idx, dir_idx]
    dose_e = (lvl_idx + 1).astype(np.float32)
    lam_f = float(lam_dmg)

    # Global scale-invariant features
    denom_d = max(D, 1.0)
    a_slack_rel = float(np.clip((a_rem - D) / denom_d, -2.0, 4.0))
    e_slack_rel = float(np.clip((e_rem - D) / denom_d, -2.0, 4.0))
    e_per_a = float(np.clip(e_rem / max(float(a_rem), 1.0), 0.0, 4.0))
    is_dead = 1.0 if (D > min(a_rem, e_rem)) else 0.0
    x_glob = np.array(
        [a_slack_rel, e_slack_rel, e_per_a, is_dead, lam_f, float(np.log1p(lam_f))],
        dtype=np.float32,
    )

    x = np.empty((E_act, TOTAL_FEAT_DIM), dtype=np.float32)
    x[:, 0] = delta_e
    x[:, 1] = (delta_e > 0.0).astype(np.float32)
    x[:, 2] = (delta_e < 0.0).astype(np.float32)
    x[:, 3] = u_on_assigned[sl_idx, dir_idx]
    x[:, 4] = dst_on_assigned[sl_idx, dir_idx]
    x[:, 5] = u_on_any[sl_idx, dir_idx]
    x[:, 6] = dst_on_any[sl_idx, dir_idx]
    x[:, 7] = p_hit
    x[:, 8] = p_slip_eff
    x[:, 9] = p_dmg
    x[:, 10] = p_miss_eff
    x[:, 11] = (lvl_idx == 0).astype(np.float32)
    x[:, 12] = (lvl_idx == 1).astype(np.float32)
    x[:, 13] = (lvl_idx == 2).astype(np.float32)
    x[:, 14] = (sr[dst_e, 0, 2] > 0.05).astype(np.float32)
    x[:, 15] = n_alts_e.astype(np.float32) * 0.5
    x[:, 16] = mean_alt_e
    x[:, 17] = si_nbrs_dst[sl_idx, dir_idx]
    x[:, 18] = p_hit * delta_e + p_slip_eff * mean_alt_e
    x[:, 19] = lam_f * p_dmg + 0.004 * dose_e + 0.002
    x[:, 20:] = x_glob[None, :]

    return {
        "x": x,
        "x_glob": x_glob,
        "atom_group": atom_group,
        "n_active_atoms": n_active_atoms,
        "legal_actions": legal_actions,
        "D": D,
    }


def _silu_np(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


class PureNumpyEdgePolicy:
    """Zero-PyTorch pure-NumPy inference controller matching PyTorch `EdgeActorCritic` to < 1e-5."""

    def __init__(self, weights: dict[str, np.ndarray], lam_dmg: float = 0.85) -> None:
        self.W1 = np.asarray(weights["W1"], dtype=np.float32)        # (H, F)
        self.b1 = np.asarray(weights["b1"], dtype=np.float32)        # (H,)
        self.W2 = np.asarray(weights["W2"], dtype=np.float32)        # (H, 5*H)
        self.b2 = np.asarray(weights["b2"], dtype=np.float32)        # (H,)
        self.W_out = np.asarray(weights["W_out"], dtype=np.float32)  # (1, H)
        self.b_out = np.asarray(weights["b_out"], dtype=np.float32)  # (1,)
        H = self.W1.shape[0]
        self._W1_T = np.ascontiguousarray(self.W1.T)
        self._w_self = np.ascontiguousarray(self.W2[:, 0:H].T)
        self._w_am = np.ascontiguousarray(self.W2[:, H : 2 * H].T)
        self._w_ax = np.ascontiguousarray(self.W2[:, 2 * H : 3 * H].T)
        self._w_gm = np.ascontiguousarray(self.W2[:, 3 * H : 4 * H].T)
        self._w_gx = np.ascontiguousarray(self.W2[:, 4 * H : 5 * H].T)
        self._W_out_T = np.ascontiguousarray(self.W_out.T)
        self.lam_dmg = float(lam_dmg)
        self.min_top2_margin = float("inf")
        self._hop_cache = _HopCache()

    def logits_from_feats(self, feats: dict[str, Any]) -> np.ndarray:
        x = feats["x"]
        if len(x) == 0:
            return np.empty((0,), dtype=np.float32)
        ag = feats["atom_group"]
        ka = feats["n_active_atoms"]

        h1 = _silu_np(x @ self._W1_T + self.b1)  # (E, H)

        counts = np.bincount(ag, minlength=ka).astype(np.float32)[:, None]
        starts = np.empty(ka, dtype=np.int32)
        starts[0] = 0
        if ka > 1:
            starts[1:] = np.cumsum(counts[:-1, 0], dtype=np.int32)
        atom_mean = np.add.reduceat(h1, starts, axis=0) / np.maximum(counts, 1.0)
        atom_max = np.maximum.reduceat(h1, starts, axis=0)

        glob_mean = h1.mean(axis=0)  # (H,)
        glob_max = h1.max(axis=0)    # (H,)

        pre2 = (
            h1 @ self._w_self
            + (atom_mean @ self._w_am)[ag]
            + (atom_max @ self._w_ax)[ag]
            + (glob_mean @ self._w_gm + glob_max @ self._w_gx + self.b2)[None, :]
        )
        h2 = _silu_np(pre2)  # (E, H)
        logits = (h2 @ self._W_out_T + self.b_out)[:, 0]  # (E,)
        return logits.astype(np.float32)

    def __call__(self, observation: dict[str, Any]) -> int:
        feats = extract_edge_features(observation, self.lam_dmg, hop_cache=self._hop_cache)
        legal = feats["legal_actions"]
        logits = self.logits_from_feats(feats)
        if len(legal) > 1:
            part = np.partition(logits, -2)
            margin = float(part[-1] - part[-2])
            if margin < self.min_top2_margin:
                self.min_top2_margin = margin
        # Deterministic tie-break: round logits to 1e-6, break ties by lowest action index
        rounded = np.round(logits.astype(np.float64), 6)
        best_idx = int(np.argmax(rounded))
        return int(legal[best_idx])

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(metadata or {})
        meta.setdefault("feature_version", FEATURE_VERSION)
        np.savez_compressed(
            p,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            W_out=self.W_out,
            b_out=self.b_out,
            lam_dmg=np.array([self.lam_dmg], dtype=np.float32),
            metadata_json=np.array(json.dumps(meta)),
        )
        return p

    @classmethod
    def load(cls, path: str | Path, lam_dmg: float | None = None) -> "PureNumpyEdgePolicy":
        with np.load(path, allow_pickle=False) as d:
            lam = float(d["lam_dmg"][0]) if lam_dmg is None else float(lam_dmg)
            weights = {k: d[k] for k in ("W1", "b1", "W2", "b2", "W_out", "b_out")}
        return cls(weights=weights, lam_dmg=lam)


CRITIC_EXTRA_DIM = 4  # training-only Markov state coords for critic: [D/10, a_rem/20, e_rem/30, D/max(D0,1)]


def build_torch_actor_critic(hidden: int = 64):
    """Build PyTorch EdgeActorCritic with identical actor forward pass to `PureNumpyEdgePolicy`.

    Asymmetric Actor-Critic (Pinto et al. 2018):
    - Actor uses ONLY whitelisted scale-invariant features (`TOTAL_FEAT_DIM`).
    - Critic (training-only, discarded at export) additionally observes `(D/10, a_rem/20, e_rem/30, D/D0)`
      from public `obs['budget']` and `D` so shaped `V(s) = J(s) - Phi(s; D0)` is strictly Markovian.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class EdgeActorCritic(nn.Module):
        def __init__(self, in_dim: int = TOTAL_FEAT_DIM, glob_dim: int = GLOBAL_FEAT_DIM, h: int = hidden):
            super().__init__()
            self.h = h
            self.fc1 = nn.Linear(in_dim, h)
            self.fc2 = nn.Linear(5 * h, h)
            self.pi_out = nn.Linear(h, 1)
            self.v_fc1 = nn.Linear(2 * h + glob_dim + CRITIC_EXTRA_DIM, h)
            self.v_fc2 = nn.Linear(h, h)
            self.v_out = nn.Linear(h, 1)
            # Orthogonal init for stable PPO from step 0
            for layer, gain in [
                (self.fc1, np.sqrt(2)),
                (self.fc2, np.sqrt(2)),
                (self.v_fc1, np.sqrt(2)),
                (self.v_fc2, np.sqrt(2)),
            ]:
                nn.init.orthogonal_(layer.weight, gain=gain)
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(self.pi_out.weight, gain=0.01)
            nn.init.zeros_(self.pi_out.bias)
            nn.init.orthogonal_(self.v_out.weight, gain=1.0)
            nn.init.zeros_(self.v_out.bias)

        def forward_single(
            self,
            x: torch.Tensor,
            atom_group: torch.Tensor,
            n_active_atoms: int,
            x_glob: torch.Tensor,
            x_critic_extra: torch.Tensor | None = None,
        ):
            h1 = F.silu(self.fc1(x))  # (E, H)
            # Per-atom mean and max
            H = h1.shape[1]
            atom_sum = torch.zeros((n_active_atoms, H), dtype=h1.dtype, device=h1.device)
            atom_sum.index_add_(0, atom_group, h1)
            counts = torch.bincount(atom_group, minlength=n_active_atoms).to(h1.dtype).unsqueeze(1).clamp_min(1.0)
            atom_mean = atom_sum / counts

            atom_max = torch.full((n_active_atoms, H), -1e9, dtype=h1.dtype, device=h1.device)
            atom_max.scatter_reduce_(0, atom_group.unsqueeze(1).expand(-1, H), h1, reduce="amax", include_self=True)

            glob_mean = h1.mean(dim=0, keepdim=True).expand_as(h1)
            glob_max = h1.max(dim=0, keepdim=True).values.expand_as(h1)

            z2 = torch.cat([h1, atom_mean[atom_group], atom_max[atom_group], glob_mean, glob_max], dim=1)
            h2 = F.silu(self.fc2(z2))
            logits = self.pi_out(h2).squeeze(-1)

            if x_critic_extra is None:
                x_critic_extra = torch.zeros((CRITIC_EXTRA_DIM,), dtype=x_glob.dtype, device=x_glob.device)
            v_in = torch.cat([h2.mean(dim=0), h2.max(dim=0).values, x_glob, x_critic_extra], dim=0)
            vh = F.silu(self.v_fc2(F.silu(self.v_fc1(v_in))))
            value = self.v_out(vh).squeeze(-1)
            return logits, value

        def forward_batch(
            self,
            x: torch.Tensor,          # (B, E_max, F)
            mask: torch.Tensor,       # (B, E_max) bool
            atom_group: torch.Tensor, # (B, E_max) long in 0..K_max-1
            x_glob: torch.Tensor,     # (B, G)
            k_max: int,
            x_critic_extra: torch.Tensor | None = None,  # (B, 4)
        ):
            """Vectorized batched forward pass over padded edge tensors (fast on CPU/GPU!)."""
            B, E_max, _ = x.shape
            H = self.h
            h1 = F.silu(self.fc1(x))  # (B, E_max, H)
            m_f = mask.to(h1.dtype).unsqueeze(-1)  # (B, E_max, 1)
            h1_masked = h1 * m_f

            # Per-atom mean & max via scatter
            idx = atom_group.unsqueeze(-1).expand(B, E_max, H)
            atom_sum = torch.zeros((B, k_max, H), dtype=h1.dtype, device=h1.device)
            atom_sum.scatter_add_(1, idx, h1_masked)
            atom_cnt = torch.zeros((B, k_max, 1), dtype=h1.dtype, device=h1.device)
            atom_cnt.scatter_add_(1, atom_group.unsqueeze(-1), m_f)
            atom_mean = atom_sum / atom_cnt.clamp_min(1.0)

            h1_neg = h1.masked_fill(~mask.unsqueeze(-1), -1e9)
            atom_max = torch.full((B, k_max, H), -1e9, dtype=h1.dtype, device=h1.device)
            atom_max.scatter_reduce_(1, idx, h1_neg, reduce="amax", include_self=True)

            # Gather back to (B, E_max, H)
            a_mean_e = torch.gather(atom_mean, 1, idx)
            a_max_e = torch.gather(atom_max, 1, idx)

            # Global mean & max over valid edges
            e_cnt = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            g_mean = (h1_masked.sum(dim=1, keepdim=True) / e_cnt).expand(B, E_max, H)
            g_max = h1_neg.max(dim=1, keepdim=True).values.expand(B, E_max, H)

            z2 = torch.cat([h1, a_mean_e, a_max_e, g_mean, g_max], dim=-1)
            h2 = F.silu(self.fc2(z2))
            logits = self.pi_out(h2).squeeze(-1).masked_fill(~mask, -1e9)

            h2_masked = h2 * m_f
            h2_neg = h2.masked_fill(~mask.unsqueeze(-1), -1e9)
            if x_critic_extra is None:
                x_critic_extra = torch.zeros((B, CRITIC_EXTRA_DIM), dtype=x_glob.dtype, device=x_glob.device)
            v_in = torch.cat(
                [h2_masked.sum(dim=1) / e_cnt.squeeze(1), h2_neg.max(dim=1).values, x_glob, x_critic_extra], dim=-1
            )
            vh = F.silu(self.v_fc2(F.silu(self.v_fc1(v_in))))
            values = self.v_out(vh).squeeze(-1)
            return logits, values

        def export_numpy_weights(self) -> dict[str, np.ndarray]:
            return {
                "W1": self.fc1.weight.detach().cpu().numpy().astype(np.float32),
                "b1": self.fc1.bias.detach().cpu().numpy().astype(np.float32),
                "W2": self.fc2.weight.detach().cpu().numpy().astype(np.float32),
                "b2": self.fc2.bias.detach().cpu().numpy().astype(np.float32),
                "W_out": self.pi_out.weight.detach().cpu().numpy().astype(np.float32),
                "b_out": self.pi_out.bias.detach().cpu().numpy().astype(np.float32),
            }

        def to_numpy_policy(self, lam_dmg: float = 0.85) -> PureNumpyEdgePolicy:
            return PureNumpyEdgePolicy(self.export_numpy_weights(), lam_dmg=lam_dmg)

    return EdgeActorCritic()
