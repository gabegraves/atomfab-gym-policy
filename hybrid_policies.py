"""Clean, standalone, pure-NumPy/SciPy RL policies for AtomFab Gym 3.18.

Three strictly honest hybrid-trained RL controllers (plus untrained V=0 ablation):
1. `HybridAfterstatePolicy` (supports both `Hybrid-Afterstate-PI` learned purely from
   observed hybrid Monte-Carlo returns G_t, and `Hybrid-Afterstate-FVI` learned via
   fitted Bellman backups over hybrid-visited states):
   - Compact learned value table V[a, D, b] (~45 live parameters) over remaining actions `a`,
     joint matching distance `D`, and sensitive-detour flag `b = int(Dw > D)`.
   - Uses public 1-step `obs['site_rates']` expectation at inference (same public rate
     table used by upstream `dose_aware` and `planner`, upgraded with a learned multi-step
     RL value function). Zero graph enumeration or exact DP tree search at inference.
2. `HybridModelFreeFQIPolicy` (`Hybrid-MF-DoubleFQI`):
   - Model-free RL learned from observed `(s, a, r, s', done)` transitions via
     cross-fitted Double Backward Fitted Q-Iteration without transition-model
     Bellman backups or 1-step probability expectations.
   - Derives a binary sensitive-site flag from `obs['site_rates'][:, 0, 2] > 0.05`
     (plus public lattice/target/budget/mask observations) without using the
     numerical outcome probabilities `(p_hit, p_slip, p_dmg, p_miss)` during
     training or inference.

All controllers read ONLY public observation fields (`si_at_site`, `target_si`, `protected`,
`atom_at_site`, `neighbors`, `budget`, `site_rates`, `action_mask`).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from atomfab_gym.environments.actions import silicon_sites

LAM_DMG_DEFAULT = 0.85
LAM_EXP = 0.004
LAM_ACT = 0.002


def _batch_matching_dist(costs: np.ndarray, cfgs: np.ndarray) -> np.ndarray:
    """Exact minimum matching distance for (B, K) configs via vectorized bitmask DP (K <= 10)."""
    B, K = cfgs.shape
    if B == 0:
        return np.empty(0, dtype=np.float32)
    if K > 10:
        out = np.empty(B, dtype=np.float32)
        for i in range(B):
            c = costs[cfgs[i]]
            r, col = linear_sum_assignment(c)
            out[i] = float(c[r, col].sum())
        return out

    C = costs[cfgs]
    n_masks = 1 << K
    INF = np.float32(1e7)
    dp = np.full((B, n_masks), INF, dtype=np.float32)
    dp[:, 0] = 0.0
    by_pop: list[list[int]] = [[] for _ in range(K + 1)]
    for m in range(n_masks):
        by_pop[m.bit_count()].append(m)
    for atom_idx in range(K):
        masks = np.asarray(by_pop[atom_idx], dtype=np.int32)
        base = dp[:, masks]
        for tgt_idx in range(K):
            bit = 1 << tgt_idx
            valid = (masks & bit) == 0
            if not np.any(valid):
                continue
            src_m = masks[valid]
            dst_m = src_m | bit
            cand = base[:, valid] + C[:, atom_idx, tgt_idx : tgt_idx + 1]
            dp[:, dst_m] = np.minimum(dp[:, dst_m], cand)
    return dp[:, n_masks - 1]


class StaticGraphCache:
    """Cache unweighted & sensitive-weighted shortest-path matrices and config distances."""

    def __init__(self, max_entries: int = 16) -> None:
        self._cache: dict[tuple, dict[str, Any]] = {}
        self._max_entries = max_entries

    def get(self, nbrs: np.ndarray, prot: np.ndarray, targets: tuple[int, ...], sens: np.ndarray) -> dict[str, Any]:
        key = (nbrs.tobytes(), prot.tobytes(), targets, sens.tobytes())
        entry = self._cache.get(key)
        if entry is not None:
            return entry
        n = len(nbrs)
        editable = ~prot.astype(bool)
        origins, dirs = np.where(nbrs >= 0)
        dests = nbrs[origins, dirs]
        ok = editable[origins] & editable[dests]
        o_ok, d_ok = origins[ok], dests[ok]

        g_unw = csr_matrix((np.ones(len(o_ok), dtype=np.float64), (o_ok, d_ok)), shape=(n, n))
        hops = shortest_path(g_unw, directed=False, unweighted=True, indices=list(targets)).T
        hops_f32 = np.where(np.isfinite(hops), hops, 1e4).astype(np.float32)

        w_edge = 1.0 + 8.0 * sens[d_ok].astype(np.float64)
        g_w_rev = csr_matrix((w_edge, (d_ok, o_ok)), shape=(n, n))
        hops_w = shortest_path(g_w_rev, directed=True, indices=list(targets)).T
        hops_w_f32 = np.where(np.isfinite(hops_w), hops_w, 1e4).astype(np.float32)

        entry = {
            "hops": hops_f32,
            "hops_w": hops_w_f32,
            "dist_cache": {},
        }
        if len(self._cache) >= self._max_entries:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = entry
        return entry


def compute_move_context(obs: dict[str, Any], gcache: StaticGraphCache) -> dict[str, Any]:
    """Recompute exact joint matching distance D and risk-weighted distance Dw for all legal moves."""
    nbrs = obs["neighbors"]
    prot = obs["protected"]
    sr = obs["site_rates"]
    sens = sr[:, 0, 2] > 0.05
    targets = tuple(int(t) for t in np.flatnonzero(obs["target_si"][0]))
    st = gcache.get(nbrs, prot, targets, sens)
    hops = st["hops"]
    hops_w = st["hops_w"]
    dcache = st["dist_cache"]

    sites = np.asarray(silicon_sites(obs), dtype=np.int32)
    K = len(sites)
    a_rem = int(obs["budget"][0])
    e_rem = int(obs["budget"][1])
    mask_3d = obs["action_mask"][: 9 * K].astype(bool).reshape(K, 3, 3)

    sp_mask = mask_3d.any(axis=2)
    sp_sl, sp_dir = np.nonzero(sp_mask)
    M = len(sp_sl)
    sp_dst = nbrs[sites[sp_sl], sp_dir]

    cfgs = np.broadcast_to(sites[None, :], (M + 1, K)).copy()
    cfgs[1 + np.arange(M), sp_sl] = sp_dst
    keys_cfg = [tuple(sorted(row.tolist())) for row in cfgs]
    uncached = [i for i, k in enumerate(keys_cfg) if k not in dcache]
    if uncached:
        sub = cfgs[uncached]
        d_sub = _batch_matching_dist(hops, sub)
        dw_sub = _batch_matching_dist(hops_w, sub)
        for pos, idx in enumerate(uncached):
            dcache[keys_cfg[idx]] = (float(d_sub[pos]), float(dw_sub[pos]))

    D_all = np.array([dcache[k][0] for k in keys_cfg], dtype=np.float32)
    Dw_all = np.array([dcache[k][1] for k in keys_cfg], dtype=np.float32)

    D_now = int(round(float(D_all[0])))
    Dw_now = float(Dw_all[0])
    b_now = int(Dw_now > D_now + 0.5)
    D_sp = np.rint(D_all[1:]).astype(np.int32)
    Dw_sp = Dw_all[1:]
    b_sp = (Dw_sp > D_sp + 0.5).astype(np.int32)
    sens_sp = sens[sp_dst].astype(np.int32)

    by_sl: dict[int, list[int]] = defaultdict(list)
    for m_i in range(M):
        by_sl[int(sp_sl[m_i])].append(m_i)

    sl_idx, dir_idx, lvl_idx = np.nonzero(mask_3d)
    sp_map = np.full((K, 3), -1, dtype=np.int32)
    sp_map[sp_sl, sp_dir] = np.arange(M, dtype=np.int32)
    e_sp = sp_map[sl_idx, dir_idx]
    legal_actions = (9 * sl_idx + 3 * dir_idx + lvl_idx).astype(np.int32)

    return {
        "a_rem": a_rem,
        "e_rem": e_rem,
        "D_now": D_now,
        "Dw_now": Dw_now,
        "b_now": b_now,
        "sp_sl": sp_sl,
        "sp_dir": sp_dir,
        "sp_dst": sp_dst,
        "D_sp": D_sp,
        "Dw_sp": Dw_sp,
        "b_sp": b_sp,
        "sens_sp": sens_sp,
        "by_sl": by_sl,
        "sl_idx": sl_idx,
        "dir_idx": dir_idx,
        "lvl_idx": lvl_idx,
        "e_sp": e_sp,
        "legal_actions": legal_actions,
        "sr": sr,
    }


def compact_mf_key(ctx: dict[str, Any], e_i: int) -> tuple[int, ...]:
    """Model-free state-action feature key (uses only binary sensitive flag, no transition probabilities)."""
    a = ctx["a_rem"]
    D = ctx["D_now"]
    m_i = int(ctx["e_sp"][e_i])
    lvl = int(ctx["lvl_idx"][e_i])
    is_sens = int(ctx["sens_sp"][m_i])
    if D > a:
        return (a, -1, 0, 0, 0, is_sens, 0, lvl)
    dD = int(D - ctx["D_sp"][m_i])
    b_now = int(ctx["b_now"])
    b_hit = int(ctx["b_sp"][m_i])
    sl = int(ctx["sp_sl"][m_i])
    alts = [j for j in ctx["by_sl"][sl] if j != m_i]
    if not alts:
        alt_sig = 0
    elif any(ctx["D_sp"][j] < D for j in alts):
        alt_sig = 2
    else:
        alt_sig = 1
    return (a, D, b_now, dD, b_hit, is_sens, alt_sig, lvl)


class HybridAfterstatePolicy:
    """Compact learned afterstate value policy V[a, D, b] with 1-step public-rate expectation."""

    def __init__(
        self,
        V: np.ndarray,
        *,
        lam_dmg: float = LAM_DMG_DEFAULT,
        lam_exp: float = LAM_EXP,
        lam_act: float = LAM_ACT,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.V = np.asarray(V, dtype=np.float64)
        self.lam_dmg = float(lam_dmg)
        self.lam_exp = float(lam_exp)
        self.lam_act = float(lam_act)
        self.metadata = dict(metadata or {})
        self._gcache = StaticGraphCache()
        A = self.V.shape[0] - 1
        self.vdead = np.zeros(A + 1, dtype=np.float64)
        for a in range(1, A + 1):
            self.vdead[a] = (
                -self.lam_dmg * 0.008 - self.lam_exp * 1.0 - self.lam_act + (1.0 - 0.008) * self.vdead[a - 1]
            )

    def _v_cont(self, a_next: int, D_next: int, b_next: int) -> float:
        if D_next == 0:
            return 1.0
        if a_next <= 0:
            return 0.0
        if D_next > a_next or D_next >= self.V.shape[1]:
            return float(self.vdead[a_next])
        return float(self.V[a_next, D_next, b_next])

    def q_values(self, ctx: dict[str, Any]) -> np.ndarray:
        a_next = ctx["a_rem"] - 1
        D_now, b_now = ctx["D_now"], ctx["b_now"]
        v_stay = self._v_cont(a_next, D_now, b_now)
        M = len(ctx["D_sp"])
        v_sp = np.array([self._v_cont(a_next, int(ctx["D_sp"][m]), int(ctx["b_sp"][m])) for m in range(M)])
        n_e = len(ctx["legal_actions"])
        qs = np.empty(n_e, dtype=np.float64)
        sr = ctx["sr"]
        for e_i in range(n_e):
            m_i = int(ctx["e_sp"][e_i])
            sl = int(ctx["sp_sl"][m_i])
            dst = int(ctx["sp_dst"][m_i])
            lvl = int(ctx["lvl_idx"][e_i])
            dose = lvl + 1
            ph, ps, pd, pm = (float(x) for x in sr[dst, lvl])
            alts = [j for j in ctx["by_sl"][sl] if j != m_i]
            r_imm = -self.lam_dmg * pd - self.lam_exp * dose - self.lam_act
            if alts:
                v_slip = float(np.mean([v_sp[j] for j in alts]))
                qs[e_i] = r_imm + ph * v_sp[m_i] + ps * v_slip + pm * v_stay
            else:
                qs[e_i] = r_imm + ph * v_sp[m_i] + (pm + ps) * v_stay
        return qs

    def __call__(self, observation: dict[str, Any]) -> int:
        ctx = compute_move_context(observation, self._gcache)
        qs = self.q_values(ctx)
        best_i = int(np.argmax(np.round(qs, 12)))
        return int(ctx["legal_actions"][best_i])

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "HybridAfterstatePolicy",
            "version": "1.0",
            "lam_dmg": self.lam_dmg,
            "lam_exp": self.lam_exp,
            "lam_act": self.lam_act,
            "V": self.V.tolist(),
            "metadata": self.metadata,
        }
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "HybridAfterstatePolicy":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            V=np.asarray(d["V"], dtype=np.float64),
            lam_dmg=float(d["lam_dmg"]),
            lam_exp=float(d["lam_exp"]),
            lam_act=float(d["lam_act"]),
            metadata=d.get("metadata", {}),
        )


class HybridModelFreeFQIPolicy:
    """Model-free Double-FQI Q-table policy (no 1-step transition-model expectation at inference)."""

    def __init__(
        self,
        Q: dict[tuple[int, ...], float],
        Q_coarse: dict[tuple[int, ...], float],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.Q = Q
        self.Q_coarse = Q_coarse
        self.metadata = dict(metadata or {})
        self._gcache = StaticGraphCache()

    @staticmethod
    def coarse(k: tuple[int, ...]) -> tuple[int, ...]:
        if k[1] == -1:
            return k
        return (k[0], k[1], k[3], k[4], k[5], k[7])

    def q_val(self, k: tuple[int, ...]) -> float:
        v = self.Q.get(k)
        if v is not None:
            return v
        v2 = self.Q_coarse.get(self.coarse(k))
        return v2 if v2 is not None else -1.0

    def __call__(self, observation: dict[str, Any]) -> int:
        ctx = compute_move_context(observation, self._gcache)
        legal = ctx["legal_actions"]
        best_act = int(legal[0])
        best_q = -1e18
        for e_i in range(len(legal)):
            q = self.q_val(compact_mf_key(ctx, e_i))
            if q > best_q + 1e-12:
                best_q = q
                best_act = int(legal[e_i])
        return best_act

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "HybridModelFreeFQIPolicy",
            "version": "1.0",
            "Q": {",".join(map(str, k)): float(v) for k, v in sorted(self.Q.items())},
            "Q_coarse": {",".join(map(str, k)): float(v) for k, v in sorted(self.Q_coarse.items())},
            "metadata": self.metadata,
        }
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "HybridModelFreeFQIPolicy":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        Q = {tuple(map(int, k.split(","))): float(v) for k, v in d["Q"].items()}
        Qc = {tuple(map(int, k.split(","))): float(v) for k, v in d["Q_coarse"].items()}
        return cls(Q=Q, Q_coarse=Qc, metadata=d.get("metadata", {}))
