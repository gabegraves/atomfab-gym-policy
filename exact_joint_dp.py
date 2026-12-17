"""Finite-horizon planning for a small number of silicon atoms.

The controller uses public graph and site-rate observations. It cannot predict
a failed molecular dynamics check. Joint occupancy and remaining action and
exposure budgets determine the value table. The optional reversal filter is
off in this study. The controller receives no learned network outputs."""
from __future__ import annotations

from collections import deque
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from atomfab_gym.environments.actions import silicon_sites


def _bfs_hop_costs(nbrs: np.ndarray, editable: np.ndarray, targets: tuple[int, ...]) -> np.ndarray:
    """Pure-Python undirected unweighted BFS hop distances from every site to each target."""
    n = len(nbrs)
    k = len(targets)
    adj: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        if not editable[u]:
            continue
        for d in range(nbrs.shape[1]):
            v = int(nbrs[u, d])
            if v >= 0 and editable[v]:
                adj[u].append(v)
                adj[v].append(u)
    INF = 10**6
    costs = np.full((n, k), INF, dtype=np.int32)
    for ti, tgt in enumerate(targets):
        dist = [-1] * n
        dist[tgt] = 0
        q: deque[int] = deque([tgt])
        while q:
            u = q.popleft()
            du = dist[u] + 1
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = du
                    q.append(v)
        for u in range(n):
            if dist[u] >= 0:
                costs[u, ti] = dist[u]
    return costs


def _batch_matching_dist(costs: np.ndarray, cfgs: np.ndarray) -> np.ndarray:
    """Exact minimum matching distance for (B, K) configs via vectorized bitmask DP (K <= 10)."""
    B, K = cfgs.shape
    if B == 0:
        return np.empty(0, dtype=np.int32)
    if K > 10:
        from scipy.optimize import linear_sum_assignment

        out = np.empty(B, dtype=np.int32)
        for i in range(B):
            c = costs[cfgs[i]]
            r, col = linear_sum_assignment(c)
            out[i] = int(c[r, col].sum())
        return out

    C = costs[cfgs]
    n_masks = 1 << K
    INF = 10**7
    dp = np.full((B, n_masks), INF, dtype=np.int32)
    dp[:, 0] = 0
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


@dataclass
class ExactJointDPController:
    """Pure-NumPy exact joint Bellman controller (SurvivalDP-v2) for small-K tight-budget regimes."""

    dmg_pen: float = 0.85
    lam_exp: float = 0.004
    lam_act: float = 0.002
    max_live_states: int = 200_000
    cache_across_episodes: bool = False  # False = strict per-episode cold solve for honest p95 profiling
    no_backtrack: bool = False  # True forbids immediate A->B->A same-slot reversal
    _static_cache: dict[tuple, dict[str, Any]] = field(default_factory=dict, repr=False)
    _ep_cache: dict[tuple, dict[str, Any]] = field(default_factory=dict, repr=False)
    _active_ep: dict[str, Any] | None = field(default=None, repr=False)
    _prev_sites: tuple[int, ...] | None = field(default=None, repr=False)
    _last_cmd: tuple[int, int, int] | None = field(default=None, repr=False)  # (sl, u, dst)
    _last_exchange: tuple[int, int, int] | None = field(default=None, repr=False)  # (sl, prev_u, cur_v)
    last_call_ms: float = 0.0
    last_live_states: int = 0

    def reset(self) -> None:
        self._active_ep = None
        self._prev_sites = None
        self._last_cmd = None
        self._last_exchange = None

    def _get_static(self, obs: dict[str, Any]) -> dict[str, Any]:
        nbrs = obs["neighbors"]
        prot = obs["protected"]
        targets = tuple(int(t) for t in np.flatnonzero(obs["target_si"][0]))
        sr = obs["site_rates"]
        key = (nbrs.tobytes(), prot.tobytes(), targets, sr.tobytes())
        entry = self._static_cache.get(key)
        if entry is not None:
            return entry

        n = len(nbrs)
        editable = ~prot.astype(bool)
        costs_i32 = _bfs_hop_costs(nbrs, editable, targets)
        rates = sr.astype(np.float64)
        sens = rates[:, 0, 2] > 0.05
        ord_sites = np.flatnonzero(editable & ~sens)
        ord_rates = rates[int(ord_sites[0])] if len(ord_sites) else rates[0]
        sens_sites = np.flatnonzero(editable & sens)
        sens_rates = rates[int(sens_sites[0])] if len(sens_sites) else ord_rates

        entry = {
            "key": key,
            "n": n,
            "k": len(targets),
            "nb": nbrs.astype(np.int32, copy=False),
            "editable": editable,
            "targets": targets,
            "costs_i32": costs_i32,
            "rates": rates,
            "sens": sens,
            "ord_rates": ord_rates,
            "sens_rates": sens_rates,
            "dist_cache": {targets: 0},
        }
        if len(self._static_cache) >= 8:
            self._static_cache.pop(next(iter(self._static_cache)))
        self._static_cache[key] = entry
        return entry

    def _vdead(self, ord_rates: np.ndarray, A: int, E: int) -> tuple[np.ndarray, np.ndarray]:
        V = np.zeros((A + 1, E + 1), dtype=np.float64)
        best_lvl = np.zeros((A + 1, E + 1), dtype=np.int8)
        dp, le, la = float(self.dmg_pen), float(self.lam_exp), float(self.lam_act)
        for a in range(1, A + 1):
            for e in range(1, E + 1):
                bj, bl = -1e18, 0
                for lvl in range(min(3, e)):
                    dose = lvl + 1
                    pd = float(ord_rates[lvl, 2])
                    q = -dp * pd - le * dose - la + (1.0 - pd) * V[a - 1, e - dose]
                    if q > bj + 1e-14:
                        bj, bl = q, lvl
                V[a, e] = bj
                best_lvl[a, e] = bl
        return V, best_lvl

    def _solve_from(self, st: dict[str, Any], cfg0: tuple[int, ...], A: int, E: int) -> dict[str, Any]:
        nb = st["nb"]
        editable = st["editable"]
        sens = st["sens"]
        costs_i32 = st["costs_i32"]
        dist_cache = st["dist_cache"]
        targets = st["targets"]
        K = st["k"]
        cap = min(A, E)

        if cfg0 not in dist_cache:
            dist_cache[cfg0] = int(_batch_matching_dist(costs_i32, np.asarray([cfg0], dtype=np.int32))[0])
        d0 = dist_cache[cfg0]

        vdead, dead_lvl = self._vdead(st["ord_rates"], A, E)
        live_cfgs: list[tuple[int, ...]] = []
        cfg_to_id: dict[tuple[int, ...], int] = {targets: 0}
        cfg_dists: list[int] = []
        seen_depth: dict[tuple[int, ...], int] = {cfg0: 0}

        if 0 < d0 <= cap:
            cfg_to_id[cfg0] = 1
            live_cfgs.append(cfg0)
            cfg_dists.append(d0)
            frontier = [cfg0]
            for t in range(A):
                if not frontier:
                    break
                next_t = t + 1
                rem_cap = cap - next_t
                if rem_cap <= 0:
                    break
                candidates: list[tuple[int, ...]] = []
                cand_set: set[tuple[int, ...]] = set()
                for cfg in frontier:
                    occ = set(cfg)
                    for idx in range(K):
                        u = cfg[idx]
                        n0, n1, n2 = int(nb[u, 0]), int(nb[u, 1]), int(nb[u, 2])
                        for dst in (n0, n1, n2):
                            if editable[dst] and dst not in occ:
                                nxt = tuple(sorted(cfg[:idx] + (dst,) + cfg[idx + 1 :]))
                                if nxt not in seen_depth and nxt not in cand_set:
                                    cand_set.add(nxt)
                                    candidates.append(nxt)
                if not candidates:
                    break
                uncached = [c for c in candidates if c not in dist_cache]
                if uncached:
                    ds = _batch_matching_dist(costs_i32, np.asarray(uncached, dtype=np.int32))
                    for c, dv in zip(uncached, ds.tolist()):
                        dist_cache[c] = dv
                next_frontier = []
                for c in candidates:
                    seen_depth[c] = next_t
                    dc = dist_cache[c]
                    if 0 < dc <= rem_cap:
                        cfg_to_id[c] = len(live_cfgs) + 1
                        live_cfgs.append(c)
                        cfg_dists.append(dc)
                        next_frontier.append(c)
                        if len(live_cfgs) > self.max_live_states:
                            raise MemoryError(f"ExactJointDP exceeded max_live_states={self.max_live_states}")
                frontier = next_frontier

        M = len(live_cfgs)
        dead_id = M + 1
        V = np.zeros((A + 1, M + 2, E + 1), dtype=np.float64)
        V[:, 0, :] = 1.0
        V[:, dead_id, :] = vdead

        if M > 0:
            offsets = np.empty(M + 1, dtype=np.int32)
            src_list: list[int] = []
            sens_list: list[bool] = []
            hit_list: list[int] = []
            nalts_list: list[int] = []
            alt0_list: list[int] = []
            alt1_list: list[int] = []
            for idx, cfg in enumerate(live_cfgs):
                sid = idx + 1
                offsets[idx] = len(src_list)
                occ = set(cfg)
                for sl in range(K):
                    u = cfg[sl]
                    legal_d = []
                    for d_dir in range(3):
                        dst = int(nb[u, d_dir])
                        if editable[dst] and dst not in occ:
                            nxt = tuple(sorted(cfg[:sl] + (dst,) + cfg[sl + 1 :]))
                            legal_d.append((dst, cfg_to_id.get(nxt, dead_id)))
                    n_leg = len(legal_d)
                    for i_m, (dst, nid) in enumerate(legal_d):
                        src_list.append(sid)
                        sens_list.append(bool(sens[dst]))
                        hit_list.append(nid)
                        if n_leg == 1:
                            nalts_list.append(0)
                            alt0_list.append(sid)
                            alt1_list.append(sid)
                        elif n_leg == 2:
                            nalts_list.append(1)
                            alt0_list.append(legal_d[1 - i_m][1])
                            alt1_list.append(sid)
                        else:
                            nalts_list.append(2)
                            alt0_list.append(legal_d[(i_m + 1) % 3][1])
                            alt1_list.append(legal_d[(i_m + 2) % 3][1])
            offsets[M] = len(src_list)

            src_id = np.asarray(src_list, dtype=np.int32)
            hit_id = np.asarray(hit_list, dtype=np.int32)
            alt0_id = np.asarray(alt0_list, dtype=np.int32)
            alt1_id = np.asarray(alt1_list, dtype=np.int32)
            n_alts = np.asarray(nalts_list, dtype=np.int8)
            is_sens = np.asarray(sens_list, dtype=bool)
            edge_rates = np.where(
                is_sens[:, None, None], st["sens_rates"][None, :, :], st["ord_rates"][None, :, :]
            )
            p_hit = edge_rates[:, :, 0]
            p_slip = edge_rates[:, :, 1]
            p_dmg = edge_rates[:, :, 2]
            p_miss = edge_rates[:, :, 3]
            p_miss_eff = np.where(n_alts[:, None] == 0, p_miss + p_slip, p_miss)
            p_s0 = np.where(n_alts[:, None] == 1, p_slip, np.where(n_alts[:, None] == 2, 0.5 * p_slip, 0.0))
            p_s1 = np.where(n_alts[:, None] == 2, 0.5 * p_slip, 0.0)
            doses = np.array([1.0, 2.0, 3.0], dtype=np.float64)[None, :]
            r_imm = -float(self.dmg_pen) * p_dmg - float(self.lam_exp) * doses - float(self.lam_act)

            cfg_dist = np.asarray(cfg_dists, dtype=np.int32)
            e_vec = np.arange(E + 1, dtype=np.int32)[None, :]
            offsets_start = offsets[:-1]
            for a in range(1, A + 1):
                prev = V[a - 1]
                best = np.full((M, E + 1), -1e18, dtype=np.float64)
                best[:, 0] = 0.0
                for lvl in range(3):
                    dose = lvl + 1
                    if dose > E:
                        continue
                    p_slice = prev[:, : E + 1 - dose]
                    q = (
                        r_imm[:, lvl : lvl + 1]
                        + p_hit[:, lvl : lvl + 1] * p_slice[hit_id]
                        + p_miss_eff[:, lvl : lvl + 1] * p_slice[src_id]
                        + p_s0[:, lvl : lvl + 1] * p_slice[alt0_id]
                        + p_s1[:, lvl : lvl + 1] * p_slice[alt1_id]
                    )
                    m_q = np.maximum.reduceat(q, offsets_start, axis=0)
                    best[:, dose:] = np.maximum(best[:, dose:], m_q)
                dead_mask = cfg_dist[:, None] > np.minimum(a, e_vec)
                V[a, 1 : M + 1, :] = np.where(dead_mask, vdead[a : a + 1, :], best)

        return {
            "static_key": st["key"],
            "root_cfg": cfg0,
            "A": A,
            "E": E,
            "cfg_to_id": cfg_to_id,
            "dead_id": dead_id,
            "V": V,
            "vdead": vdead,
            "dead_lvl": dead_lvl,
            "live_states": M,
        }

    def __call__(self, observation: dict[str, Any]) -> int:
        t0 = time.perf_counter()
        st = self._get_static(observation)
        sites = tuple(int(x) for x in silicon_sites(observation))
        cfg = tuple(sorted(sites))
        a = int(observation["budget"][0])
        e = int(observation["budget"][1])

        ep = self._active_ep
        need_solve = (
            ep is None
            or ep["static_key"] != st["key"]
            or a > ep["A"]
            or e > ep["E"]
            or (a == ep["A"] and e == ep["E"] and cfg != ep["root_cfg"])
        )
        # Note: if cfg is not in ep['cfg_to_id'] and dist(cfg) <= min(a, e), it's a new episode start!
        if not need_solve and cfg not in ep["cfg_to_id"]:
            if cfg not in st["dist_cache"]:
                st["dist_cache"][cfg] = int(_batch_matching_dist(st["costs_i32"], np.asarray([cfg], dtype=np.int32))[0])
            if st["dist_cache"][cfg] <= min(a, e):
                need_solve = True

        if need_solve:
            ckey = (st["key"], cfg, a, e, round(float(self.dmg_pen), 6))
            if self.cache_across_episodes and ckey in self._ep_cache:
                ep = self._ep_cache[ckey]
            else:
                ep = self._solve_from(st, cfg, a, e)
                if self.cache_across_episodes:
                    if len(self._ep_cache) >= 256:
                        self._ep_cache.pop(next(iter(self._ep_cache)))
                    self._ep_cache[ckey] = ep
            self._active_ep = ep
            self._prev_sites = None
            self._last_cmd = None
            self._last_exchange = None
        elif self.no_backtrack and self._prev_sites is not None and self._last_cmd is not None:
            psl, pu, pdst = self._last_cmd
            if sites[psl] == pdst and self._prev_sites[psl] == pu:
                self._last_exchange = (psl, pu, pdst)
            else:
                self._last_exchange = None
        else:
            self._last_exchange = None

        self.last_live_states = int(ep["live_states"])
        cfg_to_id = ep["cfg_to_id"]
        dead_id = ep["dead_id"]
        V = ep["V"]
        vdead = ep["vdead"]
        dead_lvl = ep["dead_lvl"]
        nb = st["nb"]
        editable = st["editable"]
        sens = st["sens"]
        rates = st["rates"]
        dp, le, la = float(self.dmg_pen), float(self.lam_exp), float(self.lam_act)
        K = len(sites)

        sid = cfg_to_id.get(cfg, dead_id)
        if cfg not in st["dist_cache"]:
            st["dist_cache"][cfg] = int(_batch_matching_dist(st["costs_i32"], np.asarray([cfg], dtype=np.int32))[0])
        is_dead = (sid == dead_id) or (st["dist_cache"][cfg] > min(a, e))
        occ = set(sites)
        max_lvl = min(3, e)
        forbid_rev = self._last_exchange if self.no_backtrack else None

        def _is_backtrack(sl: int, u: int, dst: int) -> bool:
            return forbid_rev is not None and forbid_rev[0] == sl and forbid_rev[2] == u and forbid_rev[1] == dst

        def _commit(sl: int, u: int, dst: int, act: int) -> int:
            if self.no_backtrack:
                self._prev_sites = sites
                self._last_cmd = (sl, u, dst)
            self.last_call_ms = (time.perf_counter() - t0) * 1000.0
            return act

        if is_dead:
            pref_lvl = int(dead_lvl[a, e])
            # Markovian 2-slot dead-state alternation: alternate primary slot between 0 and 1 by `a % 2`
            # so consecutive dead steps pick distinct slots
            # while keeping the dead-state reachable graph compact.
            slot_order = ([a % 2, 1 - (a % 2)] + list(range(2, K))) if K >= 2 else [0]
            fallback_ord: tuple[int, int, int, int] | None = None
            for sl in slot_order:
                u = sites[sl]
                for d_dir in range(3):
                    dst = int(nb[u, d_dir])
                    if editable[dst] and dst not in occ and not sens[dst]:
                        act = 9 * sl + 3 * d_dir + pref_lvl
                        if not _is_backtrack(sl, u, dst):
                            return _commit(sl, u, dst, act)
                        if fallback_ord is None:
                            fallback_ord = (sl, u, dst, act)
            if fallback_ord is not None:
                return _commit(*fallback_ord)
            best_act, bj = -1, -1e18
            best_meta = (0, 0, 0)
            best_bt_act, bj_bt = -1, -1e18
            best_bt_meta = (0, 0, 0)
            for sl in slot_order:
                u = sites[sl]
                for d_dir in range(3):
                    dst = int(nb[u, d_dir])
                    if not (editable[dst] and dst not in occ):
                        continue
                    is_bt = _is_backtrack(sl, u, dst)
                    for lvl in range(max_lvl):
                        dose = lvl + 1
                        pd = float(rates[dst, lvl, 2])
                        q = -dp * pd - le * dose - la + (1.0 - pd) * vdead[a - 1, e - dose]
                        act = 9 * sl + 3 * d_dir + lvl
                        if not is_bt:
                            if q > bj + 1e-12 or (abs(q - bj) <= 1e-12 and best_act < 0):
                                bj, best_act, best_meta = q, act, (sl, u, dst)
                        else:
                            if q > bj_bt + 1e-12 or (abs(q - bj_bt) <= 1e-12 and best_bt_act < 0):
                                bj_bt, best_bt_act, best_bt_meta = q, act, (sl, u, dst)
            if best_act >= 0:
                return _commit(best_meta[0], best_meta[1], best_meta[2], best_act)
            return _commit(best_bt_meta[0], best_bt_meta[1], best_bt_meta[2], best_bt_act)

        prev = V[a - 1]
        best_act, bj = -1, -1e18
        best_meta = (0, 0, 0)
        best_bt_act, bj_bt = -1, -1e18
        best_bt_meta = (0, 0, 0)
        for sl, u in enumerate(sites):
            legal_d = []
            for d_dir in range(3):
                dst = int(nb[u, d_dir])
                if editable[dst] and dst not in occ:
                    nxt = tuple(sorted(sites[:sl] + (dst,) + sites[sl + 1 :]))
                    legal_d.append((d_dir, dst, cfg_to_id.get(nxt, dead_id)))
            n_leg = len(legal_d)
            for i_m, (d_dir, dst, nid) in enumerate(legal_d):
                is_bt = _is_backtrack(sl, u, dst)
                alts = [legal_d[j][2] for j in range(n_leg) if j != i_m]
                for lvl in range(max_lvl):
                    dose = lvl + 1
                    ph, ps, pd, pm = (float(x) for x in rates[dst, lvl])
                    rem_e = e - dose
                    v_hit = float(prev[nid, rem_e])
                    v_stay = float(prev[sid, rem_e])
                    if alts:
                        v_slip = float(sum(prev[aid, rem_e] for aid in alts)) / len(alts)
                        q = -dp * pd - le * dose - la + ph * v_hit + ps * v_slip + pm * v_stay
                    else:
                        q = -dp * pd - le * dose - la + ph * v_hit + (pm + ps) * v_stay
                    act = 9 * sl + 3 * d_dir + lvl
                    if not is_bt:
                        if q > bj + 1e-12 or (abs(q - bj) <= 1e-12 and (best_act < 0 or act < best_act)):
                            bj, best_act, best_meta = q, act, (sl, u, dst)
                    else:
                        if q > bj_bt + 1e-12 or (abs(q - bj_bt) <= 1e-12 and (best_bt_act < 0 or act < best_bt_act)):
                            bj_bt, best_bt_act, best_bt_meta = q, act, (sl, u, dst)
        if best_act >= 0:
            return _commit(best_meta[0], best_meta[1], best_meta[2], best_act)
        return _commit(best_bt_meta[0], best_bt_meta[1], best_bt_meta[2], best_bt_act)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "ExactJointDPController",
            "version": "2.1",
            "dmg_pen": float(self.dmg_pen),
            "lam_exp": float(self.lam_exp),
            "lam_act": float(self.lam_act),
            "max_live_states": int(self.max_live_states),
            "no_backtrack": bool(self.no_backtrack),
        }
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ExactJointDPController":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            dmg_pen=float(data["dmg_pen"]),
            lam_exp=float(data.get("lam_exp", 0.004)),
            lam_act=float(data.get("lam_act", 0.002)),
            max_live_states=int(data.get("max_live_states", 200_000)),
            no_backtrack=bool(data.get("no_backtrack", False)),
        )
