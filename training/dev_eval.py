"""Exact site-level Markov-chain development evaluator for MF-EdgePPO checkpoint selection.

Implements the public development evaluation protocol used during training and multi-seed
model selection on two 5x4 graphene silicon-placement regimes (`hex_tight_actions` and
`sensitive_corridor`). Uses only public `atomfab_gym` designs, lattice utilities, and
transition rates. Contains no test/evaluation/holdout splits or private paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from atomfab_gym.environments.actions import decode_action
from atomfab_gym.environments.design import RunSettings, StructureDesign, episode_target
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.simulation.training_transitions import FABRICATION_RATES, SENSITIVE_RATES, STOCHASTIC

LAMBDA_GRID: tuple[float, ...] = (0.20, 0.50, 0.85, 1.40, 2.50)
LAM_EXP = 0.004
LAM_ACT = 0.002
DEFAULT_DEV_SEED = 20261216


def standard_dev_regimes() -> dict[str, tuple[StructureDesign, RunSettings]]:
    """Two public 5x4 development regimes used for checkpoint and seed selection."""
    return {
        "hex_tight_actions": (
            StructureDesign(
                "Six-site hexagon (time-constrained)",
                5,
                4,
                target=(22, 23, 37, 38, 39, 40),
                protected=(2, 3),
                sensitive=(16, 21),
            ),
            RunSettings(5, 7, 24),
        ),
        "sensitive_corridor": (
            StructureDesign(
                "Six-site hexagon (sensitive corridor)",
                5,
                4,
                target=(22, 23, 37, 38, 39, 40),
                protected=(2, 3),
                sensitive=(16, 21, 24, 36, 41),
            ),
            RunSettings(5, 10, 16),
        ),
    }


def dev_starts(
    design: StructureDesign,
    settings: RunSettings,
    n: int = 256,
    *,
    dev_seed: int = DEFAULT_DEV_SEED,
) -> list[tuple[int, ...]]:
    """Deterministic development start stream generated via `episode_target`."""
    lat = Lattice(design.nx, design.ny)
    out: list[tuple[int, ...]] = []
    for i in range(n):
        rng = np.random.default_rng([int(dev_seed), i])
        out.append(tuple(episode_target(design, settings, rng, lattice=lat).initial))
    return out


def _rate_table(law: Any) -> np.ndarray:
    r = np.column_stack((law.exchange, law.unintended, law.damage))
    return np.column_stack((r, 1.0 - r.sum(axis=1))).astype(np.float64)


def _batch_matching_dist_small_k(costs: np.ndarray, cfgs: np.ndarray) -> np.ndarray:
    """Exact minimum matching distance for a batch of `(B, K)` configs via bitmask DP (K <= 10)."""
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

    C = costs[cfgs]  # (B, K, K) int32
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
class ReachableGraph:
    """Compact sparse transition graph of all live states reachable from `start` within `(A, E)`."""

    start: tuple[int, ...]
    A: int
    E: int
    live_cfgs: list[tuple[int, ...]]
    cfg_to_id: dict[tuple[int, ...], int]
    cfg_dist: np.ndarray
    offsets: np.ndarray
    src_id: np.ndarray
    is_sens: np.ndarray
    hit_id: np.ndarray
    n_alts: np.ndarray
    alt0_id: np.ndarray
    alt1_id: np.ndarray


class ExactChainDevModel:
    """Exact site-level Markov chain and Bellman reference for development checkpoint selection."""

    def __init__(self, design: StructureDesign, settings: RunSettings) -> None:
        self.design = design
        self.settings = settings
        self.lat = Lattice(design.nx, design.ny)
        self.n = len(self.lat.ids)
        self.k = len(design.target)
        self.nb = np.asarray(self.lat.neighbors, dtype=np.int32)
        self.editable = np.ones(self.n, dtype=bool)
        self.editable[list(design.protected)] = False
        self.sens = np.zeros(self.n, dtype=bool)
        self.sens[list(design.sensitive)] = True

        ord_law = FABRICATION_RATES if settings.scenario == "fabrication" else STOCHASTIC
        self.ord_rates = _rate_table(ord_law)
        self.sens_rates = _rate_table(SENSITIVE_RATES)
        self.rates = np.empty((self.n, 3, 4), dtype=np.float64)
        self.rates[~self.sens] = self.ord_rates
        self.rates[self.sens] = self.sens_rates
        self.rates_f32 = self.rates.astype(np.float32)

        self.target = tuple(sorted(design.target))
        self.target_mask = np.zeros((1, self.n), dtype=np.int8)
        self.target_mask[0, list(self.target)] = 1
        self.protected_i8 = (~self.editable).astype(np.int8)

        ed = tuple(int(i) for i in self.lat.ids if self.editable[i])
        raw_costs = np.asarray(self.lat.target_distances(ed, self.target))
        self.costs_i32 = np.where(np.isfinite(raw_costs), raw_costs, 10**6).astype(np.int32)
        self._dist_cache: dict[tuple[int, ...], int] = {self.target: 0}
        self._vdead_cache: dict[tuple[float, int, int], np.ndarray] = {}
        self._graph_cache: dict[tuple[tuple[int, ...], int, int], ReachableGraph] = {}
        self._vstar_cache: dict[tuple[tuple[int, ...], int, int, float], tuple[ReachableGraph, np.ndarray]] = {}

    def dist(self, cfg: tuple[int, ...]) -> int:
        d = self._dist_cache.get(cfg)
        if d is None:
            d = int(_batch_matching_dist_small_k(self.costs_i32, np.asarray([cfg], dtype=np.int32))[0])
            self._dist_cache[cfg] = d
        return d

    def vdead_table(self, lam_dmg: float, A: int, E: int) -> np.ndarray:
        """Exact dead-state J(a, e) assuming at least one ordinary-site legal move exists."""
        key = (round(float(lam_dmg), 6), int(A), int(E))
        cached = self._vdead_cache.get(key)
        if cached is not None:
            return cached
        V = np.zeros((A + 1, E + 1), dtype=np.float64)
        for a in range(1, A + 1):
            for e in range(1, E + 1):
                bj = -1e18
                for lvl in range(min(3, e)):
                    dose = lvl + 1
                    pd = float(self.ord_rates[lvl, 2])
                    q = -lam_dmg * pd - LAM_EXP * dose - LAM_ACT + (1.0 - pd) * V[a - 1, e - dose]
                    if q > bj + 1e-14:
                        bj = q
                V[a, e] = bj
        self._vdead_cache[key] = V
        return V

    def build_reachable_graph(
        self, start: tuple[int, ...], A: int | None = None, E: int | None = None
    ) -> ReachableGraph:
        """Enumerate all live configs reachable from `start` with `t_min(cfg) + dist(cfg) <= min(A, E)`."""
        A = self.settings.actions if A is None else int(A)
        E = self.settings.exposure if E is None else int(E)
        cfg0 = tuple(sorted(int(x) for x in start))
        gkey = (cfg0, A, E)
        if gkey in self._graph_cache:
            return self._graph_cache[gkey]

        cap = min(A, E)
        nb = self.nb
        editable = self.editable
        sens = self.sens
        K = self.k

        d0 = self.dist(cfg0)
        live_cfgs: list[tuple[int, ...]] = []
        cfg_to_id: dict[tuple[int, ...], int] = {self.target: 0}
        cfg_dists: list[int] = []
        seen_depth: dict[tuple[int, ...], int] = {cfg0: 0}

        if d0 == 0 or d0 > cap:
            empty_i32 = np.empty(0, dtype=np.int32)
            g = ReachableGraph(
                start=cfg0,
                A=A,
                E=E,
                live_cfgs=[],
                cfg_to_id=cfg_to_id,
                cfg_dist=np.empty(0, dtype=np.int32),
                offsets=np.zeros(1, dtype=np.int32),
                src_id=empty_i32,
                is_sens=np.empty(0, dtype=bool),
                hit_id=empty_i32,
                n_alts=np.empty(0, dtype=np.int8),
                alt0_id=empty_i32,
                alt1_id=empty_i32,
            )
            self._graph_cache[gkey] = g
            return g

        cfg_to_id[cfg0] = 1
        live_cfgs.append(cfg0)
        cfg_dists.append(d0)
        frontier: list[tuple[int, ...]] = [cfg0]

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
            uncached = [c for c in candidates if c not in self._dist_cache]
            if uncached:
                arr = np.asarray(uncached, dtype=np.int32)
                ds = _batch_matching_dist_small_k(self.costs_i32, arr)
                for c, dval in zip(uncached, ds.tolist()):
                    self._dist_cache[c] = dval
            next_frontier: list[tuple[int, ...]] = []
            for c in candidates:
                seen_depth[c] = next_t
                dc = self._dist_cache[c]
                if 0 < dc <= rem_cap:
                    cfg_to_id[c] = len(live_cfgs) + 1
                    live_cfgs.append(c)
                    cfg_dists.append(dc)
                    next_frontier.append(c)
            frontier = next_frontier

        M = len(live_cfgs)
        dead_id = M + 1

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
                legal_d: list[tuple[int, int]] = []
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
                        other = legal_d[1 - i_m][1]
                        nalts_list.append(1)
                        alt0_list.append(other)
                        alt1_list.append(sid)
                    else:
                        nalts_list.append(2)
                        alt0_list.append(legal_d[(i_m + 1) % 3][1])
                        alt1_list.append(legal_d[(i_m + 2) % 3][1])
        offsets[M] = len(src_list)

        g = ReachableGraph(
            start=cfg0,
            A=A,
            E=E,
            live_cfgs=live_cfgs,
            cfg_to_id=cfg_to_id,
            cfg_dist=np.asarray(cfg_dists, dtype=np.int32),
            offsets=offsets,
            src_id=np.asarray(src_list, dtype=np.int32),
            is_sens=np.asarray(sens_list, dtype=bool),
            hit_id=np.asarray(hit_list, dtype=np.int32),
            n_alts=np.asarray(nalts_list, dtype=np.int8),
            alt0_id=np.asarray(alt0_list, dtype=np.int32),
            alt1_id=np.asarray(alt1_list, dtype=np.int32),
        )
        self._graph_cache[gkey] = g
        return g

    def solve_vstar(
        self, start: tuple[int, ...], lam_dmg: float, A: int | None = None, E: int | None = None
    ) -> tuple[ReachableGraph, np.ndarray]:
        """Vectorized exact backward Bellman induction over the reachable live graph."""
        A = self.settings.actions if A is None else int(A)
        E = self.settings.exposure if E is None else int(E)
        cfg0 = tuple(sorted(int(x) for x in start))
        vkey = (cfg0, A, E, round(float(lam_dmg), 6))
        if vkey in self._vstar_cache:
            return self._vstar_cache[vkey]

        g = self.build_reachable_graph(cfg0, A, E)
        M = len(g.live_cfgs)
        dead_id = M + 1
        V = np.zeros((A + 1, M + 2, E + 1), dtype=np.float64)
        V[:, 0, :] = 1.0
        vdead = self.vdead_table(lam_dmg, A, E)
        V[:, dead_id, :] = vdead

        if M == 0:
            self._vstar_cache[vkey] = (g, V)
            return g, V

        edge_rates = np.where(
            g.is_sens[:, None, None], self.sens_rates[None, :, :], self.ord_rates[None, :, :]
        )
        p_hit = edge_rates[:, :, 0]
        p_slip = edge_rates[:, :, 1]
        p_dmg = edge_rates[:, :, 2]
        p_miss = edge_rates[:, :, 3]

        n_alts = g.n_alts
        p_miss_eff = np.where(n_alts[:, None] == 0, p_miss + p_slip, p_miss)
        p_s0 = np.where(n_alts[:, None] == 1, p_slip, np.where(n_alts[:, None] == 2, 0.5 * p_slip, 0.0))
        p_s1 = np.where(n_alts[:, None] == 2, 0.5 * p_slip, 0.0)
        doses = np.array([1.0, 2.0, 3.0], dtype=np.float64)[None, :]
        r_imm = -lam_dmg * p_dmg - LAM_EXP * doses - LAM_ACT

        src_id = g.src_id
        hit_id = g.hit_id
        alt0_id = g.alt0_id
        alt1_id = g.alt1_id
        offsets_start = g.offsets[:-1]
        cfg_dist = g.cfg_dist
        e_vec = np.arange(E + 1, dtype=np.int32)[None, :]

        if not np.all((g.offsets[1:] - g.offsets[:-1]) > 0):
            raise RuntimeError("Live config with 0 legal edges encountered")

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

        self._vstar_cache[vkey] = (g, V)
        return g, V

    def make_obs(self, sites: tuple[int, ...], a: int, e: int) -> dict[str, Any]:
        """Build exact public site-level observation dict matching `FabricationEnv`."""
        n = self.n
        k = len(sites)
        si = np.zeros(n, dtype=np.int8)
        si[list(sites)] = 1
        atom_at = np.empty(n, dtype=np.int32)
        occ_mask = np.zeros(n, dtype=bool)
        occ_mask[list(sites)] = True
        atom_at[list(sites)] = np.arange(k, dtype=np.int32)
        atom_at[~occ_mask] = np.arange(k, n, dtype=np.int32)
        mask = np.zeros((k, 3, 3), dtype=np.int8)
        max_lvl = min(3, e)
        if a > 0 and max_lvl > 0:
            for sl, u in enumerate(sites):
                for d_dir in range(3):
                    j = int(self.nb[u, d_dir])
                    if self.editable[j] and not occ_mask[j]:
                        mask[sl, d_dir, :max_lvl] = 1
        return {
            "si_at_site": si,
            "target_si": self.target_mask,
            "protected": self.protected_i8,
            "atom_at_site": atom_at,
            "neighbors": self.nb,
            "budget": np.array([a, e], dtype=np.int32),
            "site_rates": self.rates_f32,
            "action_mask": mask.ravel(),
        }

    def eval_policy_on_start(
        self,
        policy: Callable[[dict[str, Any]], int],
        start: tuple[int, ...],
        lam_dmg: float,
        *,
        shared_pol_cache: dict[tuple[tuple[int, ...], int, int], tuple[int, int, int, int, list[int]]] | None = None,
    ) -> dict[str, Any]:
        """Exact forward occupancy evaluation and Bellman regret on one start state."""
        A, E = self.settings.actions, self.settings.exposure
        g, Vstar = self.solve_vstar(start, lam_dmg, A, E)
        vstar_j = float(Vstar[A, g.cfg_to_id.get(tuple(sorted(start)), len(g.live_cfgs) + 1), E])

        if hasattr(policy, "reset"):
            policy.reset()
        pol_cache = shared_pol_cache if shared_pol_cache is not None else {}

        def get_act(sites: tuple[int, ...], a: int, e: int) -> tuple[int, int, int, int, list[int]]:
            key = (sites, a, e)
            cached = pol_cache.get(key)
            if cached is not None:
                return cached
            obs = self.make_obs(sites, a, e)
            act = int(policy(obs))
            if not obs["action_mask"][act]:
                raise ValueError(f"Policy chose illegal action {act} at a={a}, e={e}")
            sl, d_dir, dose = decode_action(act)
            u = sites[sl]
            dst = int(self.nb[u, d_dir])
            occ = set(sites)
            alts = [int(j) for j in self.nb[u] if int(j) != dst and self.editable[int(j)] and int(j) not in occ]
            res = (sl, d_dir, dst, dose - 1, alts)
            pol_cache[key] = res
            return res

        layer: dict[tuple[tuple[int, ...], int], float] = {(start, E): 1.0}
        exp_comp = 0.0
        exp_dmg = 0.0
        exp_exp = 0.0
        exp_act = 0.0

        for a in range(A, 0, -1):
            next_layer: dict[tuple[tuple[int, ...], int], float] = {}
            for (sites, e), w in layer.items():
                if w == 0.0:
                    continue
                if self.dist(tuple(sorted(sites))) == 0:
                    exp_comp += w
                    continue
                if e <= 0:
                    continue

                sl, _d_dir, dst, lvl, alts = get_act(sites, a, e)
                dose = lvl + 1
                ph, ps, pd, pm = (float(x) for x in self.rates[dst, lvl])
                exp_dmg += w * pd
                exp_exp += w * dose
                exp_act += w

                rem_e = e - dose
                nx_hit = sites[:sl] + (dst,) + sites[sl + 1 :]
                next_layer[(nx_hit, rem_e)] = next_layer.get((nx_hit, rem_e), 0.0) + w * ph
                if alts:
                    p_each = ps / len(alts)
                    for ad in alts:
                        nx_sl = sites[:sl] + (ad,) + sites[sl + 1 :]
                        next_layer[(nx_sl, rem_e)] = next_layer.get((nx_sl, rem_e), 0.0) + w * p_each
                    next_layer[(sites, rem_e)] = next_layer.get((sites, rem_e), 0.0) + w * pm
                else:
                    next_layer[(sites, rem_e)] = next_layer.get((sites, rem_e), 0.0) + w * (pm + ps)
            layer = next_layer

        for (sites, _e), w in layer.items():
            if w > 0.0 and self.dist(tuple(sorted(sites))) == 0:
                exp_comp += w

        j_pi = exp_comp - lam_dmg * exp_dmg - LAM_EXP * exp_exp - LAM_ACT * exp_act
        regret = vstar_j - j_pi
        return {
            "J_star": vstar_j,
            "J_pi": j_pi,
            "regret": regret,
            "comp": exp_comp,
            "dmg": exp_dmg,
            "exp": exp_exp,
            "act": exp_act,
        }


def evaluate_policy_on_dev(
    policy: Callable[[dict[str, Any]], int],
    dev_models: dict[str, tuple[ExactChainDevModel, list[tuple[int, ...]]]],
    lam_dmg: float = 0.85,
) -> dict[str, dict[str, float]]:
    """Evaluate a deterministic policy across the prepared development regime slices."""
    out: dict[str, dict[str, float]] = {}
    for rname, (model, starts) in dev_models.items():
        shared_cache: dict[tuple[tuple[int, ...], int, int], tuple[int, int, int, int, list[int]]] = {}
        rows = [
            model.eval_policy_on_start(policy, st, lam_dmg, shared_pol_cache=shared_cache)
            for st in starts
        ]
        out[rname] = {
            "comp_pct": round(float(np.mean([r["comp"] * 100.0 for r in rows])), 3),
            "dmg_pct": round(float(np.mean([r["dmg"] * 100.0 for r in rows])), 3),
            "regret_pp": round(float(np.mean([r["regret"] * 100.0 for r in rows])), 3),
        }
    return out
