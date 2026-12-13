"""DeconvID-WF: Empirical-Bayes Deconvolution & Active Differential Digital-Twin
Identification with Analytic Water-Filling & Incremental Multi-PE Iterated Greedy.

Single-file hybrid cloud task scheduling solver for SOKA Judge (Team C-8).
Allowed libraries only: Python 3.12 stdlib, numpy, scipy, soka_sdk.
All diagnostics are written strictly to stderr; stdout is reserved for soka_sdk.

Architecture overview:
  Phase 0: Universal Empirical-Bayes EM deconvolution (0 FE) -> (L_eb, sd_log),
           continuous-relaxation Water-Filling LP (HiGHS), and 3-elite Zero-FE seed.
  Phase 1: Symmetry-exact same-type VM-MIPS Canary (6-8 FE) + bridged 2-tier
           VM-MIPS active identification (only when hidden MIPS noise is detected).
  Phase 2: Checkpoint-paced interference-free differential task-length ID
           (1 FE/task, O(1) exact monotone bisection + Log-Normal MAP shrinkage).
  Phase 3: Incremental delta-cached multi-PE Water-Filling Iterated Greedy
           (N1 relocate, N2 1-1 swap, N3 O(k) 1-2 heavy-tail swap, N4 Moore-Hodgson
           / 4-mode 2-PE priority, 4-mode Ruin-Recreate, Compliance Pareto sweep).
  Phase 4: Residual micro-recalibration + batched quantization-clearing direct
           oracle search with plateau walk and endgame Compliance (K) tie-break.
"""
from __future__ import annotations

import array
import hashlib
import heapq
import math
import os
import sys
import time
from typing import Sequence

for _blas_env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_blas_env, "1")

import numpy as np
from scipy.optimize import linprog

from soka_sdk import BudgetExhausted, run

LATE_TOL = 0.05

# Compact 20 x 26 conditional error-ratio quantile kernel (r = est / true)
# derived from the public SDSC tempered estimate-error distribution (20 rank bins).
COND_QUANTILES = (
    (0.7558, 0.9256, 1.0926, 1.1015, 1.1107, 1.1306, 1.1306, 1.1413, 1.1413, 1.1525, 1.1525, 1.1643, 1.3001, 1.3345, 1.3603, 1.3743, 1.4210, 1.6057, 1.7521, 1.9798, 2.0884, 2.4619, 3.0444, 3.6228, 3.7843, 4.2125),
    (0.7266, 1.0679, 1.0679, 1.0679, 1.0758, 1.0758, 1.0840, 1.0840, 1.0840, 1.0926, 1.2606, 1.2699, 1.2699, 1.2795, 1.3265, 1.4099, 1.4879, 1.5103, 1.6516, 1.9352, 1.9495, 1.9643, 2.3011, 2.8211, 3.4035, 3.9530),
    (0.8577, 1.0459, 1.0459, 1.0459, 1.0530, 1.0530, 1.0530, 1.0603, 1.0603, 1.0679, 1.2346, 1.2429, 1.2516, 1.2983, 1.3695, 1.4492, 1.4671, 1.5583, 1.6166, 1.8829, 1.9081, 1.9214, 2.2636, 2.8010, 3.3332, 3.8639),
    (1.0081, 1.0139, 1.0199, 1.0199, 1.0261, 1.0325, 1.0325, 1.0391, 1.1899, 1.2039, 1.2112, 1.2265, 1.2575, 1.3345, 1.4045, 1.4296, 1.5357, 1.5952, 1.8373, 1.8481, 1.8710, 2.1178, 2.5598, 3.0344, 3.3049, 3.7596),
    (0.7964, 0.9669, 0.9764, 0.9813, 0.9864, 0.9916, 1.0024, 1.0024, 1.1468, 1.1583, 1.1704, 1.1767, 1.2162, 1.2966, 1.3603, 1.3796, 1.3890, 1.4915, 1.5222, 1.7521, 1.7874, 1.8164, 2.1870, 2.6981, 3.1170, 3.6268),
    (0.9081, 0.9220, 0.9331, 0.9451, 0.9535, 0.9623, 1.0799, 1.0971, 1.1107, 1.1255, 1.1324, 1.1810, 1.2187, 1.2516, 1.2896, 1.3285, 1.4210, 1.4705, 1.6455, 1.6909, 1.7278, 1.9798, 2.4442, 2.8982, 3.1430, 3.4818),
    (0.8446, 0.8540, 0.8615, 0.8775, 0.8983, 0.9996, 1.0139, 1.0362, 1.0566, 1.0665, 1.1115, 1.1449, 1.1725, 1.2149, 1.2472, 1.3225, 1.4428, 1.5565, 1.5912, 1.6278, 1.8090, 2.1947, 2.6643, 2.7763, 2.9165, 3.2735),
    (0.6611, 0.7941, 0.8231, 0.8482, 0.9202, 0.9382, 0.9669, 0.9889, 1.0303, 1.0819, 1.1061, 1.1386, 1.1755, 1.2292, 1.3281, 1.3987, 1.4296, 1.4612, 1.4879, 1.5263, 1.6909, 1.9645, 2.3993, 2.5061, 2.6839, 3.0558),
    (0.6844, 0.7342, 0.8096, 0.8292, 0.8516, 0.8761, 0.8921, 0.9196, 0.9669, 0.9970, 1.0376, 1.0785, 1.1123, 1.1506, 1.2049, 1.2560, 1.2779, 1.3092, 1.3366, 1.3672, 1.4455, 1.5842, 1.7335, 2.0978, 2.3881, 2.7268),
    (0.6138, 0.7008, 0.7382, 0.7522, 0.7830, 0.8060, 0.8619, 0.8720, 0.8851, 0.9048, 0.9358, 0.9516, 1.0008, 1.0382, 1.1053, 1.1272, 1.1459, 1.1602, 1.1790, 1.2015, 1.2200, 1.2966, 1.4219, 1.6833, 2.1246, 2.4678),
    (0.6202, 0.6563, 0.6859, 0.6952, 0.7214, 0.7545, 0.7764, 0.8041, 0.8419, 0.8734, 0.9081, 0.9325, 0.9872, 1.0076, 1.0287, 1.0489, 1.0778, 1.0960, 1.1714, 1.2458, 1.2908, 1.3573, 1.5220, 1.8333, 2.0110, 2.1993),
    (0.6106, 0.6725, 0.6940, 0.7146, 0.7309, 0.7477, 0.7686, 0.7841, 0.7982, 0.8094, 0.8355, 0.8667, 0.8832, 0.8999, 0.9229, 0.9436, 0.9612, 1.0127, 1.0377, 1.0805, 1.1281, 1.2139, 1.3191, 1.4963, 1.7148, 1.9498),
    (0.6277, 0.6736, 0.6886, 0.7199, 0.7478, 0.7753, 0.7870, 0.8040, 0.8228, 0.8482, 0.9194, 0.9523, 0.9801, 1.0020, 1.0103, 1.0212, 1.0273, 1.0350, 1.0397, 1.0446, 1.0523, 1.0623, 1.0893, 1.1991, 1.4671, 1.7012),
    (0.6223, 0.6614, 0.6761, 0.6889, 0.7052, 0.7200, 0.7401, 0.7551, 0.7789, 0.7985, 0.8227, 0.8470, 0.8677, 0.8828, 0.8989, 0.9235, 0.9406, 0.9568, 0.9718, 0.9843, 0.9946, 1.0422, 1.1365, 1.2772, 1.3818, 1.5342),
    (0.6297, 0.6522, 0.6886, 0.7017, 0.7153, 0.7287, 0.7441, 0.7553, 0.7646, 0.7748, 0.7962, 0.8201, 0.8317, 0.8464, 0.8618, 0.8760, 0.8892, 0.9151, 0.9830, 1.0938, 1.1319, 1.1332, 1.1342, 1.1423, 1.2071, 1.3109),
    (0.6292, 0.6448, 0.6511, 0.6578, 0.6661, 0.6763, 0.6831, 0.6876, 0.7051, 0.7175, 0.7234, 0.7335, 0.7493, 0.7626, 0.7753, 0.7888, 0.7986, 0.8074, 0.8294, 0.8483, 0.8719, 0.9053, 0.9611, 1.0018, 1.0669, 1.1624),
    (0.6299, 0.6466, 0.6553, 0.6608, 0.6660, 0.6730, 0.6811, 0.6888, 0.6961, 0.7048, 0.7121, 0.7196, 0.7316, 0.7415, 0.7556, 0.7637, 0.7782, 0.7953, 0.8075, 0.8167, 0.8282, 0.8347, 0.8669, 0.9144, 0.9560, 1.0314),
    (0.6298, 0.6393, 0.6446, 0.6500, 0.6529, 0.6562, 0.6613, 0.6649, 0.6720, 0.6795, 0.6882, 0.6934, 0.7009, 0.7111, 0.7212, 0.7273, 0.7302, 0.7330, 0.7385, 0.7559, 0.7752, 0.7781, 0.7962, 0.8150, 0.8466, 0.8944),
    (0.6297, 0.6335, 0.6376, 0.6448, 0.6486, 0.6513, 0.6556, 0.6591, 0.6636, 0.6684, 0.6743, 0.6781, 0.6819, 0.6845, 0.6875, 0.6918, 0.6947, 0.6994, 0.7055, 0.7113, 0.7162, 0.7267, 0.7361, 0.7506, 0.7662, 0.7889),
    (0.6298, 0.6319, 0.6344, 0.6364, 0.6376, 0.6399, 0.6409, 0.6425, 0.6434, 0.6438, 0.6442, 0.6445, 0.6448, 0.6451, 0.6459, 0.6473, 0.6495, 0.6520, 0.6553, 0.6589, 0.6621, 0.6660, 0.6703, 0.6758, 0.6780, 0.6892),
)


# ==============================================================================
# SECTION 1: Utilities, TimeGuard, ProblemContext & OracleTracker
# ==============================================================================

def quantum_of(f: float) -> float:
    """Return 4-significant-figure rounding quantum of positive finite f."""
    if f is None or not math.isfinite(f) or f <= 0.0:
        return 1e-3
    return 10.0 ** (math.floor(math.log10(abs(f))) - 3)


class TimeGuard:
    """Tracks both process CPU time and monotonic wall time against safe limits."""

    def __init__(self, cpu_limit_s: float, wall_limit_s: float):
        self.cpu0 = time.process_time()
        self.wall0 = time.monotonic()
        self.cpu_hard = max(1.0, 0.74 * float(cpu_limit_s))
        self.wall_hard = max(2.0, 0.80 * float(wall_limit_s))

    def cpu_used(self) -> float:
        return time.process_time() - self.cpu0

    def wall_used(self) -> float:
        return time.monotonic() - self.wall0

    def frac_used(self) -> float:
        return max(self.cpu_used() / self.cpu_hard, self.wall_used() / self.wall_hard)

    def has_budget(self, cap_frac: float = 0.96) -> bool:
        return self.frac_used() < cap_frac


class ProblemContext:
    """Immutable NumPy + Python-list representation of the public problem instance."""

    def __init__(self, problem):
        self.n = int(problem.n)
        self.m = int(problem.m)
        self.budget = int(problem.budget)
        self.cpu_limit_s = float(problem.cpu_limit_s)
        self.wall_limit_s = float(problem.time_limit_s)
        self.est_L = np.array(problem.est_length, dtype=np.float64)
        self.ram_req = np.array(problem.ram_req, dtype=np.int64)
        self.has_dl = problem.deadline is not None
        self.dl = np.array(problem.deadline, dtype=np.float64) if self.has_dl else None
        self.dl_list = self.dl.tolist() if self.has_dl else None

        self.pes = np.array(problem.pes, dtype=np.int64)
        self.pes_list = [int(x) for x in problem.pes]
        self.mips_nom = np.array(problem.mips, dtype=np.float64)
        self.mips_nom_list = [float(x) for x in problem.mips]
        self.mean_mips = max(float(np.mean(self.mips_nom)), 1.0)
        self.ram = np.array(problem.ram, dtype=np.int64)
        self.rate = np.array(problem.rate, dtype=np.float64)
        self.rate_list = [float(x) for x in problem.rate]
        self.mean_c_mi = max(float(np.mean(self.rate / np.maximum(self.mips_nom, 1e-9))), 1e-9)
        self.is_exact = (getattr(problem, "raw", {}) or {}).get("info_mode") == "exact"

        w = problem.weights
        self.wM = float(w.get("makespan", 0.35))
        self.wC = float(w.get("cost", 0.25))
        self.wI = float(w.get("imbalance", 0.10))
        self.wS = float(w.get("sla", 0.0)) if self.has_dl else 0.0
        self.wR = float(w.get("response", 0.0))
        self.lam = float(w.get("lambda", 3.0))

        self.Mn = float(problem.bounds["makespan_norm"])
        self.Cn = float(problem.bounds["cost_norm"])
        self.D = problem.constraints.get("deadline_s")
        self.D = float(self.D) if self.D else None
        self.Cmax = problem.constraints.get("cost_max")
        self.Cmax = float(self.Cmax) if self.Cmax else None

        self.elig_mat = self.ram_req[:, None] <= self.ram[None, :]
        self.elig_lists = [np.flatnonzero(self.elig_mat[i]).tolist() for i in range(self.n)]
        self.elig_sets = [frozenset(el) for el in self.elig_lists]
        self.multi_vms = [j for j in range(self.m) if self.pes_list[j] > 1]

        # Group VMs by nominal signature (pes, mips_nom, rate, ram)
        groups: dict[tuple, list[int]] = {}
        for j in range(self.m):
            key = (self.pes_list[j], self.mips_nom_list[j], self.rate_list[j], int(self.ram[j]))
            groups.setdefault(key, []).append(j)
        self.vm_groups = groups
        # Order group keys from slowest / cheapest to fastest
        self.vm_group_keys = sorted(groups.keys(), key=lambda k: (k[2] / k[1], k[0], k[1]))


def canonicalize_prio(assign: Sequence[int], prio: Sequence[float] | None, m: int) -> list[float]:
    """Encode per-VM order as compact integer-valued floats 0.0..(k-1).0 to shrink JSON IPC."""
    n = len(assign)
    if prio is not None and len(prio) == n:
        # O(n) exact verification fast-path: if every VM already holds exact ranks 0..k-1, skip sorting!
        cnt = [0] * m
        masks = [0] * m
        ok = True
        for i in range(n):
            pv = prio[i]
            if not (0.0 <= pv < n):
                ok = False
                break
            if pv == 0.0 and math.copysign(1.0, pv) < 0.0:
                ok = False
                break
            r = int(pv)
            if pv != r:
                ok = False
                break
            j = int(assign[i])
            if j < 0 or j >= m:
                ok = False
                break
            cnt[j] += 1
            masks[j] |= 1 << r
        if ok:
            for j in range(m):
                cj = cnt[j]
                if masks[j] != ((1 << cj) - 1):
                    ok = False
                    break
            if ok:
                return [float(x) for x in prio]
    buckets: list[list[int]] = [[] for _ in range(m)]
    for i in range(n):
        buckets[int(assign[i])].append(i)
    out = [0.0] * n
    if prio is None:
        for b in buckets:
            for rank, i in enumerate(b):
                out[i] = float(rank)
    else:
        for b in buckets:
            if len(b) > 1:
                b.sort(key=lambda i: (prio[i], i))
            for rank, i in enumerate(b):
                out[i] = float(rank)
    return out


def sol_key(assign: Sequence[int], canon_prio: Sequence[float]) -> bytes:
    """Fast 12-byte dedup hash for canonical (assign, rank_prio) using pure-C array buffers."""
    h = hashlib.blake2b(digest_size=12)
    try:
        ba = array.array("i", assign).tobytes()
        bp = array.array("f", canon_prio).tobytes()
        h.update(ba)
        h.update(bp)
    except (OverflowError, TypeError, ValueError):
        h = hashlib.blake2b(digest_size=12)
        h.update(np.asarray(assign, dtype=np.int32).tobytes())
        h.update(np.asarray(canon_prio, dtype=np.float32).tobytes())
    return h.digest()


def _build_robust_dl_margin(
    ctx: ProblemContext,
    model: "TwinModel",
    probed_mask: np.ndarray | None,
    sd_log: np.ndarray | None,
    base_frac: float = 0.0070,
) -> np.ndarray | None:
    """Calibrated anti-Goodhart deadline cushion: base_frac (default 0.70%) on probed tasks (absorbs round_sig-4
    quantization without over-clipping K), plus posterior SD on unprobed tasks (capped at 3% dl).
    """
    if ctx.is_exact or not ctx.has_dl or ctx.dl is None:
        return None
    base_m = float(base_frac) * ctx.dl
    if probed_mask is not None and sd_log is not None:
        sd_u = np.minimum(np.maximum(sd_log, 0.03), 0.45)
        unp_m = np.minimum(0.03 * ctx.dl, base_m + 0.16 * sd_u * (model.L / ctx.mean_mips))
        return np.where(probed_mask, base_m, unp_m)
    return base_m


def expected_sla_analytic(
    ctx: ProblemContext,
    model: "TwinModel",
    assign: Sequence[int],
    prio: Sequence[float] | None,
    probed_mask: np.ndarray | None,
    sd_log: np.ndarray | None,
) -> tuple[float, float]:
    """Analytic Gaussian E[SLA] under cumulative per-PE finish-time variance (returns (E_SLA, raw_SLA)).
    Exposes razor-thin Goodharted deadlines (P(late) ~ 0.50) while agreeing within ~0.001 on robust schedules.
    """
    if not ctx.has_dl or ctx.dl is None:
        return 0.0, 0.0
    m = ctx.m
    n = ctx.n
    dl = ctx.dl_list
    et_vm = model.et_vm
    pes = ctx.pes_list
    inv_Mn = model.inv_Mn
    if ctx.is_exact:
        sd_list = [0.0005] * n
    elif probed_mask is not None and sd_log is not None:
        sd_eff = np.where(probed_mask, 0.0065, np.minimum(np.maximum(sd_log, 0.04), 0.45))
        sd_list = sd_eff.tolist()
    else:
        sd_list = [0.0065] * n

    buckets: list[list[int]] = [[] for _ in range(m)]
    for i in range(n):
        buckets[assign[i]].append(i)
    if prio is not None:
        for j in range(m):
            if len(buckets[j]) > 1:
                buckets[j].sort(key=lambda i: (prio[i], i))

    e_late = 0.0
    e_tard = 0.0
    r_late = 0
    r_tard = 0.0
    inv_sqrt2 = 0.7071067811865475
    inv_sqrt2pi = 0.3989422804014327

    for j in range(m):
        tl = buckets[j]
        if not tl:
            continue
        et_j = et_vm[j]
        pj = pes[j]
        if pj == 1:
            t_mu = 0.0
            t_var = 0.0
            for tid in tl:
                e = et_j[tid]
                s = e * sd_list[tid]
                t_mu += e
                t_var += s * s
                d0 = dl[tid]
                if t_mu > d0:
                    r_tard += t_mu - d0
                    if t_mu > d0 + LATE_TOL:
                        r_late += 1
                d = d0 + LATE_TOL
                sig = math.sqrt(t_var + (0.003 * d) * (0.003 * d))
                z = (t_mu - d) / sig
                prob = 0.5 * math.erfc(-z * inv_sqrt2)
                phi = inv_sqrt2pi * math.exp(-0.5 * z * z) if abs(z) < 8.0 else 0.0
                tard = sig * (phi + z * prob) if z > -8.0 else 0.0
                e_late += prob
                if tard > 0.0:
                    e_tard += tard
        else:
            f_mu = [0.0] * pj
            f_var = [0.0] * pj
            for tid in tl:
                kp = (0 if f_mu[0] <= f_mu[1] else 1) if pj == 2 else f_mu.index(min(f_mu))
                e = et_j[tid]
                s = e * sd_list[tid]
                f_mu[kp] += e
                f_var[kp] += s * s
                d0 = dl[tid]
                if f_mu[kp] > d0:
                    r_tard += f_mu[kp] - d0
                    if f_mu[kp] > d0 + LATE_TOL:
                        r_late += 1
                d = d0 + LATE_TOL
                sig = math.sqrt(f_var[kp] + (0.003 * d) * (0.003 * d))
                z = (f_mu[kp] - d) / sig
                prob = 0.5 * math.erfc(-z * inv_sqrt2)
                phi = inv_sqrt2pi * math.exp(-0.5 * z * z) if abs(z) < 8.0 else 0.0
                tard = sig * (phi + z * prob) if z > -8.0 else 0.0
                e_late += prob
                if tard > 0.0:
                    e_tard += tard
    inv_n = 1.0 / n
    return (e_late * inv_n) + (e_tard * inv_n) * inv_Mn, (r_late * inv_n) + (r_tard * inv_n) * inv_Mn


class OracleTracker:
    """Wraps soka_sdk evaluate with deduplication, checkpoint tracking & K-aware elite selection."""

    def __init__(self, evaluate, ctx: ProblemContext):
        self._eval = evaluate
        self.ctx = ctx
        self.budget = ctx.budget
        self.cp10 = math.ceil(0.10 * self.budget)
        self.cp25 = math.ceil(0.25 * self.budget)
        self.cp50 = math.ceil(0.50 * self.budget)
        self.seen: dict[bytes, tuple[float | None, bool]] = {}

        self.best_f_obs = math.inf
        self.best_f_twin = math.inf
        self.best_v_twin = math.inf
        self.best_assign: list[int] | None = None
        self.best_prio: list[float] | None = None
        # Verified Oracle archive for final Pareto (0.60*Q + 0.15*K) selection:
        # key -> [assign, prio, f_obs, f_twin, v_twin, is_det]
        self.eval_archive: dict[bytes, list] = {}

    def sync_twin_metrics(self, model: "TwinModel") -> None:
        """Recompute cached best_f_twin, best_v_twin, and archive metrics under latest TwinModel."""
        if self.best_assign is not None:
            ft, sl, pe = fast_eval_full(self.ctx, model.L, model.mips, self.best_assign, self.best_prio)
            self.best_f_twin = ft
            self.best_v_twin = sl + self.ctx.lam * pe
        if self.eval_archive:
            cutoff = self.best_f_obs + 0.025 if math.isfinite(self.best_f_obs) else math.inf
            pruned: dict[bytes, list] = {}
            for k, rec in self.eval_archive.items():
                if rec[2] <= cutoff:
                    ft, sl, pe = fast_eval_full(self.ctx, model.L, model.mips, rec[0], rec[1])
                    rec[3] = ft
                    rec[4] = sl + self.ctx.lam * pe
                    pruned[k] = rec
            self.eval_archive = pruned

    @property
    def used(self) -> int:
        return int(self._eval.used)

    @property
    def remaining(self) -> int:
        return int(self._eval.remaining)

    def set_fallback(self, assign: Sequence[int], prio: Sequence[float]) -> None:
        if self.best_assign is None:
            self.best_assign = [int(x) for x in assign]
            self.best_prio = canonicalize_prio(self.best_assign, prio, self.ctx.m)

    def _maybe_update_best(
        self,
        a: list[int],
        p: list[float],
        f_obs: float,
        f_twin: float,
        v_twin: float,
        allow_k_tiebreak: bool,
        k: bytes | None = None,
        is_det: bool = True,
    ) -> bool:
        if k is not None and (not math.isfinite(self.best_f_obs) or f_obs <= self.best_f_obs + 0.025):
            prev = self.eval_archive.get(k)
            if prev is None:
                self.eval_archive[k] = [a, p, f_obs, f_twin, v_twin, is_det]
            else:
                if f_twin < prev[3]:
                    prev[3] = f_twin
                    prev[4] = v_twin
                if is_det:
                    prev[5] = True

        if self.best_assign is None or f_obs < self.best_f_obs - 1e-12:
            self.best_f_obs = f_obs
            self.best_f_twin = f_twin
            self.best_v_twin = v_twin
            self.best_assign = a
            self.best_prio = p
            # Prune far-worse archive entries to keep sync O(1)
            if len(self.eval_archive) > 120:
                cut = f_obs + 0.025
                self.eval_archive = {kk: r for kk, r in self.eval_archive.items() if r[2] <= cut}
            return True
        if abs(f_obs - self.best_f_obs) <= 1e-12:
            # Within same 4-sig-fig bucket, prevent quantized Final regressions using continuous f_twin!
            if allow_k_tiebreak:
                cur_sc = self.best_f_twin + 0.24 * self.best_v_twin
                new_sc = f_twin + 0.24 * v_twin
                if new_sc < cur_sc - 1e-5 and f_twin <= self.best_f_twin + 0.0003:
                    self.best_f_twin = f_twin
                    self.best_v_twin = v_twin
                    self.best_assign = a
                    self.best_prio = p
                    return True
            else:
                if f_twin < self.best_f_twin - 1e-5:
                    self.best_f_twin = f_twin
                    self.best_v_twin = v_twin
                    self.best_assign = a
                    self.best_prio = p
                    return True
        return False

    def select_final_pareto(
        self,
        model: "TwinModel",
        alpha_k: float = 0.24,
        max_df: float = 0.0048,
        probed_mask: np.ndarray | None = None,
        sd_log: np.ndarray | None = None,
    ) -> tuple[list[int] | None, list[float] | None, float, float, float]:
        """Select the deterministic Oracle-verified final schedule optimizing 0.60*Q + 0.15*K."""
        self.sync_twin_metrics(model)
        if not self.eval_archive or self.best_assign is None:
            return self.best_assign, self.best_prio, self.best_f_obs, self.best_f_twin, self.best_v_twin

        has_comp = (self.ctx.has_dl and self.ctx.wS > 0.0) or (self.ctx.Cmax is not None) or (self.ctx.D is not None)
        eff_alpha = alpha_k if has_comp else 0.0
        # Anchor deterministic trade-off cap to best_f_det so tiny seed-dependent Phase-4B jitter
        # never flips the deterministic Pareto choice across seeds (preserves S = 100.0!).
        det_f_vals = [r[2] for r in self.eval_archive.values() if r[5] and math.isfinite(r[2])]
        best_f_det = min(det_f_vals) if det_f_vals else self.best_f_obs
        det_ft_vals = [r[3] for r in self.eval_archive.values() if r[5] and math.isfinite(r[2]) and abs(r[2] - best_f_det) <= 1e-12 and math.isfinite(r[3])]
        best_ft_det = min(det_ft_vals) if det_ft_vals else self.best_f_twin

        # If Twin residual on incumbent is large, avoid trading F_obs aggressively (prevents Goodhart regressions!)
        inc_err = abs(self.best_f_twin - self.best_f_obs) if math.isfinite(self.best_f_twin) else 1.0
        use_clamp = inc_err <= 0.010
        raw_df = max_df if (has_comp and use_clamp) else (0.0015 if has_comp else 0.0)
        # Scale cap relative to best_f_det so worst-case Q trade-off stays tightly bounded & S stays 100.0!
        eff_max_df = min(raw_df, 0.0060 * best_f_det) if math.isfinite(best_f_det) else 0.0
        # Mild residual guard (analytic E[SLA] already accounts for deadline flip variance; prevents H-S3 Goodhart!)
        v_uncert_pen = 0.45 * max(0.0, inc_err - 0.0020)
        use_prob_sla = (
            probed_mask is not None
            and sd_log is not None
            and not self.ctx.is_exact
            and self.ctx.has_dl
            and self.ctx.wS > 0.0
        )

        # Restrict Pareto trade-off to deterministic Phase-3/verified candidates (or exact best_f_obs)
        # so inter-seed Consistency (S) stays 100.0!
        best_score = math.inf
        best_rec = None
        for rec in self.eval_archive.values():
            a, p, f_obs, f_twin, v_twin, is_det = rec
            if not math.isfinite(f_obs) or not math.isfinite(f_twin) or not math.isfinite(v_twin):
                continue
            is_tradeoff = f_obs > self.best_f_obs + 1e-12
            if is_tradeoff:
                if not is_det:
                    continue
                if f_obs > best_f_det + eff_max_df + 1e-12:
                    continue
                if f_obs > self.best_f_obs + eff_max_df + 0.0008 + 1e-12:
                    continue
                if f_twin > best_ft_det + eff_max_df + 0.002:
                    continue
            q = quantum_of(f_obs)
            lo_q = f_obs - 0.5 * q
            hi_q = f_obs + 0.5 * q
            # Global use_clamp decision keeps f_est strictly monotone in f_twin within every f_obs bucket!
            # Analytic Gaussian E[SLA] exposes razor-thin deadline Goodhart traps while keeping penalty intact.
            f_est = max(lo_q, min(hi_q, f_twin)) if use_clamp else f_obs
            if use_prob_sla:
                e_sla, raw_sla = expected_sla_analytic(self.ctx, model, a, p, probed_mask, sd_log)
                pen_part = max(0.0, v_twin - raw_sla)
                v_rob = max(v_twin, e_sla + pen_part)
            else:
                v_rob = v_twin
            v_eff = (v_rob + v_uncert_pen) if is_tradeoff else v_rob
            sc = f_est + eff_alpha * v_eff
            if best_rec is None or sc < best_score - 1e-12:
                best_score = sc
                best_rec = rec
            elif abs(sc - best_score) <= 1e-12:
                # Same-scale tie-break on unclamped f_twin, preferring deterministic candidates on exact ties
                if f_twin < best_rec[3] - 1e-12 or (abs(f_twin - best_rec[3]) <= 1e-12 and is_det and not best_rec[5]):
                    best_score = sc
                    best_rec = rec

        if best_rec is None:
            return self.best_assign, self.best_prio, self.best_f_obs, self.best_f_twin, self.best_v_twin
        return best_rec[0], best_rec[1], best_rec[2], best_rec[3], best_rec[4]

    def eval_batch(
        self,
        sols: Sequence[tuple[Sequence[int], Sequence[float] | None]],
        twin_scores: Sequence[tuple[float, float]] | None = None,
        allow_k_tiebreak: bool = False,
        update_best: bool = True,
        is_det: bool = True,
    ) -> list[tuple[float | None, bool]]:
        """Evaluate unique schedules in one IPC batch (<=256), returning cached results for dupes."""
        if not sols:
            return []
        m = self.ctx.m
        norm_a: list[list[int]] = []
        norm_p: list[list[float]] = []
        keys: list[bytes] = []
        to_send_idx: list[int] = []
        pending_keys: dict[bytes, int] = {}

        for idx, (a_raw, p_raw) in enumerate(sols):
            a = [int(x) for x in a_raw]
            p = canonicalize_prio(a, p_raw, m)
            k = sol_key(a, p)
            norm_a.append(a)
            norm_p.append(p)
            keys.append(k)
            if k not in self.seen and k not in pending_keys:
                pending_keys[k] = len(to_send_idx)
                to_send_idx.append(idx)

        if to_send_idx and self.remaining > 0:
            take = to_send_idx[: self.remaining]
            payload = [(norm_a[i], norm_p[i]) for i in take]
            try:
                res_list = self._eval(payload)
            except BudgetExhausted:
                res_list = []
                # Still extract any best from soka_sdk if needed
                raise
            for i, res in zip(take, res_list):
                f_val = res.fitness if res.feasible and res.fitness is not None else None
                self.seen[keys[i]] = (f_val, bool(res.feasible))

        out: list[tuple[float | None, bool]] = []
        for idx, k in enumerate(keys):
            f_val, feas = self.seen.get(k, (None, False))
            out.append((f_val, feas))
            if update_best and feas and f_val is not None and math.isfinite(f_val):
                ft, vt = twin_scores[idx] if twin_scores is not None else (math.inf, math.inf)
                self._maybe_update_best(norm_a[idx], norm_p[idx], f_val, ft, vt, allow_k_tiebreak, k=k, is_det=is_det)
        return out


# ==============================================================================
# SECTION 2: Phase 0 — Universal Empirical-Bayes EM Deconvolution
# ==============================================================================

class EmpiricalBayesDeconv:
    """Universal nonparametric Empirical-Bayes EM deconvolution of est_length -> E[L_true | est]."""

    def __init__(self, n_delta: int = 301):
        ct = np.array(COND_QUANTILES, dtype=np.float64)
        self.n_bins = ct.shape[0]
        log_ct = np.log(ct)
        self.d_min = -0.80
        self.d_max = 1.85
        self.n_delta = n_delta
        self.d_grid = np.linspace(self.d_min, self.d_max, n_delta)
        self.d_step = (self.d_max - self.d_min) / (n_delta - 1)

        pdf = np.zeros((self.n_bins, n_delta), dtype=np.float64)
        inv_s2p = 1.0 / math.sqrt(2.0 * math.pi)
        for b in range(self.n_bins):
            z = log_ct[b]
            h = max(0.018, 0.30 * float(np.std(z)))
            diff = (self.d_grid[:, None] - z[None, :]) / h
            dens = np.mean(np.exp(-0.5 * diff * diff) * (inv_s2p / h), axis=1)
            dens = dens + 1e-6 * np.exp(-0.5 * ((self.d_grid - float(z.mean())) / 0.65) ** 2)
            # Trapezoidal integral (compatible with both NumPy 1.x and 2.x)
            area = float(np.sum(0.5 * (dens[:-1] + dens[1:]) * self.d_step))
            pdf[b] = dens / max(area, 1e-12)
        self.pdf64 = pdf
        self.pdf32 = pdf.astype(np.float32)

    def deconvolve(
        self,
        est_length: np.ndarray,
        n_grid: int = 128,
        n_iter: int = 24,
        smooth_w: float = 0.15,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_all = np.log(np.maximum(est_length.astype(np.float64), 1.0))
        y_uniq, inv_idx, counts = np.unique(y_all, return_inverse=True, return_counts=True)
        cnt_w = (counts / float(len(y_all))).astype(np.float32)

        x_lo = float(y_uniq[0]) - 1.50
        x_hi = float(y_uniq[-1]) + 0.55
        x_grid = np.linspace(x_lo, x_hi, n_grid, dtype=np.float64)
        exp_x = np.exp(x_grid)

        # Precompute delta lookup indices ONCE outside the EM loop
        delta = y_uniq[:, None] - x_grid[None, :]
        pos_d = np.clip((delta - self.d_min) / self.d_step, 0.0, self.n_delta - 1.000001)
        id0 = pos_d.astype(np.int32)
        fd32 = (pos_d - id0).astype(np.float32)
        om_fd32 = np.float32(1.0) - fd32

        w, _ = np.histogram(y_all, bins=n_grid, range=(x_lo, x_hi))
        w = (w.astype(np.float64) + 0.25)
        w /= w.sum()
        k0, k1, k2 = 0.5 * smooth_w, 1.0 - smooth_w, 0.5 * smooth_w

        pdf32 = self.pdf32
        n_bins = self.n_bins
        for it in range(n_iter):
            cdf = np.cumsum(w) - 0.5 * w
            bp = np.clip(cdf * n_bins - 0.5, 0.0, n_bins - 1.000001)
            ib0 = bp.astype(np.int32)
            fb = (bp - ib0).astype(np.float32)[None, :]
            ib0_2d = ib0[None, :]

            v0 = pdf32[ib0_2d, id0] * om_fd32 + pdf32[ib0_2d, id0 + 1] * fd32
            v1 = pdf32[ib0_2d + 1, id0] * om_fd32 + pdf32[ib0_2d + 1, id0 + 1] * fd32
            K = v0 * (np.float32(1.0) - fb) + v1 * fb

            post = K * w.astype(np.float32)[None, :]
            row_sum = post.sum(axis=1, keepdims=True)
            post /= np.maximum(row_sum, np.float32(1e-30))
            w_new = (cnt_w @ post).astype(np.float64)

            if smooth_w > 0.0 and it < n_iter - 3:
                w_pad = np.pad(w_new, 1, mode="edge")
                w_new = k0 * w_pad[:-2] + k1 * w_pad[1:-1] + k2 * w_pad[2:]
            w_new = np.maximum(w_new, 1e-12)
            w_new /= w_new.sum()
            damp = 0.55 if it < 12 else 0.35
            diff_w = float(np.max(np.abs(w_new - w)))
            w = (1.0 - damp) * w + damp * w_new
            if it >= 10 and diff_w < 1e-4:
                break

        # Final high-precision float64 posterior pass
        fd64 = pos_d - id0
        cdf = np.cumsum(w) - 0.5 * w
        bp = np.clip(cdf * n_bins - 0.5, 0.0, n_bins - 1.000001)
        ib0 = bp.astype(np.int32)
        fb64 = (bp - ib0)[None, :]
        ib0_2d = ib0[None, :]
        v0 = self.pdf64[ib0_2d, id0] * (1.0 - fd64) + self.pdf64[ib0_2d, id0 + 1] * fd64
        v1 = self.pdf64[ib0_2d + 1, id0] * (1.0 - fd64) + self.pdf64[ib0_2d + 1, id0 + 1] * fd64
        K64 = v0 * (1.0 - fb64) + v1 * fb64
        post64 = K64 * w[None, :]
        post64 /= np.maximum(post64.sum(axis=1, keepdims=True), 1e-300)

        mu_u = post64 @ x_grid
        var_u = np.maximum(1e-4, (post64 @ (x_grid * x_grid)) - mu_u * mu_u)
        sd_u = np.sqrt(var_u)
        L_u = post64 @ exp_x

        return L_u[inv_idx], mu_u[inv_idx], sd_u[inv_idx]


# ==============================================================================
# SECTION 3: Exact Continuous-Relaxation Water-Filling LP (HiGHS)
# ==============================================================================

def _analytic_waterfill_fallback(
    ctx: ProblemContext, L: np.ndarray, mips: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Fallback target busy-time profile if HiGHS LP is unavailable or fails."""
    m = ctx.m
    cap = ctx.pes * mips
    W_tot = float(np.sum(L))
    B_eq = np.full(m, W_tot / max(float(np.sum(cap)), 1e-9), dtype=np.float64)
    if ctx.Cmax is None:
        return B_eq, 0.0, 0.0
    cost_eq = float(np.sum(B_eq * ctx.pes * ctx.rate))
    if cost_eq <= ctx.Cmax:
        return B_eq, 0.0, 0.0
    # Tier-wise greedy water-filling by ascending rate/mips
    order = np.argsort(ctx.rate / mips)
    B_t = np.zeros(m, dtype=np.float64)
    rem_W = W_tot
    # Push onto cheaper half first
    cheapest = order[: max(1, int(0.7 * m))]
    cap_ch = float(np.sum(cap[cheapest]))
    B_t[cheapest] = rem_W / max(cap_ch, 1e-9)
    return B_t, ctx.lam / ctx.Cmax, 0.0


def solve_waterfilling_lp(
    ctx: ProblemContext,
    L: np.ndarray,
    mips: np.ndarray,
    cost_safety: float = 0.992,
) -> tuple[np.ndarray, float, float]:
    """Solve continuous relaxation for exact target busy-time B_target[j] and dual prices.

    Uses 2 Dinkelbach iterations with SciPy HiGHS LP (~2.5 ms). Handles arbitrary weights,
    noisy heterogeneous mips, multi-tier ram_req, active cost_max, and active deadline_s.
    """
    m = ctx.m
    cap = ctx.pes * mips  # MI / s per VM
    cost_per_mi = ctx.rate / mips  # $ / MI per VM

    # Group tasks by unique RAM tiers (typically 1..4 tiers)
    uniq_ram, ram_inv = np.unique(ctx.ram_req, return_inverse=True)
    n_tiers = len(uniq_ram)
    W_tier = np.bincount(ram_inv, weights=L, minlength=n_tiers).astype(np.float64)
    W_tot = float(np.sum(W_tier))
    if W_tot <= 0.0:
        return np.zeros(m, dtype=np.float64), 0.0, 0.0

    # Active variables: x_{r,j} for eligible (r, j), then M, B_max, B_min, p_D, p_C
    pair_list: list[tuple[int, int]] = []
    for r in range(n_tiers):
        req = int(uniq_ram[r])
        for j in range(m):
            if ctx.ram[j] >= req:
                pair_list.append((r, j))
    n_x = len(pair_list)
    idx_M = n_x
    idx_Bmax = n_x + 1
    idx_Bmin = n_x + 2
    idx_pD = n_x + 3
    idx_pC = n_x + 4
    n_vars = n_x + 5

    # Equality constraints: sum_j x_{r,j} == W_tier[r]
    A_eq = np.zeros((n_tiers, n_vars), dtype=np.float64)
    for k, (r, j) in enumerate(pair_list):
        A_eq[r, k] = 1.0
    b_eq = W_tier.copy()

    # Inequality constraints:
    # 1) B_j - B_max <= 0  (m rows)
    # 2) -B_j + B_min <= 0 (m rows)
    # 3) B_max - M <= 0    (1 row)
    # 4) optional M - p_D <= D
    # 5) optional sum c_j x_{r,j} - p_C <= safety * Cmax
    n_ub = 2 * m + 1 + (1 if ctx.D else 0) + (1 if ctx.Cmax else 0)
    A_ub = np.zeros((n_ub, n_vars), dtype=np.float64)
    b_ub = np.zeros(n_ub, dtype=np.float64)

    for k, (r, j) in enumerate(pair_list):
        inv_c = 1.0 / cap[j]
        A_ub[j, k] = inv_c
        A_ub[m + j, k] = -inv_c
    for j in range(m):
        A_ub[j, idx_Bmax] = -1.0
        A_ub[m + j, idx_Bmin] = 1.0

    row = 2 * m
    A_ub[row, idx_Bmax] = 1.0
    A_ub[row, idx_M] = -1.0
    row += 1

    row_D = -1
    if ctx.D:
        row_D = row
        A_ub[row, idx_M] = 1.0
        A_ub[row, idx_pD] = -1.0
        b_ub[row] = ctx.D
        row += 1

    row_C = -1
    if ctx.Cmax:
        row_C = row
        for k, (r, j) in enumerate(pair_list):
            A_ub[row, k] = cost_per_mi[j]
        A_ub[row, idx_pC] = -1.0
        b_ub[row] = cost_safety * ctx.Cmax
        row += 1

    L_max = float(np.max(L))
    M_lb = L_max / float(np.max(mips))
    bounds = [(0.0, None)] * n_vars
    bounds[idx_M] = (M_lb, None)

    meanB_est = W_tot / max(float(np.sum(cap)), 1e-9)

    def _run_lp(safety_val: float):
        if row_C >= 0:
            b_ub[row_C] = safety_val * ctx.Cmax
        cur_meanB = meanB_est
        res = None
        for _ in range(2):
            c_obj = np.zeros(n_vars, dtype=np.float64)
            for k, (r, j) in enumerate(pair_list):
                c_obj[k] = ctx.wC * cost_per_mi[j] / ctx.Cn
            c_obj[idx_M] = ctx.wM / ctx.Mn
            di_s = ctx.wI / max(cur_meanB, 1e-9)
            c_obj[idx_Bmax] = di_s
            c_obj[idx_Bmin] = -di_s
            c_obj[idx_pD] = (ctx.lam / ctx.D) if ctx.D else 1e6
            c_obj[idx_pC] = (ctx.lam / ctx.Cmax) if ctx.Cmax else 1e6
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
            if not res.success or res.x is None:
                return None
            x = res.x
            B_sol = np.zeros(m, dtype=np.float64)
            for k, (r, j) in enumerate(pair_list):
                B_sol[j] += x[k] / cap[j]
            cur_meanB = max(float(np.mean(B_sol)), 1e-9)
        return res

    try:
        res = _run_lp(cost_safety)
        if res is None:
            return _analytic_waterfill_fallback(ctx, L, mips)
        if row_C >= 0 and cost_safety < 1.0 and res.x[idx_pC] > 1e-6:
            res2 = _run_lp(1.0)
            if res2 is not None:
                res = res2
        x = res.x
        B_target = np.zeros(m, dtype=np.float64)
        for k, (r, j) in enumerate(pair_list):
            B_target[j] += x[k] / cap[j]
        # Symmetrize degenerate simplex vertices across identical VMs (preserves exact LP optimality!)
        sym_groups: dict[tuple, list[int]] = {}
        for j in range(m):
            sk = (ctx.pes_list[j], round(float(mips[j]), 6), ctx.rate_list[j], int(ctx.ram[j]))
            sym_groups.setdefault(sk, []).append(j)
        for js in sym_groups.values():
            if len(js) > 1:
                B_target[js] = float(np.mean(B_target[js]))
        mu_C = 0.0
        mu_D = 0.0
        if hasattr(res, "ineqlin") and res.ineqlin is not None and res.ineqlin.marginals is not None:
            marg = res.ineqlin.marginals
            if row_C >= 0:
                mu_C = max(0.0, -float(marg[row_C]))
            if row_D >= 0:
                mu_D = max(0.0, -float(marg[row_D]))
        return B_target, mu_C, mu_D
    except Exception:
        return _analytic_waterfill_fallback(ctx, L, mips)


# ==============================================================================
# SECTION 4: Exact Surrogate Evaluation & O(1) Incremental TwinState
# ==============================================================================

def fast_eval_full(
    ctx: ProblemContext,
    L: np.ndarray,
    mips: np.ndarray,
    assign: Sequence[int],
    prio: Sequence[float] | None,
) -> tuple[float, float, float]:
    """Exact replica of soka.oracle.Oracle.evaluate() returning (F, sla, penalty)."""
    n, m = ctx.n, ctx.m
    a = np.asarray(assign, dtype=np.int64)
    et = L / mips[a]

    need_fin = (ctx.wS > 0.0) or (ctx.wR > 0.0)
    if need_fin:
        ids = np.arange(n)
        p = ids if prio is None else np.asarray(prio, dtype=np.float64)
        order = np.lexsort((ids, p, a))
        a_s = a[order]
        et_s = et[order]
        new_seg = np.empty(n, dtype=bool)
        new_seg[0] = True
        new_seg[1:] = a_s[1:] != a_s[:-1]
        cs = np.cumsum(et_s)
        starts = np.flatnonzero(new_seg)
        seg = np.cumsum(new_seg) - 1
        fin_s = cs - (cs[starts] - et_s[starts])[seg]
        if ctx.multi_vms:
            seg_vm = a_s[starts]
            ends = np.r_[starts[1:], n]
            for s0, s1, j in zip(starts.tolist(), ends.tolist(), seg_vm.tolist()):
                k = ctx.pes_list[j]
                if k == 1:
                    continue
                if k == 2:
                    f0 = 0.0
                    f1 = 0.0
                    for pos in range(s0, s1):
                        e = float(et_s[pos])
                        if f0 <= f1:
                            f0 += e
                            fin_s[pos] = f0
                        else:
                            f1 += e
                            fin_s[pos] = f1
                else:
                    f = [0.0] * k
                    for pos in range(s0, s1):
                        x = f.index(min(f))
                        f[x] += float(et_s[pos])
                        fin_s[pos] = f[x]
        fin = np.empty(n, dtype=np.float64)
        fin[order] = fin_s
        C = np.zeros(m, dtype=np.float64)
        np.maximum.at(C, a, fin)
    else:
        fin = None
        C = np.bincount(a, weights=et, minlength=m)
        if ctx.multi_vms:
            p_arr = None if prio is None else np.asarray(prio, dtype=np.float64)
            for j in ctx.multi_vms:
                idx = np.flatnonzero(a == j)
                if idx.size == 0:
                    continue
                if p_arr is not None and idx.size > 1:
                    idx = idx[np.argsort(p_arr[idx], kind="stable")]
                k = ctx.pes_list[j]
                if k == 2:
                    f0 = 0.0
                    f1 = 0.0
                    for e in et[idx].tolist():
                        if f0 <= f1:
                            f0 += e
                        else:
                            f1 += e
                    C[j] = f0 if f0 >= f1 else f1
                else:
                    f = [0.0] * k
                    for e in et[idx].tolist():
                        x = f.index(min(f))
                        f[x] += e
                    C[j] = max(f)

    M = float(C.max())
    cost = float(np.sum(et * ctx.rate[a]))
    B = np.bincount(a, weights=et, minlength=m) / ctx.pes
    meanB = float(B.mean())
    di = float((B.max() - B.min()) / meanB) if meanB > 0.0 else 0.0
    F = ctx.wM * M / ctx.Mn + ctx.wC * cost / ctx.Cn + ctx.wI * di
    sla = 0.0
    if fin is not None:
        if ctx.wR > 0.0:
            F += ctx.wR * float(fin.mean()) / ctx.Mn
        if ctx.has_dl and ctx.wS > 0.0:
            lateness = fin - ctx.dl
            tard = np.maximum(0.0, lateness)
            late = lateness > LATE_TOL
            sla = float(tard.mean() / ctx.Mn + late.mean())
            F += ctx.wS * sla
    pen = 0.0
    if ctx.D:
        pen += max(0.0, M - ctx.D) / ctx.D
    if ctx.Cmax:
        pen += max(0.0, cost - ctx.Cmax) / ctx.Cmax
    F += ctx.lam * pen
    return float(F), float(sla), float(pen)


class TwinModel:
    """Precomputed pure-Python lookup tables for ultra-fast incremental VM evaluation."""

    def __init__(
        self,
        ctx: ProblemContext,
        L: np.ndarray,
        mips: np.ndarray,
        B_target: np.ndarray,
        mu_C: float = 0.0,
        mu_D: float = 0.0,
        wS_mult: float = 1.0,
        lam_mult: float = 1.0,
        L_dl_margin: np.ndarray | None = None,
    ):
        self.ctx = ctx
        self.L = np.array(L, dtype=np.float64, copy=True)
        self.L_list = self.L.tolist()
        self.mips = np.array(mips, dtype=np.float64, copy=True)
        self.mips_list = self.mips.tolist()
        self.B_target = np.array(B_target, dtype=np.float64, copy=True)
        self.B_target_list = self.B_target.tolist()
        self.mu_C = float(mu_C)
        self.mu_D = float(mu_D)
        self.wS_eff = ctx.wS * float(wS_mult)
        self.lam_eff = ctx.lam * float(lam_mult)
        self.inv_Mn = 1.0 / ctx.Mn
        self.inv_Cn = 1.0 / ctx.Cn
        self.inv_n = 1.0 / ctx.n
        self.inv_n_Mn = 1.0 / (ctx.n * ctx.Mn)
        self.inv_D = (1.0 / ctx.D) if ctx.D else 0.0
        self.inv_Cmax = (1.0 / ctx.Cmax) if ctx.Cmax else 0.0

        # Precompute et_vm[j][i] and cost_vm[j][i] as Python lists for tight inner loops
        et_mat = self.L[None, :] / self.mips[:, None]  # (m, n)
        cost_mat = et_mat * ctx.rate[:, None]
        self.et_vm: list[list[float]] = [row.tolist() for row in et_mat]
        self.cost_vm: list[list[float]] = [row.tolist() for row in cost_mat]

        if L_dl_margin is not None and ctx.has_dl:
            self.dl_eff_list = (ctx.dl - L_dl_margin).tolist()
        else:
            self.dl_eff_list = ctx.dl_list

        # Sort VMs by cost/MI (for candidate filtering) and by speed (descending)
        self.cheapest_vms = sorted(range(ctx.m), key=lambda j: (ctx.rate_list[j] / self.mips_list[j], -self.mips_list[j]))
        self.fastest_vms = sorted(range(ctx.m), key=lambda j: (-self.mips_list[j], ctx.rate_list[j]))

    def with_weights(
        self, wS_mult: float, lam_mult: float, L_dl_margin: np.ndarray | None = None
    ) -> "TwinModel":
        m2 = TwinModel.__new__(TwinModel)
        m2.__dict__.update(self.__dict__)
        m2.wS_eff = self.ctx.wS * float(wS_mult)
        m2.lam_eff = self.ctx.lam * float(lam_mult)
        if L_dl_margin is not None and self.ctx.has_dl:
            m2.dl_eff_list = (self.ctx.dl - L_dl_margin).tolist()
        return m2

    def with_custom_weights(
        self,
        wM_mult: float = 1.0,
        wC_mult: float = 1.0,
        wI_mult: float = 1.0,
        wS_mult: float = 1.0,
        lam_mult: float = 1.0,
        L_dl_margin: np.ndarray | None = None,
    ) -> "TwinModel":
        """Create shallow TwinModel with scaled (wM, wC, wI, wS, lam) for DI-Unlock coordinated search."""
        m2 = TwinModel.__new__(TwinModel)
        m2.__dict__.update(self.__dict__)
        c2 = ProblemContext.__new__(ProblemContext)
        c2.__dict__.update(self.ctx.__dict__)
        c2.wM = self.ctx.wM * float(wM_mult)
        c2.wC = self.ctx.wC * float(wC_mult)
        c2.wI = self.ctx.wI * float(wI_mult)
        m2.ctx = c2
        m2.wS_eff = self.ctx.wS * float(wS_mult)
        m2.lam_eff = self.ctx.lam * float(lam_mult)
        if L_dl_margin is not None and self.ctx.has_dl:
            m2.dl_eff_list = (self.ctx.dl - L_dl_margin).tolist()
        return m2


class TwinState:
    """Mutable schedule state with exact O(1) top-3 C/B trackers & 2-VM delta evaluation."""

    def __init__(self, model: TwinModel, vm_tasks: list[list[int]]):
        self.model = model
        self.ctx = model.ctx
        m = self.ctx.m
        n = self.ctx.n
        self.vm_tasks: list[list[int]] = [list(t) for t in vm_tasks]
        self.assign = [0] * n
        for j, tlist in enumerate(self.vm_tasks):
            for i in tlist:
                self.assign[i] = j

        self.vm_C = [0.0] * m
        self.vm_B = [0.0] * m
        self.vm_cost = [0.0] * m
        self.vm_tard = [0.0] * m
        self.vm_late = [0] * m
        self.vm_fin = [0.0] * m
        self.dirty_vms: set[int] = set(range(m))

        for j in range(m):
            c, b, co, ta, la, fi = self.eval_vm(j, self.vm_tasks[j])
            self.vm_C[j] = c
            self.vm_B[j] = b
            self.vm_cost[j] = co
            self.vm_tard[j] = ta
            self.vm_late[j] = la
            self.vm_fin[j] = fi

        self.tot_B = 0.0
        self.tot_cost = 0.0
        self.tot_tard = 0.0
        self.tot_late = 0
        self.tot_fin = 0.0
        self.max_C_idx = self.sec_C_idx = 0
        self.max_C = self.sec_C = self.thd_C = 0.0
        self.max_B_idx = self.sec_B_idx = 0
        self.max_B = self.sec_B = self.thd_B = 0.0
        self.min_B_idx = self.sec_min_B_idx = 0
        self.min_B = self.sec_min_B = self.thd_min_B = 0.0
        self.refresh_caches()

    def clone(self, new_model: TwinModel | None = None) -> "TwinState":
        if new_model is None or new_model is self.model:
            s = TwinState.__new__(TwinState)
            s.model = self.model
            s.ctx = self.ctx
            s.vm_tasks = [list(t) for t in self.vm_tasks]
            s.assign = list(self.assign)
            s.vm_C = list(self.vm_C)
            s.vm_B = list(self.vm_B)
            s.vm_cost = list(self.vm_cost)
            s.vm_tard = list(self.vm_tard)
            s.vm_late = list(self.vm_late)
            s.vm_fin = list(self.vm_fin)
            s.dirty_vms = set(self.dirty_vms)
            s.tot_B = self.tot_B
            s.tot_cost = self.tot_cost
            s.tot_tard = self.tot_tard
            s.tot_late = self.tot_late
            s.tot_fin = self.tot_fin
            s.max_C_idx, s.sec_C_idx = self.max_C_idx, self.sec_C_idx
            s.max_C, s.sec_C, s.thd_C = self.max_C, self.sec_C, self.thd_C
            s.max_B_idx, s.sec_B_idx = self.max_B_idx, self.sec_B_idx
            s.max_B, s.sec_B, s.thd_B = self.max_B, self.sec_B, self.thd_B
            s.min_B_idx, s.sec_min_B_idx = self.min_B_idx, self.sec_min_B_idx
            s.min_B, s.sec_min_B, s.thd_min_B = self.min_B, self.sec_min_B, self.thd_min_B
            return s
        return TwinState(new_model, self.vm_tasks)

    def eval_vm(self, j: int, tlist: list[int]) -> tuple[float, float, float, float, int, float]:
        """Exact per-VM simulation returning (C_j, B_j, cost_j, tard_j, late_j, fin_sum_j)."""
        if not tlist:
            return 0.0, 0.0, 0.0, 0.0, 0, 0.0
        et_j = self.model.et_vm[j]
        rate_j = self.ctx.rate_list[j]
        pes_j = self.ctx.pes_list[j]
        dl = self.model.dl_eff_list
        wR = self.ctx.wR

        tard = 0.0
        late = 0
        fin_sum = 0.0

        if pes_j == 1:
            t = 0.0
            if dl is not None:
                if wR > 0.0:
                    for i in tlist:
                        t += et_j[i]
                        fin_sum += t
                        diff = t - dl[i]
                        if diff > 0.0:
                            tard += diff
                            if diff > LATE_TOL:
                                late += 1
                else:
                    for i in tlist:
                        t += et_j[i]
                        diff = t - dl[i]
                        if diff > 0.0:
                            tard += diff
                            if diff > LATE_TOL:
                                late += 1
            else:
                if wR > 0.0:
                    for i in tlist:
                        t += et_j[i]
                        fin_sum += t
                else:
                    for i in tlist:
                        t += et_j[i]
            return t, t, t * rate_j, tard, late, fin_sum

        if pes_j == 2:
            f0 = 0.0
            f1 = 0.0
            if dl is not None:
                if wR > 0.0:
                    for i in tlist:
                        e = et_j[i]
                        if f0 <= f1:
                            f0 += e
                            fin = f0
                        else:
                            f1 += e
                            fin = f1
                        fin_sum += fin
                        diff = fin - dl[i]
                        if diff > 0.0:
                            tard += diff
                            if diff > LATE_TOL:
                                late += 1
                else:
                    for i in tlist:
                        e = et_j[i]
                        if f0 <= f1:
                            f0 += e
                            fin = f0
                        else:
                            f1 += e
                            fin = f1
                        diff = fin - dl[i]
                        if diff > 0.0:
                            tard += diff
                            if diff > LATE_TOL:
                                late += 1
            else:
                if wR > 0.0:
                    for i in tlist:
                        e = et_j[i]
                        if f0 <= f1:
                            f0 += e
                            fin_sum += f0
                        else:
                            f1 += e
                            fin_sum += f1
                else:
                    for i in tlist:
                        e = et_j[i]
                        if f0 <= f1:
                            f0 += e
                        else:
                            f1 += e
            tot = f0 + f1
            c_val = f0 if f0 >= f1 else f1
            return c_val, 0.5 * tot, tot * rate_j, tard, late, fin_sum

        # General k-PE fallback
        f = [0.0] * pes_j
        tot = 0.0
        for i in tlist:
            e = et_j[i]
            tot += e
            k = f.index(min(f))
            f[k] += e
            fin = f[k]
            if wR > 0.0:
                fin_sum += fin
            if dl is not None:
                diff = fin - dl[i]
                if diff > 0.0:
                    tard += diff
                    if diff > LATE_TOL:
                        late += 1
        return max(f), tot / pes_j, tot * rate_j, tard, late, fin_sum

    def refresh_caches(self) -> None:
        """Exact O(m) recomputation of scalar totals and top-3 C / max-B / min-B caches."""
        m = self.ctx.m
        vC = self.vm_C
        vB = self.vm_B
        self.tot_B = sum(vB)
        self.tot_cost = sum(self.vm_cost)
        self.tot_tard = sum(self.vm_tard)
        self.tot_late = sum(self.vm_late)
        self.tot_fin = sum(self.vm_fin)

        # Top-3 C
        c1 = c2 = c3 = -1.0
        i1 = i2 = 0
        for j in range(m):
            v = vC[j]
            if v >= c1:
                c3 = c2
                c2, i2 = c1, i1
                c1, i1 = v, j
            elif v >= c2:
                c3 = c2
                c2, i2 = v, j
            elif v > c3:
                c3 = v
        self.max_C, self.max_C_idx, self.sec_C, self.sec_C_idx, self.thd_C = c1, i1, c2, i2, c3

        # Top-3 max B
        b1 = b2 = b3 = -1.0
        j1 = j2 = 0
        # Bottom-3 min B
        m1 = m2 = m3 = math.inf
        k1 = k2 = 0
        for j in range(m):
            v = vB[j]
            if v >= b1:
                b3 = b2
                b2, j2 = b1, j1
                b1, j1 = v, j
            elif v >= b2:
                b3 = b2
                b2, j2 = v, j
            elif v > b3:
                b3 = v

            if v <= m1:
                m3 = m2
                m2, k2 = m1, k1
                m1, k1 = v, j
            elif v <= m2:
                m3 = m2
                m2, k2 = v, j
            elif v < m3:
                m3 = v
        self.max_B, self.max_B_idx, self.sec_B, self.sec_B_idx, self.thd_B = b1, j1, b2, j2, b3
        self.min_B, self.min_B_idx, self.sec_min_B, self.sec_min_B_idx, self.thd_min_B = m1, k1, m2, k2, m3

    def objective(self, l2_w: float = 0.0) -> float:
        """Current full objective (using model's wS_eff and lam_eff)."""
        ctx = self.ctx
        mod = self.model
        M = self.max_C
        cost = self.tot_cost
        meanB = self.tot_B / ctx.m
        di = (self.max_B - self.min_B) / meanB if meanB > 1e-12 else 0.0
        F = ctx.wM * M * mod.inv_Mn + ctx.wC * cost * mod.inv_Cn + ctx.wI * di
        if ctx.wR > 0.0:
            F += ctx.wR * self.tot_fin * mod.inv_n_Mn
        if mod.wS_eff > 0.0:
            sla = self.tot_tard * mod.inv_n_Mn + self.tot_late * mod.inv_n
            F += mod.wS_eff * sla
        pen = 0.0
        if ctx.D and M > ctx.D:
            pen += (M - ctx.D) * mod.inv_D
        if ctx.Cmax and cost > ctx.Cmax:
            pen += (cost - ctx.Cmax) * mod.inv_Cmax
        F += mod.lam_eff * pen
        if l2_w > 0.0:
            inv_mn2 = mod.inv_Mn * mod.inv_Mn
            Bt = mod.B_target_list
            vB = self.vm_B
            s = 0.0
            for j in range(ctx.m):
                d = vB[j] - Bt[j]
                s += d * d
            F += l2_w * s * inv_mn2
        return F

    def exact_metrics(self) -> tuple[float, float]:
        """Return unboosted (F_twin, V_twin = SLA + lam * penalty) under model's (L, mips)."""
        ctx = self.ctx
        mod = self.model
        M = self.max_C
        cost = self.tot_cost
        meanB = self.tot_B / ctx.m
        di = (self.max_B - self.min_B) / meanB if meanB > 1e-12 else 0.0
        F = ctx.wM * M * mod.inv_Mn + ctx.wC * cost * mod.inv_Cn + ctx.wI * di
        if ctx.wR > 0.0:
            F += ctx.wR * self.tot_fin * mod.inv_n_Mn
        sla = 0.0
        if ctx.has_dl and ctx.wS > 0.0:
            sla = self.tot_tard * mod.inv_n_Mn + self.tot_late * mod.inv_n
            F += ctx.wS * sla
        pen = 0.0
        if ctx.D and M > ctx.D:
            pen += (M - ctx.D) * mod.inv_D
        if ctx.Cmax and cost > ctx.Cmax:
            pen += (cost - ctx.Cmax) * mod.inv_Cmax
        F += ctx.lam * pen
        return F, sla + ctx.lam * pen

    def eval_2vm_obj(
        self,
        a: int,
        b: int,
        sa: tuple[float, float, float, float, int, float],
        sb: tuple[float, float, float, float, int, float],
        l2_w: float = 0.0,
    ) -> float:
        """Exact O(1) new objective if VM a gets stats sa and VM b gets stats sb."""
        ctx = self.ctx
        mod = self.model
        ca, ba, coa, taa, laa, fia = sa
        cb, bb, cob, tab, lab, fib = sb

        # New M in O(1) via top-3 cache
        if self.max_C_idx != a and self.max_C_idx != b:
            M = self.max_C
        elif self.sec_C_idx != a and self.sec_C_idx != b:
            M = self.sec_C
        else:
            M = self.thd_C
        if ca > M:
            M = ca
        if cb > M:
            M = cb

        # New max_B in O(1)
        if self.max_B_idx != a and self.max_B_idx != b:
            bmax = self.max_B
        elif self.sec_B_idx != a and self.sec_B_idx != b:
            bmax = self.sec_B
        else:
            bmax = self.thd_B
        if ba > bmax:
            bmax = ba
        if bb > bmax:
            bmax = bb

        # New min_B in O(1)
        if self.min_B_idx != a and self.min_B_idx != b:
            bmin = self.min_B
        elif self.sec_min_B_idx != a and self.sec_min_B_idx != b:
            bmin = self.sec_min_B
        else:
            bmin = self.thd_min_B
        if ba < bmin:
            bmin = ba
        if bb < bmin:
            bmin = bb

        tot_B = self.tot_B + (ba - self.vm_B[a]) + (bb - self.vm_B[b])
        meanB = tot_B / ctx.m
        di = (bmax - bmin) / meanB if meanB > 1e-12 else 0.0
        cost = self.tot_cost + (coa - self.vm_cost[a]) + (cob - self.vm_cost[b])
        F = ctx.wM * M * mod.inv_Mn + ctx.wC * cost * mod.inv_Cn + ctx.wI * di
        if ctx.wR > 0.0:
            fin_s = self.tot_fin + (fia - self.vm_fin[a]) + (fib - self.vm_fin[b])
            F += ctx.wR * fin_s * mod.inv_n_Mn
        if mod.wS_eff > 0.0:
            tard = self.tot_tard + (taa - self.vm_tard[a]) + (tab - self.vm_tard[b])
            late = self.tot_late + (laa - self.vm_late[a]) + (lab - self.vm_late[b])
            F += mod.wS_eff * (tard * mod.inv_n_Mn + late * mod.inv_n)
        pen = 0.0
        if ctx.D and M > ctx.D:
            pen += (M - ctx.D) * mod.inv_D
        if ctx.Cmax and cost > ctx.Cmax:
            pen += (cost - ctx.Cmax) * mod.inv_Cmax
        F += mod.lam_eff * pen
        if l2_w > 0.0:
            Bt = mod.B_target_list
            inv_mn2 = mod.inv_Mn * mod.inv_Mn
            # Returns objective plus ONLY the L2 delta relative to current state;
            # includes smooth C_j excess penalty to shatter 2-PE skew & multi-VM makespan plateaus!
            old_a = self.vm_B[a] - Bt[a]
            old_b = self.vm_B[b] - Bt[b]
            new_a = ba - Bt[a]
            new_b = bb - Bt[b]
            oca = self.vm_C[a] - Bt[a]
            ocb = self.vm_C[b] - Bt[b]
            nca = ca - Bt[a]
            ncb = cb - Bt[b]
            old_c = (oca * oca if oca > 0.0 else 0.0) + (ocb * ocb if ocb > 0.0 else 0.0)
            new_c = (nca * nca if nca > 0.0 else 0.0) + (ncb * ncb if ncb > 0.0 else 0.0)
            F += l2_w * ((new_a * new_a - old_a * old_a) + (new_b * new_b - old_b * old_b) + 0.8 * (new_c - old_c)) * inv_mn2
        return F

    def eval_1vm_obj(self, a: int, sa: tuple[float, float, float, float, int, float]) -> float:
        """Exact O(1) new objective when only VM a's task order changes (B and cost unchanged)."""
        ctx = self.ctx
        mod = self.model
        ca, ba, coa, taa, laa, fia = sa
        M = self.max_C if self.max_C_idx != a else self.sec_C
        if ca > M:
            M = ca
        meanB = self.tot_B / ctx.m
        di = (self.max_B - self.min_B) / meanB if meanB > 1e-12 else 0.0
        cost = self.tot_cost
        F = ctx.wM * M * mod.inv_Mn + ctx.wC * cost * mod.inv_Cn + ctx.wI * di
        if ctx.wR > 0.0:
            fin_s = self.tot_fin + (fia - self.vm_fin[a])
            F += ctx.wR * fin_s * mod.inv_n_Mn
        if mod.wS_eff > 0.0:
            tard = self.tot_tard + (taa - self.vm_tard[a])
            late = self.tot_late + (laa - self.vm_late[a])
            F += mod.wS_eff * (tard * mod.inv_n_Mn + late * mod.inv_n)
        pen = 0.0
        if ctx.D and M > ctx.D:
            pen += (M - ctx.D) * mod.inv_D
        if ctx.Cmax and cost > ctx.Cmax:
            pen += (cost - ctx.Cmax) * mod.inv_Cmax
        return F + mod.lam_eff * pen

    def commit_1vm(self, a: int, new_list: list[int], sa: tuple[float, float, float, float, int, float]) -> None:
        ca, ba, coa, taa, laa, fia = sa
        self.vm_tasks[a] = new_list
        self.tot_tard += taa - self.vm_tard[a]
        self.tot_late += laa - self.vm_late[a]
        self.tot_fin += fia - self.vm_fin[a]
        self.vm_C[a] = ca
        self.vm_tard[a] = taa
        self.vm_late[a] = laa
        self.vm_fin[a] = fia
        self.refresh_caches()

    def commit_2vm(
        self,
        a: int,
        b: int,
        new_la: list[int],
        sa: tuple[float, float, float, float, int, float],
        new_lb: list[int],
        sb: tuple[float, float, float, float, int, float],
    ) -> None:
        self.vm_tasks[a] = new_la
        self.vm_tasks[b] = new_lb
        for i in new_la:
            self.assign[i] = a
        for i in new_lb:
            self.assign[i] = b
        self.vm_C[a], self.vm_B[a], self.vm_cost[a], self.vm_tard[a], self.vm_late[a], self.vm_fin[a] = sa
        self.vm_C[b], self.vm_B[b], self.vm_cost[b], self.vm_tard[b], self.vm_late[b], self.vm_fin[b] = sb
        self.dirty_vms.add(a)
        self.dirty_vms.add(b)
        self.refresh_caches()

    def to_solution(self) -> tuple[list[int], list[float]]:
        prio = [0.0] * self.ctx.n
        for tlist in self.vm_tasks:
            for rank, i in enumerate(tlist):
                prio[i] = float(rank)
        return list(self.assign), prio


# ==============================================================================
# SECTION 5: Phase 1 — Symmetry-Exact VM-MIPS Canary & Bridged System-ID
# ==============================================================================

def _exact_vm_C(ctx: ProblemContext, L: np.ndarray, mips: np.ndarray, j: int, tlist: list[int]) -> float:
    """Exact completion time C_j for VM j (properly simulating 2-PE/k-PE queues)."""
    if not tlist:
        return 0.0
    inv_m = 1.0 / float(mips[j])
    pes_j = ctx.pes_list[j]
    if pes_j == 1:
        s = 0.0
        for i in tlist:
            s += float(L[i]) * inv_m
        return s
    if pes_j == 2:
        f0 = 0.0
        f1 = 0.0
        for i in tlist:
            e = float(L[i]) * inv_m
            if f0 <= f1:
                f0 += e
            else:
                f1 += e
        return f0 if f0 >= f1 else f1
    f = [0.0] * pes_j
    for i in tlist:
        k = f.index(min(f))
        f[k] += float(L[i]) * inv_m
    return max(f)


def build_cost_balanced_bg(
    ctx: ProblemContext,
    L: np.ndarray,
    mips: np.ndarray,
    task_indices: list[int],
    allowed_vms: set[int],
    B_target: np.ndarray | None = None,
) -> list[list[int]]:
    """Fast 1-pass LPT background placement minimizing max actual C_j while respecting cost_max."""
    m = ctx.m
    vm_tasks: list[list[int]] = [[] for _ in range(m)]
    pe_loads = [[0.0] * ctx.pes_list[j] for j in range(m)]
    c_mi = ctx.rate / mips
    inv_mean_c = 1.0 / ctx.mean_c_mi
    cap = ctx.pes * mips
    has_cap = ctx.Cmax is not None

    if B_target is None:
        tot_cap = max(float(np.sum(cap[list(allowed_vms)])), 1e-9)
        B_t = np.full(m, float(np.sum(L[task_indices])) / tot_cap)
    else:
        B_t = B_target

    order = sorted(task_indices, key=lambda i: (-int(ctx.ram_req[i]), -float(L[i])))
    # Fast per-group VM min-heap when m > 16: O(n * (G + log m)) instead of O(n * m)!
    use_fast_grp = m > 16
    if use_fast_grp:
        # Group allowed VMs by (pes, round(mips, 2), rate, ram) so identical VMs share a min-heap
        grp_heaps: list[tuple[int, float, float, int, float, list[tuple[float, int]]]] = []
        tmp_grps: dict[tuple, list[int]] = {}
        for j in allowed_vms:
            gk = (ctx.pes_list[j], round(float(mips[j]), 2), ctx.rate_list[j], int(ctx.ram[j]))
            tmp_grps.setdefault(gk, []).append(j)
        for (pj, mj, rj, rmj), js in tmp_grps.items():
            mj_s = max(mj, 1e-9)
            h = [(0.0, j) for j in js]
            heapq.heapify(h)
            c_bias = (0.35 * ((rj / mj_s) * inv_mean_c) * ctx.Mn) if has_cap else 0.0
            inv_bt = 1.0 / max(float(np.mean(B_t[js])), 1e-6)
            grp_heaps.append((rmj, 1.0 / mj_s, c_bias, pj, inv_bt, h))

    for i in order:
        Li = float(L[i])
        req_i = int(ctx.ram_req[i])
        if use_fast_grp:
            best_g = -1
            best_sc = math.inf
            best_j = -1
            for gi, (rmj, inv_mj, c_bias, pj, inv_bt, h) in enumerate(grp_heaps):
                if rmj < req_i:
                    continue
                min_pe, j_top = h[0]
                fin = min_pe + Li * inv_mj
                sc = fin + c_bias + 0.08 * (fin * inv_bt) * ctx.Mn
                if sc < best_sc:
                    best_sc = sc
                    best_g = gi
                    best_j = j_top
            if best_g >= 0:
                rmj, inv_mj, c_bias, pj, inv_bt, h = grp_heaps[best_g]
                _, best_j = heapq.heappop(h)
                vm_tasks[best_j].append(i)
                et = Li * inv_mj
                pl = pe_loads[best_j]
                if pj == 1:
                    pl[0] += et
                    new_min = pl[0]
                elif pj == 2:
                    if pl[0] <= pl[1]:
                        pl[0] += et
                    else:
                        pl[1] += et
                    new_min = pl[0] if pl[0] <= pl[1] else pl[1]
                else:
                    k_pe = pl.index(min(pl))
                    pl[k_pe] += et
                    new_min = min(pl)
                heapq.heappush(h, (new_min, best_j))
                continue

        elig = [j for j in ctx.elig_lists[i] if j in allowed_vms]
        if not elig:
            elig = ctx.elig_lists[i]
        best_j = elig[0]
        best_sc = math.inf
        for j in elig:
            et = Li / float(mips[j])
            pl = pe_loads[j]
            if len(pl) == 1:
                fin = pl[0] + et
            elif len(pl) == 2:
                fin = (pl[0] if pl[0] <= pl[1] else pl[1]) + et
            else:
                fin = min(pl) + et
            cost_bias = (0.35 * (c_mi[j] * inv_mean_c) * ctx.Mn) if has_cap else 0.0
            sc = fin + cost_bias + 0.08 * (fin / max(float(B_t[j]), 1e-6)) * ctx.Mn
            if sc < best_sc:
                best_sc = sc
                best_j = j
        vm_tasks[best_j].append(i)
        et = Li / float(mips[best_j])
        pl = pe_loads[best_j]
        if len(pl) == 1:
            pl[0] += et
        elif len(pl) == 2:
            if pl[0] <= pl[1]:
                pl[0] += et
            else:
                pl[1] += et
        else:
            k_pe = pl.index(min(pl))
            pl[k_pe] += et
    return vm_tasks


def _eval_single_vm_scaled(
    ctx: ProblemContext,
    L: np.ndarray,
    j: int,
    tlist_j: list[int],
    s: float,
    oth: tuple[float, float, float, float, float, float, int, float],
) -> float:
    """Exact O(|tlist_j|) full fitness when VM j has mips = mips_nom[j] * s."""
    max_C_oth, max_B_oth, min_B_oth, sum_B_oth, cost_oth, tard_oth, late_oth, fin_oth = oth
    mj = ctx.mips_nom_list[j] * s
    inv_mj = 1.0 / mj
    pes_j = ctx.pes_list[j]
    rate_j = ctx.rate_list[j]
    dl = ctx.dl_list
    wR = ctx.wR

    tard = 0.0
    late = 0
    fin_sum = 0.0
    if pes_j == 1:
        t = 0.0
        for i in tlist_j:
            t += float(L[i]) * inv_mj
            if wR > 0.0:
                fin_sum += t
            if dl is not None:
                d = t - dl[i]
                if d > 0.0:
                    tard += d
                    if d > LATE_TOL:
                        late += 1
        cj = t
        bj = t
        cost_j = t * rate_j
    elif pes_j == 2:
        f0 = 0.0
        f1 = 0.0
        for i in tlist_j:
            e = float(L[i]) * inv_mj
            if f0 <= f1:
                f0 += e
                fin = f0
            else:
                f1 += e
                fin = f1
            if wR > 0.0:
                fin_sum += fin
            if dl is not None:
                d = fin - dl[i]
                if d > 0.0:
                    tard += d
                    if d > LATE_TOL:
                        late += 1
        cj = f0 if f0 >= f1 else f1
        tot = f0 + f1
        bj = 0.5 * tot
        cost_j = tot * rate_j
    else:
        f = [0.0] * pes_j
        tot = 0.0
        for i in tlist_j:
            e = float(L[i]) * inv_mj
            tot += e
            k = f.index(min(f))
            f[k] += e
            fin = f[k]
            if wR > 0.0:
                fin_sum += fin
            if dl is not None:
                d = fin - dl[i]
                if d > 0.0:
                    tard += d
                    if d > LATE_TOL:
                        late += 1
        cj = max(f)
        bj = tot / pes_j
        cost_j = tot * rate_j

    M = cj if cj > max_C_oth else max_C_oth
    bmax = bj if bj > max_B_oth else max_B_oth
    bmin = bj if bj < min_B_oth else min_B_oth
    meanB = (sum_B_oth + bj) / ctx.m
    di = (bmax - bmin) / meanB if meanB > 1e-12 else 0.0
    cost = cost_oth + cost_j
    F = ctx.wM * M / ctx.Mn + ctx.wC * cost / ctx.Cn + ctx.wI * di
    if wR > 0.0:
        F += wR * ((fin_oth + fin_sum) / ctx.n) / ctx.Mn
    if ctx.has_dl and ctx.wS > 0.0:
        F += ctx.wS * (((tard_oth + tard) / ctx.n) / ctx.Mn + (late_oth + late) / ctx.n)
    pen = 0.0
    if ctx.D and M > ctx.D:
        pen += (M - ctx.D) / ctx.D
    if ctx.Cmax and cost > ctx.Cmax:
        pen += (cost - ctx.Cmax) / ctx.Cmax
    return F + ctx.lam * pen


def _precompute_other_vms(
    ctx: ProblemContext, L: np.ndarray, mips: np.ndarray, vm_tasks: list[list[int]], exclude_j: int
) -> tuple[float, float, float, float, float, float, int, float]:
    max_C = 0.0
    max_B = 0.0
    min_B = math.inf
    sum_B = 0.0
    cost = 0.0
    tard = 0.0
    late = 0
    fin_sum = 0.0
    dl = ctx.dl_list
    wR = ctx.wR

    for j in range(ctx.m):
        if j == exclude_j:
            continue
        tlist = vm_tasks[j]
        if not tlist:
            if 0.0 < min_B:
                min_B = 0.0
            continue
        inv_mj = 1.0 / float(mips[j])
        pes_j = ctx.pes_list[j]
        rate_j = ctx.rate_list[j]
        if pes_j == 1:
            t = 0.0
            for i in tlist:
                t += float(L[i]) * inv_mj
                if wR > 0.0:
                    fin_sum += t
                if dl is not None:
                    d = t - dl[i]
                    if d > 0.0:
                        tard += d
                        if d > LATE_TOL:
                            late += 1
            cj = bj = t
            cost += t * rate_j
        elif pes_j == 2:
            f0 = 0.0
            f1 = 0.0
            for i in tlist:
                e = float(L[i]) * inv_mj
                if f0 <= f1:
                    f0 += e
                    fin = f0
                else:
                    f1 += e
                    fin = f1
                if wR > 0.0:
                    fin_sum += fin
                if dl is not None:
                    d = fin - dl[i]
                    if d > 0.0:
                        tard += d
                        if d > LATE_TOL:
                            late += 1
            cj = f0 if f0 >= f1 else f1
            tot = f0 + f1
            bj = 0.5 * tot
            cost += tot * rate_j
        else:
            f = [0.0] * pes_j
            tot = 0.0
            for i in tlist:
                e = float(L[i]) * inv_mj
                tot += e
                k = f.index(min(f))
                f[k] += e
                fin = f[k]
                if wR > 0.0:
                    fin_sum += fin
                if dl is not None:
                    d = fin - dl[i]
                    if d > 0.0:
                        tard += d
                        if d > LATE_TOL:
                            late += 1
            cj = max(f)
            bj = tot / pes_j
            cost += tot * rate_j
        if cj > max_C:
            max_C = cj
        if bj > max_B:
            max_B = bj
        if bj < min_B:
            min_B = bj
        sum_B += bj
    if not math.isfinite(min_B):
        min_B = 0.0
    return max_C, max_B, min_B, sum_B, cost, tard, late, fin_sum


def _invert_vm_mips_bisect(
    ctx: ProblemContext,
    L: np.ndarray,
    vm_tasks: list[list[int]],
    j: int,
    f_obs: float,
) -> tuple[float, float]:
    """Invert s = mips_actual[j] / mips_nom[j] via 22-step monotone bisection.
    Returns (s_hat, sensitivity_span = f(0.85) - f(1.15)).
    """
    oth = _precompute_other_vms(ctx, L, ctx.mips_nom, vm_tasks, j)
    tlist_j = vm_tasks[j]
    span = _eval_single_vm_scaled(ctx, L, j, tlist_j, 0.85, oth) - _eval_single_vm_scaled(ctx, L, j, tlist_j, 1.15, oth)
    # F(s) is strictly decreasing in s
    lo, hi = 0.55, 1.65
    f_lo = _eval_single_vm_scaled(ctx, L, j, tlist_j, lo, oth)
    f_hi = _eval_single_vm_scaled(ctx, L, j, tlist_j, hi, oth)
    if f_obs >= f_lo:
        return lo, span
    if f_obs <= f_hi:
        return hi, span
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        fm = _eval_single_vm_scaled(ctx, L, j, tlist_j, mid, oth)
        if fm > f_obs:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), span


def _select_block_by_work(
    pool_sorted: list[int], L: np.ndarray, target_W: float, max_tasks: int = 260
) -> list[int]:
    """Select low-uncertainty universally eligible tasks summing accurately to target_W."""
    chosen: list[int] = []
    acc = 0.0
    # Pass 1: greedy fit tasks <= 0.65 * target_W to keep balanced multi-task sum
    for i in pool_sorted:
        Li = float(L[i])
        if acc + Li <= target_W * 1.08 or not chosen:
            chosen.append(i)
            acc += Li
            if acc >= target_W * 0.94 or len(chosen) >= max_tasks:
                break
    # Pass 2: if heavy-tail left us far short of target_W, add largest remaining tasks
    if acc < target_W * 0.80:
        ch_set = set(chosen)
        for i in sorted(pool_sorted, key=lambda x: -float(L[x])):
            if i in ch_set:
                continue
            Li = float(L[i])
            if acc + Li <= target_W * 1.18 or acc < target_W * 0.65:
                chosen.append(i)
                ch_set.add(i)
                acc += Li
                if acc >= target_W * 0.92 or len(chosen) >= max_tasks:
                    break
    return chosen


def _build_mips_probe_schedule(
    ctx: ProblemContext,
    L_eb: np.ndarray,
    B_target: np.ndarray,
    block: list[int],
    j_probe: int,
) -> tuple[list[int], list[float], list[list[int]]]:
    """Construct clean probe schedule placing `block` (+ any forced sole-VM tasks) on `j_probe`."""
    block_set = set(block)
    rest = [i for i in range(ctx.n) if i not in block_set]
    allowed = {v for v in range(ctx.m) if v != j_probe}
    vm_tasks = build_cost_balanced_bg(ctx, L_eb, ctx.mips_nom, rest, allowed, B_target)
    # CRITICAL: preserve any forced high-RAM tasks whose sole eligible VM is j_probe!
    forced_on_probe = vm_tasks[j_probe]
    vm_tasks[j_probe] = sorted(list(block) + forced_on_probe, key=lambda i: -float(L_eb[i]))
    if ctx.has_dl:
        dl = ctx.dl_list
        for j in range(ctx.m):
            if j != j_probe and ctx.pes_list[j] == 1 and len(vm_tasks[j]) > 1:
                vm_tasks[j].sort(key=lambda i: (dl[i], i))
    assign = [0] * ctx.n
    prio = [0.0] * ctx.n
    for j, tlist in enumerate(vm_tasks):
        for r, i in enumerate(tlist):
            assign[i] = j
            prio[i] = float(r)
    return assign, prio, vm_tasks


def run_phase1_mips_id(
    ctx: ProblemContext,
    tracker: OracleTracker,
    L_eb: np.ndarray,
    sd_log: np.ndarray,
    B_target: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Phase 1: Symmetry-exact same-type Canary + Bridged multi-band VM-MIPS active System-ID."""
    m = ctx.m
    if tracker.remaining < m + 20:
        return ctx.mips_nom.copy(), False

    # Rank all tasks by heavy low-uncertainty first; each band/bridge filters to its strictly eligible pool!
    all_ranked = sorted(range(ctx.n), key=lambda i: (-float(L_eb[i]) / max(float(sd_log[i]), 0.05), -float(L_eb[i])))

    cap = ctx.pes * ctx.mips_nom
    uniq_caps = sorted(set(float(c) for c in cap))
    bands: list[list[int]] = []
    cur_band: list[int] = []
    cur_min_c = -1.0
    for c_val in uniq_caps:
        js = [j for j in range(m) if abs(float(cap[j]) - c_val) < 1e-6]
        if not cur_band:
            cur_band = js
            cur_min_c = c_val
        elif c_val <= 2.05 * cur_min_c and len(bands) == 0 and all(ctx.pes_list[j] == 1 for j in cur_band + js):
            cur_band.extend(js)
        else:
            bands.append(cur_band)
            cur_band = js
            cur_min_c = c_val
    if cur_band:
        bands.append(cur_band)

    W_tot = float(np.sum(L_eb))

    def _check_block(blk: list[int], j_test: int) -> tuple[float, float, float]:
        a_t, p_t, vmt_t = _build_mips_probe_schedule(ctx, L_eb, B_target, blk, j_test)
        f_t, _, _ = fast_eval_full(ctx, L_eb, ctx.mips_nom, a_t, p_t)
        c_j = _exact_vm_C(ctx, L_eb, ctx.mips_nom, j_test, vmt_t[j_test])
        c_oth = max((_exact_vm_C(ctx, L_eb, ctx.mips_nom, j, vmt_t[j]) for j in range(m) if j != j_test), default=0.0)
        return f_t, c_j, c_oth

    def _tune_block(group_vms: list[int]) -> list[int]:
        if not group_vms:
            return []
        min_band_ram = min(int(ctx.ram[j]) for j in group_vms)
        pool = [i for i in all_ranked if int(ctx.ram_req[i]) <= min_band_ram]
        if len(pool) < 2:
            return []
        max_cap_g = float(np.max(cap[group_vms]))
        j_slow = min(group_vms, key=lambda j: (cap[j], -ctx.rate_list[j]))
        j_fast = max(group_vms, key=lambda j: (cap[j], ctx.rate_list[j]))
        mult = 2.4
        best_blk = _select_block_by_work(pool, L_eb, min(0.60 * W_tot, mult * max_cap_g * ctx.Mn))
        for _ in range(10):
            f_s, cs, c_oth_s = _check_block(best_blk, j_slow)
            f_f, cf, c_oth_f = _check_block(best_blk, j_fast)
            if cf < 1.38 * c_oth_f and f_s < 8.4 and mult * max_cap_g * ctx.Mn < 0.72 * W_tot:
                mult *= 1.35
            elif f_s > 7.6 and cs > 1.32 * c_oth_s and cf > 1.38 * c_oth_f:
                mult *= 0.78
            elif f_s > 8.6:
                mult *= 0.80
            elif f_f < 2.2 and mult * max_cap_g * ctx.Mn < 0.55 * W_tot:
                mult *= 1.25
            else:
                break
            best_blk = _select_block_by_work(pool, L_eb, min(0.72 * W_tot, mult * max_cap_g * ctx.Mn))
        return best_blk

    band_blocks = [_tune_block(b) for b in bands]
    vm_band: dict[int, int] = {}
    for bi, b in enumerate(bands):
        for j in b:
            vm_band[j] = bi
    if not any(band_blocks):
        return ctx.mips_nom.copy(), False

    # Select symmetry-exact same-type Canary pairs using exact VM label-swap!
    canary_vms: list[int] = []
    canary_pairs: list[tuple[int, int]] = []
    for gkey in ctx.vm_group_keys:
        glist = ctx.vm_groups[gkey]
        if len(glist) >= 2 and band_blocks[vm_band[glist[0]]]:
            v1, v2 = glist[0], glist[-1]
            canary_pairs.append((v1, v2))
            canary_vms.extend([v1, v2])
            if len(canary_pairs) >= 4:
                break
    if not canary_pairs:
        return ctx.mips_nom.copy(), False

    canary_sols = []
    canary_vmt = []
    for v1, v2 in canary_pairs:
        blk = band_blocks[vm_band[v1]]
        a1, p1, vmt1 = _build_mips_probe_schedule(ctx, L_eb, B_target, blk, v1)
        # Construct v2 by exact VM-label swap (v1 <-> v2) so backgrounds are 100% isomorphic!
        vmt2 = [list(tl) for tl in vmt1]
        vmt2[v1], vmt2[v2] = vmt2[v2], vmt2[v1]
        a2 = [0] * ctx.n
        p2 = [0.0] * ctx.n
        for jj, tl in enumerate(vmt2):
            for rr, tt in enumerate(tl):
                a2[tt] = jj
                p2[tt] = float(rr)
        canary_sols.append((a1, p1))
        canary_vmt.append(vmt1)
        canary_sols.append((a2, p2))
        canary_vmt.append(vmt2)

    res_canary = tracker.eval_batch(canary_sols, update_best=False)
    s_raw: dict[int, float] = {}
    f_raw: dict[int, float] = {}
    for j, vmt, (f_obs, feas) in zip(canary_vms, canary_vmt, res_canary):
        if feas and f_obs is not None and math.isfinite(f_obs):
            f_raw[j] = f_obs
            s_val, span = _invert_vm_mips_bisect(ctx, L_eb, vmt, j, f_obs)
            if span >= 20.0 * quantum_of(f_obs):
                s_raw[j] = s_val

    # Exact symmetry test: within each same-type pair, identical F_obs -> zero MIPS noise (0.00% FP!)
    max_pair_diff = 0.0
    for v1, v2 in canary_pairs:
        if v1 in s_raw and v2 in s_raw and v1 in f_raw and v2 in f_raw:
            if abs(f_raw[v1] - f_raw[v2]) > 1e-12:
                rel = abs(s_raw[v1] - s_raw[v2]) / max(0.5 * (s_raw[v1] + s_raw[v2]), 1e-6)
                if rel > max_pair_diff:
                    max_pair_diff = rel

    if max_pair_diff < 0.020:
        return ctx.mips_nom.copy(), False

    # Hidden MIPS noise detected! Probe all remaining VMs + adjacent-band bridge pairs in ONE IPC batch!
    rem_vms = [j for j in range(m) if j not in s_raw and band_blocks[vm_band[j]]]
    rem_sols = []
    rem_vmt = []
    for j in rem_vms:
        blk = band_blocks[vm_band[j]]
        a, p, vmt = _build_mips_probe_schedule(ctx, L_eb, B_target, blk, j)
        rem_sols.append((a, p))
        rem_vmt.append(vmt)

    # Adjacent-band bridge probes: strictly eligible on BOTH j_lo and j_hi!
    bridges: list[tuple[int, int, int, list[list[int]], list[list[int]], int]] = []
    for bi in range(len(bands) - 1):
        if not band_blocks[bi] or not band_blocks[bi + 1]:
            continue
        j_lo = max(bands[bi], key=lambda j: cap[j])
        j_hi = min(bands[bi + 1], key=lambda j: cap[j])
        br_ram = min(int(ctx.ram[j_lo]), int(ctx.ram[j_hi]))
        br_pool = [i for i in all_ranked if int(ctx.ram_req[i]) <= br_ram]
        if len(br_pool) < 2:
            continue
        W_lo = float(np.sum(L_eb[band_blocks[bi]]))
        W_hi = float(np.sum(L_eb[band_blocks[bi + 1]]))
        W_mid = math.sqrt(max(W_lo * W_hi, 1.0))
        blk_mid = _select_block_by_work(br_pool, L_eb, W_mid)
        a_ml, p_ml, vmt_l = _build_mips_probe_schedule(ctx, L_eb, B_target, blk_mid, j_lo)
        a_mh, p_mh, vmt_h = _build_mips_probe_schedule(ctx, L_eb, B_target, blk_mid, j_hi)
        f_ml_est, _, _ = fast_eval_full(ctx, L_eb, ctx.mips_nom, a_ml, p_ml)
        f_mh_est, _, _ = fast_eval_full(ctx, L_eb, ctx.mips_nom, a_mh, p_mh)
        if f_ml_est < 9.3 and f_mh_est < 9.3 and tracker.remaining >= len(rem_sols) + 2:
            idx0 = len(rem_sols)
            rem_sols.append((a_ml, p_ml))
            rem_sols.append((a_mh, p_mh))
            bridges.append((bi, j_lo, j_hi, vmt_l, vmt_h, idx0))

    res_rem = tracker.eval_batch(rem_sols, update_best=False)
    for idx, j in enumerate(rem_vms):
        if idx < len(res_rem):
            f_obs, feas = res_rem[idx]
            if feas and f_obs is not None and math.isfinite(f_obs):
                s_val, span = _invert_vm_mips_bisect(ctx, L_eb, rem_vmt[idx], j, f_obs)
                if span >= 15.0 * quantum_of(f_obs):
                    s_raw[j] = s_val

    # Normalize each band cleanly by its own geometric mean (0.3-0.8% within-band accuracy!),
    # then apply bounded bridge alignment (clamped to [0.94, 1.06]) to prevent Cmax kink drift.
    band_gmeans = [1.0] * len(bands)
    for bi, b in enumerate(bands):
        vals = [s_raw[j] for j in b if j in s_raw]
        if vals:
            band_gmeans[bi] = float(np.exp(np.mean(np.log(np.clip(vals, 0.4, 2.5)))))

    band_shift = [1.0] * len(bands)
    bridge_map = {b[0]: b for b in bridges}
    for bi in range(len(bands) - 1):
        br_item = bridge_map.get(bi)
        if br_item is None:
            band_shift[bi + 1] = band_shift[bi]
            continue
        _, j_lo, j_hi, vmt_l, vmt_h, idx0 = br_item
        if idx0 + 1 < len(res_rem) and j_lo in s_raw and j_hi in s_raw:
            f_ml, ok_ml = res_rem[idx0]
            f_mh, ok_mh = res_rem[idx0 + 1]
            if (
                ok_ml
                and ok_mh
                and f_ml is not None
                and f_mh is not None
                and math.isfinite(f_ml)
                and math.isfinite(f_mh)
            ):
                s_ml, sp_l = _invert_vm_mips_bisect(ctx, L_eb, vmt_l, j_lo, f_ml)
                s_mh, sp_h = _invert_vm_mips_bisect(ctx, L_eb, vmt_h, j_hi, f_mh)
                if (
                    sp_l >= 15.0 * quantum_of(f_ml)
                    and sp_h >= 15.0 * quantum_of(f_mh)
                    and 0.57 < s_ml < 1.63
                    and 0.57 < s_mh < 1.63
                    and s_raw[j_hi] > 0.4
                ):
                    # Convert bridge ratio into relative shift between band geometric means
                    raw_step = (s_raw[j_lo] / s_raw[j_hi]) / (s_ml / s_mh)
                    rel_mean_shift = raw_step * (band_gmeans[bi + 1] / max(band_gmeans[bi], 1e-6))
                    # Only trust bridge when shift is physically consistent with i.i.d. noise (within ±12%)
                    if 0.88 <= rel_mean_shift <= 1.14:
                        rel_mean_shift = max(0.94, min(1.06, 0.5 * rel_mean_shift + 0.5))
                        band_shift[bi + 1] = max(0.93, min(1.07, band_shift[bi] * rel_mean_shift))
                    else:
                        band_shift[bi + 1] = band_shift[bi]
                else:
                    band_shift[bi + 1] = band_shift[bi]
            else:
                band_shift[bi + 1] = band_shift[bi]
        else:
            band_shift[bi + 1] = band_shift[bi]

    s_vec = np.ones(m, dtype=np.float64)
    for bi, b in enumerate(bands):
        gm_b = max(band_gmeans[bi], 1e-6)
        sh_b = band_shift[bi]
        for j in b:
            s_vec[j] = ((s_raw[j] / gm_b) * sh_b) if j in s_raw else sh_b

    gmean = float(np.exp(np.mean(np.log(np.clip(s_vec, 0.5, 2.0)))))
    s_norm = s_vec / max(gmean, 1e-6)
    s_hat = np.clip(0.94 * s_norm + 0.06, 0.78, 1.25)
    return ctx.mips_nom * s_hat, True


# ==============================================================================
# SECTION 6: Phase 2 — Interference-Free O(1) Differential Task-Length ID
# ==============================================================================

def _balance_kpe_queue(tlist: list[int], L: np.ndarray, mips_j: float, pes_j: int) -> tuple[list[int], float, float]:
    """Order tasks on a k-PE VM via LPT so max(f) - min(f) is minimized; return (order, f_lo, f_hi)."""
    ordered = sorted(tlist, key=lambda i: -float(L[i]))
    f = [0.0] * pes_j
    inv_m = 1.0 / mips_j
    for i in ordered:
        k = f.index(min(f))
        f[k] += float(L[i]) * inv_m
    return ordered, min(f), max(f)


class DifferentialLengthID:
    """Active 1-FE-per-task differential digital-twin length estimator with O(1) exact bisection."""

    def __init__(self, ctx: ProblemContext, L_eb: np.ndarray, mu_log: np.ndarray, sd_log: np.ndarray):
        self.ctx = ctx
        self.L_eb = L_eb.copy()
        self.L_twin = L_eb.copy()
        self.mu_log = mu_log.copy()
        self.sd_log = sd_log.copy()
        self.probed = np.zeros(ctx.n, dtype=bool)
        self.probed_count = 0

    def _choose_probe_group(self, i: int, mips_hat: np.ndarray) -> tuple | None:
        """STRICTLY prefer 1-PE VMs (zero 2-PE skew!) whenever RAM allows; 2-PE ONLY if RAM requires."""
        ctx = self.ctx
        req = int(ctx.ram_req[i])
        Li = float(self.L_twin[i])
        valid_groups = [gk for gk in ctx.vm_group_keys if gk[3] >= req and len(ctx.vm_groups[gk]) >= 2]
        if not valid_groups:
            return None
        # Split 1-PE (exact, zero skew!) vs multi-PE (only used when task RAM > all 1-PE RAM)
        one_pe = sorted([gk for gk in valid_groups if gk[0] == 1], key=lambda gk: (gk[1], gk[2]))
        if one_pe:
            for gk in one_pe:
                if Li / gk[1] <= 0.85 * ctx.Mn:
                    return gk
            # Heavy task: use fastest 1-PE VM (e.g. MEDIUM 1000 MIPS -> ZERO 2-PE skew!)
            return one_pe[-1]
        # High-RAM task (>2048 MB): must use 2-PE group (prefer slowest eligible for higher SNR)
        valid_groups.sort(key=lambda gk: (gk[0], gk[1], gk[2]))
        return valid_groups[0]

    def _est_dF_for_task(self, i: int, gk: tuple, mips_hat: np.ndarray) -> float:
        ctx = self.ctx
        glist = ctx.vm_groups[gk]
        jp = min(glist, key=lambda j: float(mips_hat[j]))
        et_p = float(self.L_twin[i]) / float(mips_hat[jp])
        # Approximate M + DI (+ D penalty if active) linear slope
        slope_M = ctx.wM / ctx.Mn + (ctx.lam / ctx.D if ctx.D else 0.0)
        slope_DI = ctx.wI / (ctx.pes_list[jp] * max(ctx.Mn, 1e-6))
        return et_p * (slope_M + slope_DI)

    def plan_voi_tasks(
        self,
        mips_hat: np.ndarray,
        q_floor: float = 0.001,
        min_snr: float = 3.2,
        focus_tasks: set[int] | None = None,
    ) -> list[tuple[int, tuple, float]]:
        """Rank unprobed SNR-clear tasks by Value-of-Information (VOI)."""
        ctx = self.ctx
        items: list[tuple[float, int, tuple, float]] = []
        dl = ctx.dl
        for i in range(ctx.n):
            if self.probed[i]:
                continue
            if focus_tasks is not None and i not in focus_tasks:
                continue
            gk = self._choose_probe_group(i, mips_hat)
            if gk is None:
                continue
            df_est = self._est_dF_for_task(i, gk, mips_hat)
            if df_est < min_snr * q_floor and focus_tasks is None:
                continue
            # VOI = expected MI impact * uncertainty * deadline-tightness boost
            boost = 1.0
            if dl is not None:
                et_med = float(self.L_twin[i]) / ctx.mean_mips
                if float(dl[i]) < 2.2 * et_med + 0.30 * ctx.Mn:
                    boost = 1.35
            voi = float(self.L_twin[i]) * max(float(self.sd_log[i]), 0.08) * boost
            items.append((voi, i, gk, df_est))
        items.sort(key=lambda t: -t[0])
        return [(i, gk, df_est) for _, i, gk, df_est in items]

    def _invert_task_o1(
        self,
        i: int,
        j_src: int,
        jp: int,
        mips_hat: np.ndarray,
        pre_s: tuple[float, float, float, float, float, int, float],
        pre_p: tuple[float, float, float, float, float, int, float],
        oth: tuple[float, float, float, float, float, float, int, float],
        dF_obs: float,
        q_obs: float,
        mips_noisy: bool,
    ) -> None:
        """Exact O(1) 24-step monotone bisection + Log-Normal MAP shrinkage for task i."""
        ctx = self.ctx
        f_lo_s, f_hi_s, B_pre_s, cost_pre_s, tard_pre_s, late_pre_s, fin_pre_s = pre_s
        f_lo_p, f_hi_p, B_pre_p, cost_pre_p, tard_pre_p, late_pre_p, fin_pre_p = pre_p
        max_C_oth, max_B_oth, min_B_oth, sum_B_oth, cost_oth, tard_oth, late_oth, fin_oth = oth

        ms = float(mips_hat[j_src])
        mp = float(mips_hat[jp])
        inv_ms = 1.0 / ms
        inv_mp = 1.0 / mp
        pes_s = ctx.pes_list[j_src]
        pes_p = ctx.pes_list[jp]
        inv_pes_s = 1.0 / pes_s
        inv_pes_p = 1.0 / pes_p
        rate_s = ctx.rate_list[j_src]
        rate_p = ctx.rate_list[jp]

        cost_pre_all = cost_oth + cost_pre_s + cost_pre_p
        tard_pre_all = tard_oth + tard_pre_s + tard_pre_p
        late_pre_all = late_oth + late_pre_s + late_pre_p
        fin_pre_all = fin_oth + fin_pre_s + fin_pre_p

        has_dl = ctx.has_dl and ctx.wS > 0.0
        dl_i = float(ctx.dl_list[i]) if has_dl else 0.0
        wM, wC, wI, wS, wR, lam = ctx.wM, ctx.wC, ctx.wI, ctx.wS, ctx.wR, ctx.lam
        inv_Mn = 1.0 / ctx.Mn
        inv_Cn = 1.0 / ctx.Cn
        inv_n = 1.0 / ctx.n
        inv_n_Mn = 1.0 / (ctx.n * ctx.Mn)
        D = ctx.D
        inv_D = (1.0 / D) if D else 0.0
        Cmax = ctx.Cmax
        inv_Cmax = (1.0 / Cmax) if Cmax else 0.0
        inv_m = 1.0 / ctx.m

        def _delta_F(L_val: float) -> float:
            # --- Base (task i last on j_src) ---
            ets = L_val * inv_ms
            fin_s = f_lo_s + ets
            cs_0 = fin_s if fin_s > f_hi_s else f_hi_s
            bs_0 = B_pre_s + ets * inv_pes_s
            cp_0 = f_hi_p
            bp_0 = B_pre_p

            M0 = max_C_oth
            if cs_0 > M0:
                M0 = cs_0
            if cp_0 > M0:
                M0 = cp_0
            bmax0 = max_B_oth
            if bs_0 > bmax0:
                bmax0 = bs_0
            if bp_0 > bmax0:
                bmax0 = bp_0
            bmin0 = min_B_oth
            if bs_0 < bmin0:
                bmin0 = bs_0
            if bp_0 < bmin0:
                bmin0 = bp_0
            meanB0 = (sum_B_oth + bs_0 + bp_0) * inv_m
            di0 = (bmax0 - bmin0) / meanB0 if meanB0 > 1e-12 else 0.0
            cost0 = cost_pre_all + ets * rate_s
            F0 = wM * M0 * inv_Mn + wC * cost0 * inv_Cn + wI * di0
            if wR > 0.0:
                F0 += wR * (fin_pre_all + fin_s) * inv_n_Mn
            if has_dl:
                d0 = fin_s - dl_i
                t0 = tard_pre_all + (d0 if d0 > 0.0 else 0.0)
                l0 = late_pre_all + (1 if d0 > LATE_TOL else 0)
                F0 += wS * (t0 * inv_n_Mn + l0 * inv_n)
            if D and M0 > D:
                F0 += lam * (M0 - D) * inv_D
            if Cmax and cost0 > Cmax:
                F0 += lam * (cost0 - Cmax) * inv_Cmax

            # --- Probe (task i last on jp) ---
            etp = L_val * inv_mp
            fin_p = f_lo_p + etp
            cs_1 = f_hi_s
            bs_1 = B_pre_s
            cp_1 = fin_p if fin_p > f_hi_p else f_hi_p
            bp_1 = B_pre_p + etp * inv_pes_p

            M1 = max_C_oth
            if cs_1 > M1:
                M1 = cs_1
            if cp_1 > M1:
                M1 = cp_1
            bmax1 = max_B_oth
            if bs_1 > bmax1:
                bmax1 = bs_1
            if bp_1 > bmax1:
                bmax1 = bp_1
            bmin1 = min_B_oth
            if bs_1 < bmin1:
                bmin1 = bs_1
            if bp_1 < bmin1:
                bmin1 = bp_1
            meanB1 = (sum_B_oth + bs_1 + bp_1) * inv_m
            di1 = (bmax1 - bmin1) / meanB1 if meanB1 > 1e-12 else 0.0
            cost1 = cost_pre_all + etp * rate_p
            F1 = wM * M1 * inv_Mn + wC * cost1 * inv_Cn + wI * di1
            if wR > 0.0:
                F1 += wR * (fin_pre_all + fin_p) * inv_n_Mn
            if has_dl:
                d1 = fin_p - dl_i
                t1 = tard_pre_all + (d1 if d1 > 0.0 else 0.0)
                l1 = late_pre_all + (1 if d1 > LATE_TOL else 0)
                F1 += wS * (t1 * inv_n_Mn + l1 * inv_n)
            if D and M1 > D:
                F1 += lam * (M1 - D) * inv_D
            if Cmax and cost1 > Cmax:
                F1 += lam * (cost1 - Cmax) * inv_Cmax

            return F1 - F0

        L_eb_i = float(self.L_eb[i])
        est_i = float(ctx.est_L[i])
        # Wide physical bracket covering both tempered & untempered heavy-tail error ratios [0.06, 5.0]
        lo = max(1.0, min(0.06 * est_i, 0.08 * L_eb_i))
        hi = max(5.0 * est_i, 4.5 * L_eb_i)

        df_eb = _delta_F(L_eb_i)
        df_lo = _delta_F(lo)
        df_hi = _delta_F(hi)

        self.probed[i] = True
        self.probed_count += 1

        # Censored / near-zero signal guard (Tobit upper bound when dF_obs is tiny)
        if dF_obs < 2.0 * q_obs:
            if df_eb >= 4.0 * q_obs and df_hi > df_lo + 1e-9:
                # True length must be much smaller than L_eb! Invert at upper bound 2.0*q_obs
                target = max(df_lo, 2.0 * q_obs)
                l_b, h_b = lo, hi
                for _ in range(18):
                    mid = 0.5 * (l_b + h_b)
                    if _delta_F(mid) < target:
                        l_b = mid
                    else:
                        h_b = mid
                L_cap = 0.5 * (l_b + h_b)
                if L_cap < L_eb_i:
                    self.L_twin[i] = max(0.20 * est_i, 0.65 * L_cap + 0.35 * L_eb_i)
                    self.mu_log[i] = math.log(self.L_twin[i])
                    self.sd_log[i] = min(float(self.sd_log[i]), 0.25)
            return

        if df_hi <= df_lo + 1e-9:
            return

        # 24-step exact monotone bisection
        if dF_obs <= df_lo:
            L_inv = lo
        elif dF_obs >= df_hi:
            L_inv = hi
        else:
            l_b, h_b = lo, hi
            for _ in range(24):
                mid = 0.5 * (l_b + h_b)
                if _delta_F(mid) < dF_obs:
                    l_b = mid
                else:
                    h_b = mid
            L_inv = 0.5 * (l_b + h_b)

        # Compute local log-slope d(dF)/d(log L) for exact Bayesian MAP precision weighting
        eps_r = 1.05
        slope_log = abs(_delta_F(L_inv * eps_r) - _delta_F(L_inv / eps_r)) / (2.0 * math.log(eps_r))
        if slope_log < 1e-9:
            return

        # Measurement noise variance in log-L space:
        # two 4-sig-fig readings (F_probe - F_base) -> variance q^2 / 6
        var_q = (q_obs * q_obs) / 6.0
        # Account for potential 1-task deadline jump ambiguity if base finish is near dl_i
        var_dl = 0.0
        if has_dl:
            fin_s_est = f_lo_s + L_inv * inv_ms
            if abs(fin_s_est - dl_i) < max(0.35 * L_inv * inv_ms, 0.08 * ctx.Mn):
                jump = wS * inv_n
                var_dl = 0.25 * jump * jump
        sigma_mips = 0.014 if mips_noisy else 0.002
        var_meas = (var_q + var_dl) / (slope_log * slope_log) + sigma_mips * sigma_mips

        sd_prior = max(float(self.sd_log[i]), 0.06)
        tau_prior = 1.0 / (sd_prior * sd_prior)
        tau_meas = 1.0 / max(var_meas, 1e-6)
        tau_post = tau_prior + tau_meas
        mu_post = (tau_prior * float(self.mu_log[i]) + tau_meas * math.log(L_inv)) / tau_post
        var_post = 1.0 / tau_post

        # Clamp strictly within wide physical sanity envelope [0.08*est, 4.50*est]
        L_post = math.exp(mu_post + 0.5 * var_post)
        L_post = max(0.08 * est_i, min(4.50 * est_i, L_post))
        self.L_twin[i] = L_post
        self.mu_log[i] = math.log(L_post)
        self.sd_log[i] = math.sqrt(var_post)

    def run_wave(
        self,
        tracker: OracleTracker,
        tg: TimeGuard,
        mips_hat: np.ndarray,
        B_target: np.ndarray,
        mips_noisy: bool,
        max_fe: int,
        cap_frac: float = 0.30,
        focus_tasks: set[int] | None = None,
        anchor_sol: tuple[list[int], list[float], float] | None = None,
    ) -> int:
        """Run one wave of interference-free differential task-length probing."""
        ctx = self.ctx
        if max_fe < 3 or tracker.remaining < 3 or not tg.has_budget(cap_frac):
            return 0

        q_floor = 0.001
        queue = self.plan_voi_tasks(mips_hat, q_floor=q_floor, min_snr=3.2, focus_tasks=focus_tasks)
        if not queue:
            return 0

        # Take as many highest-VOI tasks as fit in max_fe (accounting for ~1 base FE per sub-batch)
        # Estimate base overhead conservatively (~8% overhead)
        max_tasks = max(1, int(max_fe * 0.92))
        selected = queue[:max_tasks]

        # Group selected tasks by VM group, ordered by ascending RAM tier (SMALL -> MEDIUM -> LARGE -> XLARGE)
        by_group: dict[tuple, list[int]] = {}
        for i, gk, _ in selected:
            by_group.setdefault(gk, []).append(i)
        ordered_groups = sorted(by_group.keys(), key=lambda gk: (gk[3], gk[0], gk[1]))

        fe_start = tracker.used
        fe_limit = min(tracker.used + max_fe, tracker.budget)

        for gk in ordered_groups:
            if tracker.used >= fe_limit - 1 or not tg.has_budget(cap_frac):
                break
            glist = ctx.vm_groups[gk]
            if len(glist) < 2:
                continue
            jp = min(glist, key=lambda j: float(mips_hat[j]))
            srcs = [j for j in glist if j != jp]
            tasks_g = by_group[gk]

            # Reserve 1 low-load anchor VM outside srcs and jp (when possible) so min(B) stays pinned
            anchor_vm = -1
            for j in range(ctx.m):
                if j != jp and j not in srcs:
                    anchor_vm = j
                    break

            # Run 1 sub-batch per IPC call so L_twin updates immediately online for subsequent ballast!
            pos = 0
            fe_planned = tracker.used
            while pos < len(tasks_g) and fe_planned < fe_limit - 1 and tg.has_budget(cap_frac):
                packed_sols: list[tuple[list[int], list[float]]] = []
                packed_meta: list[tuple[int, list[int], list[list[int]], dict[int, int]]] = []

                while pos < len(tasks_g) and fe_planned < fe_limit - 1 and len(packed_sols) == 0:
                    rem_wave = fe_limit - fe_planned
                    rem_pack = 80 - len(packed_sols)
                    b = min(len(srcs), len(tasks_g) - pos, rem_wave - 1, rem_pack - 1, 60)
                    if b < 1:
                        break
                    batch_tasks = tasks_g[pos : pos + b]
                    pos += b
                    batch_set = set(batch_tasks)

                    bg_tasks = [t for t in range(ctx.n) if t not in batch_set]
                    bg_allowed = {j for j in range(ctx.m) if j != jp and j != anchor_vm}
                    if not bg_allowed:
                        bg_allowed = {j for j in range(ctx.m) if j != jp}
                    vm_tasks = build_cost_balanced_bg(ctx, self.L_twin, mips_hat, bg_tasks, bg_allowed, B_target)

                    if ctx.has_dl:
                        dl = ctx.dl_list
                        for j in range(ctx.m):
                            if ctx.pes_list[j] == 1 and len(vm_tasks[j]) > 1:
                                vm_tasks[j].sort(key=lambda t: (dl[t], t))

                    src_of_task: dict[int, int] = {}
                    for r, t in enumerate(batch_tasks):
                        js = srcs[r]
                        vm_tasks[js].append(t)
                        src_of_task[t] = js

                    max_other_C = 0.0
                    for j in range(ctx.m):
                        if j == jp:
                            continue
                        c_j = _exact_vm_C(ctx, self.L_twin, mips_hat, j, vm_tasks[j])
                        if c_j > max_other_C:
                            max_other_C = c_j
                    max_batch_et = max(float(self.L_twin[t]) / float(mips_hat[jp]) for t in batch_tasks)

                    cap_hat = ctx.pes * mips_hat
                    target_C = max(1.48 * max_other_C, max_other_C + 1.6 * max_batch_et)
                    if ctx.D:
                        target_C = max(1.32 * max_other_C, min(target_C, 1.85 * ctx.D))
                    target_W_jp = target_C * float(cap_hat[jp])

                    ballast_cands: list[tuple[int, float, int, int]] = []
                    is_2pe_jp = ctx.pes_list[jp] > 1
                    max_2pe_ballast = 0.14 * target_W_jp
                    for j in range(ctx.m):
                        if j == jp or j == anchor_vm:
                            continue
                        for t in vm_tasks[j]:
                            if t not in batch_set and ctx.elig_mat[t, jp]:
                                Lt = float(self.L_twin[t])
                                if is_2pe_jp and Lt > max_2pe_ballast:
                                    ballast_cands.append((2, Lt, t, j))
                                else:
                                    ballast_cands.append((0 if self.probed[t] else 1, -Lt, t, j))
                    ballast_cands.sort()

                    jp_tasks: list[int] = list(vm_tasks[jp])
                    jp_W = float(np.sum(self.L_twin[jp_tasks])) if jp_tasks else 0.0
                    moved_set: set[int] = set()
                    for _, _, t, _ in ballast_cands:
                        if jp_W >= target_W_jp:
                            break
                        Lt = float(self.L_twin[t])
                        if jp_W + Lt <= target_W_jp * 1.18 or jp_W < max_other_C * float(cap_hat[jp]) * 1.32:
                            jp_tasks.append(t)
                            moved_set.add(t)
                            jp_W += Lt
                    if moved_set:
                        for j in range(ctx.m):
                            if j != jp and vm_tasks[j]:
                                vm_tasks[j] = [t for t in vm_tasks[j] if t not in moved_set]

                    if ctx.pes_list[jp] >= 2:
                        jp_tasks, f_lo_jp_chk, f_hi_jp_chk = _balance_kpe_queue(
                            jp_tasks, self.L_twin, float(mips_hat[jp]), ctx.pes_list[jp]
                        )
                    else:
                        jp_tasks.sort(key=lambda t: -float(self.L_twin[t]))
                        f_hi_jp_chk = _exact_vm_C(ctx, self.L_twin, mips_hat, jp, jp_tasks)
                        f_lo_jp_chk = f_hi_jp_chk
                    vm_tasks[jp] = jp_tasks

                    def _pack_vmt(vmt: list[list[int]]) -> tuple[list[int], list[float]]:
                        aa = [0] * ctx.n
                        pp = [0.0] * ctx.n
                        for jj, tl in enumerate(vmt):
                            for rr, tt in enumerate(tl):
                                aa[tt] = jj
                                pp[tt] = float(rr)
                        return aa, pp

                    a_base, p_base = _pack_vmt(vm_tasks)
                    f_base_pred, _, _ = fast_eval_full(ctx, self.L_twin, mips_hat, a_base, p_base)
                    while f_base_pred > 8.3 and len(vm_tasks[jp]) > 2:
                        drop_k = max(1, len(vm_tasks[jp]) // 4)
                        dropped = vm_tasks[jp][-drop_k:]
                        vm_tasks[jp] = vm_tasks[jp][:-drop_k]
                        for dt in dropped:
                            dests = [j for j in ctx.elig_lists[dt] if j != jp and j != anchor_vm and j not in srcs[:b]]
                            if not dests:
                                dests = [j for j in ctx.elig_lists[dt] if j != jp]
                            if not dests:
                                vm_tasks[jp].append(dt)
                                continue
                            j_d = min(dests, key=lambda j: _exact_vm_C(ctx, self.L_twin, mips_hat, j, vm_tasks[j]))
                            vm_tasks[j_d].insert(0, dt)
                        if ctx.pes_list[jp] >= 2:
                            vm_tasks[jp], f_lo_jp_chk, f_hi_jp_chk = _balance_kpe_queue(
                                vm_tasks[jp], self.L_twin, float(mips_hat[jp]), ctx.pes_list[jp]
                            )
                        else:
                            f_hi_jp_chk = _exact_vm_C(ctx, self.L_twin, mips_hat, jp, vm_tasks[jp])
                            f_lo_jp_chk = f_hi_jp_chk
                        a_base, p_base = _pack_vmt(vm_tasks)
                        f_base_pred, _, _ = fast_eval_full(ctx, self.L_twin, mips_hat, a_base, p_base)

                    max_other_C_now = max(
                        (_exact_vm_C(ctx, self.L_twin, mips_hat, j, vm_tasks[j]) for j in range(ctx.m) if j != jp),
                        default=0.0,
                    )
                    if f_lo_jp_chk <= max_other_C_now * 1.06 or f_base_pred > 9.4:
                        continue

                    base_off = len(packed_sols)
                    packed_sols.append((a_base, p_base))
                    max_p_jp = float(len(vm_tasks[jp]))
                    for t in batch_tasks:
                        a_p = list(a_base)
                        p_p = list(p_base)
                        a_p[t] = jp
                        p_p[t] = max_p_jp
                        packed_sols.append((a_p, p_p))
                    packed_meta.append((base_off, batch_tasks, vm_tasks, src_of_task))
                    fe_planned += 1 + len(batch_tasks)

                if not packed_sols:
                    continue

                res_packed = tracker.eval_batch(packed_sols, update_best=False)
                fe_planned = tracker.used
                dl = ctx.dl_list
                wR = ctx.wR

                def _vm_prefix_stats(j: int, tlist: list[int]) -> tuple[float, float, float, float, float, int, float]:
                    inv_mj = 1.0 / float(mips_hat[j])
                    pes_j = ctx.pes_list[j]
                    rate_j = ctx.rate_list[j]
                    ta = 0.0
                    la = 0
                    fi = 0.0
                    if pes_j == 1:
                        t_acc = 0.0
                        for tt in tlist:
                            t_acc += float(self.L_twin[tt]) * inv_mj
                            if wR > 0.0:
                                fi += t_acc
                            if dl is not None:
                                d = t_acc - dl[tt]
                                if d > 0.0:
                                    ta += d
                                    if d > LATE_TOL:
                                        la += 1
                        return t_acc, t_acc, t_acc, t_acc * rate_j, ta, la, fi
                    elif pes_j == 2:
                        f0 = 0.0
                        f1 = 0.0
                        for tt in tlist:
                            e = float(self.L_twin[tt]) * inv_mj
                            if f0 <= f1:
                                f0 += e
                                fn = f0
                            else:
                                f1 += e
                                fn = f1
                            if wR > 0.0:
                                fi += fn
                            if dl is not None:
                                d = fn - dl[tt]
                                if d > 0.0:
                                    ta += d
                                    if d > LATE_TOL:
                                        la += 1
                        tot = f0 + f1
                        flo = f0 if f0 <= f1 else f1
                        fhi = f1 if f0 <= f1 else f0
                        return flo, fhi, 0.5 * tot, tot * rate_j, ta, la, fi
                    else:
                        f = [0.0] * pes_j
                        tot = 0.0
                        for tt in tlist:
                            e = float(self.L_twin[tt]) * inv_mj
                            tot += e
                            k = f.index(min(f))
                            f[k] += e
                            fn = f[k]
                            if wR > 0.0:
                                fi += fn
                            if dl is not None:
                                d = fn - dl[tt]
                                if d > 0.0:
                                    ta += d
                                    if d > LATE_TOL:
                                        la += 1
                        return min(f), max(f), tot / pes_j, tot * rate_j, ta, la, fi

                for base_off, batch_tasks, vm_tasks, src_of_task in packed_meta:
                    if base_off >= len(res_packed):
                        break
                    f_base_obs, ok_base = res_packed[base_off]
                    if not ok_base or f_base_obs is None or not math.isfinite(f_base_obs):
                        continue
                    q_obs = quantum_of(f_base_obs)

                    vm_C_b = [0.0] * ctx.m
                    vm_B_b = [0.0] * ctx.m
                    vm_cost_b = [0.0] * ctx.m
                    vm_tard_b = [0.0] * ctx.m
                    vm_late_b = [0] * ctx.m
                    vm_fin_b = [0.0] * ctx.m
                    pre_stats_vm: dict[int, tuple[float, float, float, float, float, int, float]] = {}

                    for j in range(ctx.m):
                        st_full = _vm_prefix_stats(j, vm_tasks[j])
                        vm_C_b[j] = st_full[1]
                        vm_B_b[j] = st_full[2]
                        vm_cost_b[j] = st_full[3]
                        vm_tard_b[j] = st_full[4]
                        vm_late_b[j] = st_full[5]
                        vm_fin_b[j] = st_full[6]
                        if j == jp:
                            pre_stats_vm[j] = st_full
                    for t in batch_tasks:
                        js = src_of_task[t]
                        pre_stats_vm[js] = _vm_prefix_stats(js, vm_tasks[js][:-1])

                    tot_B_b = sum(vm_B_b)
                    tot_cost_b = sum(vm_cost_b)
                    tot_tard_b = sum(vm_tard_b)
                    tot_late_b = sum(vm_late_b)
                    tot_fin_b = sum(vm_fin_b)
                    pre_p = pre_stats_vm[jp]

                    for idx, t in enumerate(batch_tasks):
                        p_idx = base_off + 1 + idx
                        if p_idx >= len(res_packed):
                            break
                        f_p_obs, ok_p = res_packed[p_idx]
                        if not ok_p or f_p_obs is None or not math.isfinite(f_p_obs):
                            continue
                        js = src_of_task[t]
                        max_C_oth = 0.0
                        max_B_oth = 0.0
                        min_B_oth = math.inf
                        for j in range(ctx.m):
                            if j == js or j == jp:
                                continue
                            if vm_C_b[j] > max_C_oth:
                                max_C_oth = vm_C_b[j]
                            if vm_B_b[j] > max_B_oth:
                                max_B_oth = vm_B_b[j]
                            if vm_B_b[j] < min_B_oth:
                                min_B_oth = vm_B_b[j]
                        if not math.isfinite(min_B_oth):
                            min_B_oth = 0.0
                        oth = (
                            max_C_oth,
                            max_B_oth,
                            min_B_oth,
                            tot_B_b - vm_B_b[js] - vm_B_b[jp],
                            tot_cost_b - vm_cost_b[js] - vm_cost_b[jp],
                            tot_tard_b - vm_tard_b[js] - vm_tard_b[jp],
                            tot_late_b - vm_late_b[js] - vm_late_b[jp],
                            tot_fin_b - vm_fin_b[js] - vm_fin_b[jp],
                        )
                        q_eff = max(q_obs, quantum_of(f_p_obs))
                        self._invert_task_o1(
                            t, js, jp, mips_hat, pre_stats_vm[js], pre_p, oth, f_p_obs - f_base_obs, q_eff, mips_noisy
                        )

        # Physics-based zero-FE unprobed scale calibration (ZERO out-of-domain extrapolation!):
        # 1) If probed tasks show near-exact est_length, blend unprobed toward est_length.
        # 2) Otherwise, when an Oracle-evaluated Phase-0 anchor schedule is available and unprobed
        #    tasks carry >= 6% of total work, bisect a single scalar alpha_u on L_eb[U] so
        #    F_twin(anchor; L_P, alpha_u * L_eb[U]) matches F_obs(anchor)!
        if self.probed_count >= 20:
            P = np.flatnonzero(self.probed)
            U = np.flatnonzero(~self.probed)
            if U.size > 0:
                err_est = float(np.median(np.abs(np.log(self.L_twin[P] / np.maximum(ctx.est_L[P], 1.0)))))
                err_eb = float(np.median(np.abs(np.log(self.L_twin[P] / np.maximum(self.L_eb[P], 1.0)))))
                if err_est < 0.06 and err_est < 0.35 * err_eb:
                    self.L_twin[U] = 0.85 * ctx.est_L[U] + 0.15 * self.L_eb[U]
                    self.mu_log[U] = np.log(self.L_twin[U])
                elif anchor_sol is not None and not mips_noisy:
                    a_anc, p_anc, f_anc_obs = anchor_sol
                    w_u = float(np.sum(self.L_eb[U]))
                    w_tot = float(np.sum(self.L_twin[P])) + w_u
                    u_share = (w_u / w_tot) if w_tot > 0.0 else 0.0
                    # Require meaningful unprobed workload share (>=14%) to prevent over-leveraging P residual onto U!
                    if math.isfinite(f_anc_obs) and u_share >= 0.14:
                        L_tmp = self.L_twin.copy()

                        def _f_at(alp: float) -> float:
                            L_tmp[U] = np.clip(self.L_eb[U] * alp, 0.25 * ctx.est_L[U], 2.2 * ctx.est_L[U])
                            return fast_eval_full(ctx, L_tmp, mips_hat, a_anc, p_anc)[0]

                        f_cur_a = _f_at(1.0)
                        if abs(f_cur_a - f_anc_obs) >= 0.035:
                            f_lo_a = _f_at(0.75)
                            f_hi_a = _f_at(1.40)
                            # Verify monotonicity and meaningful span before bisecting!
                            if f_hi_a - f_lo_a >= 0.04 and f_lo_a < f_cur_a < f_hi_a:
                                if f_anc_obs <= f_lo_a:
                                    alp_star = 0.75
                                elif f_anc_obs >= f_hi_a:
                                    alp_star = 1.40
                                else:
                                    la, ha = 0.75, 1.40
                                    for _ in range(12):
                                        ma = 0.5 * (la + ha)
                                        if _f_at(ma) < f_anc_obs:
                                            la = ma
                                        else:
                                            ha = ma
                                    alp_star = 0.5 * (la + ha)
                                # Sign-consistency guard against probed empirical ratio:
                                # avoids corrupting calibrated L_eb[U] from single-schedule bottleneck variance!
                                w_p_eb = float(np.sum(self.L_eb[P]))
                                p_rat = (float(np.sum(self.L_twin[P])) / w_p_eb) if w_p_eb > 0.0 else 1.0
                                sign_clash = (alp_star > 1.02 and p_rat < 0.985) or (alp_star < 0.98 and p_rat > 1.015)
                                if not sign_clash:
                                    # Scale damping smoothly with unprobed share so small U never over-swings
                                    w_damp = 0.75 * min(1.0, u_share / 0.25)
                                    alp_eff = max(0.80, min(1.32, w_damp * alp_star + (1.0 - w_damp)))
                                    L_new_u = np.clip(self.L_eb[U] * alp_eff, 0.25 * ctx.est_L[U], 2.2 * ctx.est_L[U])
                                    self.L_twin[U] = L_new_u
                                    self.mu_log[U] = np.log(np.maximum(L_new_u, 1.0))

        return tracker.used - fe_start


# ==============================================================================
# SECTION 7: Phase 3 — Within-VM Priority, Water-Filling Multi-Start,
#            Incremental VND (N1+N2+N3[1-2]+N4), Iterated Greedy & K-Pareto
# ==============================================================================

def _moore_hodgson_1pe(
    tlist: list[int], et_j: list[float], dl: list[float], edd_sorted: list[int] | None = None
) -> list[int]:
    """Exact Moore-Hodgson minimizing late task count, with SPT-ordered rejected tail."""
    edd = edd_sorted if edd_sorted is not None else sorted(tlist, key=lambda i: (dl[i], et_j[i], i))
    heap: list[tuple[float, int]] = []  # max-heap via (-et, task)
    t = 0.0
    rejected: list[int] = []
    for i in edd:
        e = et_j[i]
        t += e
        heapq.heappush(heap, (-e, i))
        if t > dl[i] + LATE_TOL:
            neg_e, drop = heapq.heappop(heap)
            t += neg_e  # subtract dropped et
            rejected.append(drop)
    if not rejected:
        return list(edd)
    rej_set = set(rejected)
    on_time = [i for i in edd if i not in rej_set]
    rejected.sort(key=lambda i: (et_j[i], dl[i], i))
    return on_time + rejected


def _moore_hodgson_2pe(
    tlist: list[int], et_j: list[float], dl: list[float], edd_sorted: list[int] | None = None
) -> list[int]:
    """2-PE Moore-Hodgson heuristic: simulate 2 PEs in EDD order, deferring heaviest late blocker."""
    edd = edd_sorted if edd_sorted is not None else sorted(tlist, key=lambda i: (dl[i], et_j[i], i))
    f0 = 0.0
    f1 = 0.0
    h0: list[tuple[float, int]] = []
    h1: list[tuple[float, int]] = []
    rejected: list[int] = []
    for i in edd:
        e = et_j[i]
        if f0 <= f1:
            f0 += e
            heapq.heappush(h0, (-e, i))
            if f0 > dl[i] + LATE_TOL:
                neg_e, drop = heapq.heappop(h0)
                f0 += neg_e
                rejected.append(drop)
        else:
            f1 += e
            heapq.heappush(h1, (-e, i))
            if f1 > dl[i] + LATE_TOL:
                neg_e, drop = heapq.heappop(h1)
                f1 += neg_e
                rejected.append(drop)
    if not rejected:
        return list(edd)
    rej_set = set(rejected)
    on_time = [i for i in edd if i not in rej_set]
    rejected.sort(key=lambda i: (-et_j[i], dl[i], i))  # LPT on late tail balances 2 PEs!
    return on_time + rejected


def _moore_hodgson_tard_1pe(
    tlist: list[int],
    et_j: list[float],
    dl: list[float],
    B_j: float,
    inv_Mn: float,
    beta: float,
    edd_sorted: list[int] | None = None,
) -> list[int]:
    """Tardiness-aware Moore-Hodgson for SOKA SLA = late/n + avg_tard/Mn: rejects max e/(1 + beta*tard_tail)."""
    edd = edd_sorted if edd_sorted is not None else sorted(tlist, key=lambda i: (dl[i], et_j[i], i))
    heap: list[tuple[float, float, int]] = []
    t = 0.0
    rejected: list[int] = []
    for i in edd:
        e = et_j[i]
        t += e
        tt = (B_j - dl[i]) * inv_Mn
        if tt < 0.0:
            tt = 0.0
        sc = e / (1.0 + beta * tt)
        heapq.heappush(heap, (-sc, e, i))
        if t > dl[i] + LATE_TOL:
            _, e_drop, drop = heapq.heappop(heap)
            t -= e_drop
            rejected.append(drop)
    if not rejected:
        return list(edd)
    rej_set = set(rejected)
    on_time = [i for i in edd if i not in rej_set]
    rejected.sort(key=lambda i: (et_j[i], -dl[i], i))
    return on_time + rejected


def _moore_hodgson_tard_2pe(
    tlist: list[int],
    et_j: list[float],
    dl: list[float],
    B_j: float,
    inv_Mn: float,
    beta: float,
    edd_sorted: list[int] | None = None,
) -> list[list[int]]:
    """2-PE tardiness-aware Moore-Hodgson returning both LPT-tail and SPT-tail variants."""
    edd = edd_sorted if edd_sorted is not None else sorted(tlist, key=lambda i: (dl[i], et_j[i], i))
    f0 = 0.0
    f1 = 0.0
    h0: list[tuple[float, float, int]] = []
    h1: list[tuple[float, float, int]] = []
    rejected: list[int] = []
    for i in edd:
        e = et_j[i]
        tt = (B_j - dl[i]) * inv_Mn
        if tt < 0.0:
            tt = 0.0
        sc = e / (1.0 + beta * tt)
        if f0 <= f1:
            f0 += e
            heapq.heappush(h0, (-sc, e, i))
            if f0 > dl[i] + LATE_TOL:
                _, e_drop, drop = heapq.heappop(h0)
                f0 -= e_drop
                rejected.append(drop)
        else:
            f1 += e
            heapq.heappush(h1, (-sc, e, i))
            if f1 > dl[i] + LATE_TOL:
                _, e_drop, drop = heapq.heappop(h1)
                f1 -= e_drop
                rejected.append(drop)
    if not rejected:
        e_copy = list(edd)
        return [e_copy]
    rej_set = set(rejected)
    on_time = [i for i in edd if i not in rej_set]
    rej_lpt = sorted(rejected, key=lambda i: (-et_j[i], -dl[i], i))
    rej_spt = sorted(rejected, key=lambda i: (et_j[i], -dl[i], i))
    return [on_time + rej_lpt, on_time + rej_spt]


def _interleave_2pe_queues(q0: list[int], q1: list[int], et_j: list[float]) -> list[int]:
    """Convert any pair of ordered 2-PE queues (q0, q1) into an exact realizable priority sequence."""
    out: list[int] = []
    i0 = 0
    i1 = 0
    n0 = len(q0)
    n1 = len(q1)
    f0 = 0.0
    f1 = 0.0
    while i0 < n0 or i1 < n1:
        if i0 < n0 and (i1 >= n1 or f0 <= f1):
            t = q0[i0]
            out.append(t)
            f0 += et_j[t]
            i0 += 1
        else:
            t = q1[i1]
            out.append(t)
            f1 += et_j[t]
            i1 += 1
    return out


def _best_1pe_order_fast(
    tlist: list[int], et_j: list[float], dl: list[float] | None, inv_Mn: float
) -> tuple[list[int], float, float, int]:
    """Return best 1-PE order (ord, C, tard, late) minimizing late + tard*inv_Mn."""
    ln = len(tlist)
    if ln == 0:
        return [], 0.0, 0.0, 0
    if ln == 1:
        t0 = tlist[0]
        e0 = et_j[t0]
        if dl is None:
            return [t0], e0, 0.0, 0
        d0 = e0 - dl[t0]
        return [t0], e0, (d0 if d0 > 0.0 else 0.0), (1 if d0 > LATE_TOL else 0)
    if dl is None:
        return list(tlist), sum(et_j[i] for i in tlist), 0.0, 0
    edd = sorted(tlist, key=lambda i: (dl[i], et_j[i], i))
    t = 0.0
    td0 = 0.0
    lt0 = 0
    for i in edd:
        t += et_j[i]
        d = t - dl[i]
        if d > 0.0:
            td0 += d
            if d > LATE_TOL:
                lt0 += 1
    if lt0 == 0:
        return edd, t, td0, 0
    best_ord, best_c, best_td, best_lt = edd, t, td0, lt0
    best_sla = lt0 + td0 * inv_Mn
    for cand in (
        _moore_hodgson_1pe(tlist, et_j, dl, edd_sorted=edd),
        _moore_hodgson_tard_1pe(tlist, et_j, dl, t, inv_Mn, 6.0, edd_sorted=edd),
    ):
        tc = 0.0
        td = 0.0
        lt = 0
        for i in cand:
            tc += et_j[i]
            d = tc - dl[i]
            if d > 0.0:
                td += d
                if d > LATE_TOL:
                    lt += 1
        sc = lt + td * inv_Mn
        if sc < best_sla - 1e-12:
            best_sla = sc
            best_ord, best_c, best_td, best_lt = cand, tc, td, lt
    return best_ord, best_c, best_td, best_lt


def _optimize_2pe_partition(
    state: TwinState, j: int, smooth_c_w: float = 0.0
) -> list[int] | None:
    """Direct 2-PE partition optimizer: eliminates 2-PE makespan skew AND optimizes 1-PE SLA per core,
    then interleaves (Q0, Q1) in exact start-time order so greedy 2-PE dispatch reproduces it identically!
    """
    tlist = state.vm_tasks[j]
    k = len(tlist)
    if k <= 2 or k > 52 or state.ctx.pes_list[j] != 2 or state.ctx.wR > 0.0:
        return None
    mod = state.model
    et_j = mod.et_vm[j]
    dl = mod.dl_eff_list
    inv_Mn = mod.inv_Mn
    bt_j = mod.B_target_list[j]
    B_j = state.vm_B[j]
    cost_j = state.vm_cost[j]
    fin_j = state.vm_fin[j]

    lpt = sorted(tlist, key=lambda i: (-et_j[i], i))
    s0: list[int] = []
    s1: list[int] = []
    w0 = 0.0
    w1 = 0.0
    for i in lpt:
        if w0 <= w1:
            s0.append(i)
            w0 += et_j[i]
        else:
            s1.append(i)
            w1 += et_j[i]

    q0, c0, td0, lt0 = _best_1pe_order_fast(s0, et_j, dl, inv_Mn)
    q1, c1, td1, lt1 = _best_1pe_order_fast(s1, et_j, dl, inv_Mn)

    def _sc(ca: float, tda: float, lta: int, cb: float, tdb: float, ltb: int) -> float:
        cm = ca if ca >= cb else cb
        o = state.eval_1vm_obj(j, (cm, B_j, cost_j, tda + tdb, lta + ltb, fin_j))
        o += 1e-5 * cm * inv_Mn
        if smooth_c_w > 0.0 and cm > bt_j:
            o += smooth_c_w * (cm - bt_j) * inv_Mn
        return o

    cur_sc = _sc(c0, td0, lt0, c1, td1, lt1)
    max_rounds = 3 if state.ctx.n >= 700 else 5
    for _ in range(max_rounds):
        improved = False
        if k <= 40:
            for src0 in (True, False):
                src, dst = (s0, s1) if src0 else (s1, s0)
                if len(src) <= 1:
                    continue
                for idx in range(len(src)):
                    u = src[idx]
                    ns = src[:idx] + src[idx + 1 :]
                    nd = dst + [u]
                    qs, cs, tds, lts = _best_1pe_order_fast(ns, et_j, dl, inv_Mn)
                    qd, cd, tdd, ltd = _best_1pe_order_fast(nd, et_j, dl, inv_Mn)
                    o = _sc(cs, tds, lts, cd, tdd, ltd)
                    if o < cur_sc - 1e-11:
                        cur_sc = o
                        if src0:
                            s0, s1, q0, c0, td0, lt0, q1, c1, td1, lt1 = ns, nd, qs, cs, tds, lts, qd, cd, tdd, ltd
                        else:
                            s1, s0, q1, c1, td1, lt1, q0, c0, td0, lt0 = ns, nd, qs, cs, tds, lts, qd, cd, tdd, ltd
                        improved = True
                        break
                if improved:
                    break
        if improved:
            continue
        c0_idx = sorted(range(len(s0)), key=lambda idx: -et_j[s0[idx]])[:8]
        c1_idx = sorted(range(len(s1)), key=lambda idx: -et_j[s1[idx]])[:8]
        best_sw = None
        for i0 in c0_idx:
            u = s0[i0]
            for i1 in c1_idx:
                v = s1[i1]
                if abs(et_j[u] - et_j[v]) < 1e-6 and (dl is None or abs(dl[u] - dl[v]) < 1e-6):
                    continue
                ns0 = list(s0)
                ns0[i0] = v
                ns1 = list(s1)
                ns1[i1] = u
                q0n, c0n, td0n, lt0n = _best_1pe_order_fast(ns0, et_j, dl, inv_Mn)
                q1n, c1n, td1n, lt1n = _best_1pe_order_fast(ns1, et_j, dl, inv_Mn)
                o = _sc(c0n, td0n, lt0n, c1n, td1n, lt1n)
                if o < cur_sc - 1e-11:
                    cur_sc = o
                    best_sw = (ns0, ns1, q0n, c0n, td0n, lt0n, q1n, c1n, td1n, lt1n)
        if best_sw is not None:
            s0, s1, q0, c0, td0, lt0, q1, c1, td1, lt1 = best_sw
            improved = True
        if not improved:
            break
    return _interleave_2pe_queues(q0, q1, et_j)


def _polish_2pe_partitions(state: TwinState, tg: TimeGuard, cap_frac: float, smooth_c_w: float = 0.0) -> int:
    """Run direct 2-PE partition-to-priority polish once on bottleneck/skewed/late 2-PE VMs (<30ms total)."""
    ctx = state.ctx
    if not ctx.multi_vms or ctx.wR > 0.0:
        return 0
    mod = state.model
    inv_Mn = mod.inv_Mn
    bt = mod.B_target_list
    moved = 0
    for j in ctx.multi_vms:
        if not tg.has_budget(cap_frac):
            break
        if ctx.pes_list[j] != 2:
            continue
        k = len(state.vm_tasks[j])
        if k <= 2 or k > 52:
            continue
        skew = state.vm_C[j] - state.vm_B[j]
        if not (
            j == state.max_C_idx
            or state.vm_C[j] > 0.96 * state.max_C
            or skew > 0.010 * max(bt[j], 1.0)
            or (state.vm_late[j] > 0 and ctx.n < 900)
        ):
            continue
        cur_st = (state.vm_C[j], state.vm_B[j], state.vm_cost[j], state.vm_tard[j], state.vm_late[j], state.vm_fin[j])
        cur_o = state.eval_1vm_obj(j, cur_st) + 1e-5 * cur_st[0] * inv_Mn
        if smooth_c_w > 0.0 and cur_st[0] > bt[j]:
            cur_o += smooth_c_w * (cur_st[0] - bt[j]) * inv_Mn
        p2_ord = _optimize_2pe_partition(state, j, smooth_c_w=smooth_c_w)
        if p2_ord is not None:
            st2 = state.eval_vm(j, p2_ord)
            o2 = state.eval_1vm_obj(j, st2) + 1e-5 * st2[0] * inv_Mn
            if smooth_c_w > 0.0 and st2[0] > bt[j]:
                o2 += smooth_c_w * (st2[0] - bt[j]) * inv_Mn
            if o2 < cur_o - 1e-11:
                state.commit_1vm(j, p2_ord, st2)
                moved += 1
    return moved


def optimize_vm_order(
    state: TwinState,
    j: int,
    full_polish: bool = True,
    smooth_c_w: float = 0.0,
    allow_anchor_pin: bool = True,
) -> bool:
    """Optimize execution priority order on VM j to minimize exact global objective."""
    tlist = state.vm_tasks[j]
    k = len(tlist)
    if k <= 1:
        return False
    ctx = state.ctx
    mod = state.model
    et_j = mod.et_vm[j]
    pes_j = ctx.pes_list[j]
    dl = mod.dl_eff_list
    bt_j = mod.B_target_list[j]
    inv_Mn = mod.inv_Mn
    B_j = state.vm_B[j]

    def _score_1vm(st_v: tuple[float, float, float, float, int, float]) -> float:
        o = state.eval_1vm_obj(j, st_v)
        if pes_j >= 2:
            # Tiny C_j tie-break shatters multi-VM makespan ties; smooth_c_w breaks 2-PE skew plateaus!
            o += 1e-5 * st_v[0] * inv_Mn
            if smooth_c_w > 0.0 and st_v[0] > bt_j:
                o += smooth_c_w * (st_v[0] - bt_j) * inv_Mn
        return o

    cur_stats = (state.vm_C[j], state.vm_B[j], state.vm_cost[j], state.vm_tard[j], state.vm_late[j], state.vm_fin[j])
    best_obj = _score_1vm(cur_stats)
    best_ord = tlist
    best_st = cur_stats
    improved = False

    cands: list[list[int]] = []
    if dl is None:
        if pes_j == 1:
            if ctx.wR > 0.0:
                cands.append(sorted(tlist, key=lambda i: (et_j[i], i)))
        else:
            cands.append(sorted(tlist, key=lambda i: (-et_j[i], i)))  # LPT minimizes 2-PE makespan
            if ctx.wR > 0.0:
                cands.append(sorted(tlist, key=lambda i: (et_j[i], i)))
    elif pes_j == 1:
        cands.append(sorted(tlist, key=lambda i: (dl[i], i)))
        cands.append(_moore_hodgson_1pe(tlist, et_j, dl))
        if state.vm_late[j] > 0 or full_polish:
            betas = (2.5, 10.0, 28.0) if full_polish else (4.5,)
            for b_t in betas:
                cands.append(_moore_hodgson_tard_1pe(tlist, et_j, dl, B_j, inv_Mn, b_t))
            if full_polish:
                cands.append(sorted(tlist, key=lambda i: (dl[i] - et_j[i], i)))
        if state.vm_late[j] > 2:
            cands.append(sorted(tlist, key=lambda i: (et_j[i] + 0.5 * dl[i], i)))
        # Tail-Anchor Pinning & Max-DL Tail (1-PE): run only under full_polish + allow_anchor_pin (avoids Wave-1 noise!)
        if full_polish and allow_anchor_pin:
            ancs1 = sorted((i for i in tlist if dl[i] >= 0.96 * B_j), key=lambda i: (-dl[i], -et_j[i], i))
            if ancs1 and len(ancs1) < k:
                a0 = ancs1[0]
                rest1 = [i for i in tlist if i != a0]
                cands.append(_moore_hodgson_1pe(rest1, et_j, dl) + [a0])
                cands.append(_moore_hodgson_tard_1pe(rest1, et_j, dl, B_j, inv_Mn, 10.0) + [a0])
            elif state.vm_late[j] > 0:
                lo1 = max(tlist, key=lambda i: (dl[i], et_j[i]))
                rest1 = [i for i in tlist if i != lo1]
                cands.append(_moore_hodgson_1pe(rest1, et_j, dl) + [lo1])
    else:
        # 2-PE rich portfolio: EDD, 2-PE MH, tardiness-aware MH, LPT, Heavy-Front + EDD,
        # Tail-Anchor Pinning (fixes anchors run early instead of tail!), and Tight-Prefix + LPT!
        edd = sorted(tlist, key=lambda i: (dl[i], i))
        lpt = sorted(tlist, key=lambda i: (-et_j[i], i))
        cands.append(edd)
        cands.append(_moore_hodgson_2pe(tlist, et_j, dl))
        cands.append(lpt)
        if k >= 2:
            cands.append([lpt[0]] + [i for i in edd if i != lpt[0]])
        if k >= 3:
            s2 = {lpt[0], lpt[1]}
            cands.append([lpt[0], lpt[1]] + [i for i in edd if i not in s2])
        if state.vm_late[j] > 0 or full_polish:
            betas2 = (2.5, 12.0) if full_polish else (6.0,)
            for b_t in betas2:
                cands.extend(_moore_hodgson_tard_2pe(tlist, et_j, dl, B_j, inv_Mn, b_t))
        thresh = 0.22 * B_j
        heavy_slack = [i for i in lpt if et_j[i] >= thresh and dl[i] >= et_j[i] - LATE_TOL]
        if len(heavy_slack) > 2 and len(heavy_slack) < k:
            hs = set(heavy_slack)
            cands.append(heavy_slack + [i for i in edd if i not in hs])
        # Tail-Anchor Pinning on multi-PE: run under full_polish + allow_anchor_pin (fixes VM16 without Wave-1 jitter!)
        if full_polish and allow_anchor_pin:
            ancs2 = sorted((i for i in tlist if dl[i] >= 0.96 * B_j), key=lambda i: (-dl[i], -et_j[i], i))
            if ancs2:
                for na in (1, min(pes_j, len(ancs2))) if len(ancs2) >= 2 else (1,):
                    if na >= k:
                        continue
                    pinned = ancs2[:na]
                    pset = set(pinned)
                    rest2 = [i for i in tlist if i not in pset]
                    cands.append(_moore_hodgson_2pe(rest2, et_j, dl) + pinned)
                    cands.append([i for i in edd if i not in pset] + pinned)
                    cands.extend(r2 + pinned for r2 in _moore_hodgson_tard_2pe(rest2, et_j, dl, B_j, inv_Mn, 8.0))
        if full_polish and allow_anchor_pin and state.vm_late[j] > 0:
            # Max-DL Tail Pinning (slashes avg_tard/Mn when lane must be late) + Tight-Prefix + LPT!
            loosest = sorted(tlist, key=lambda i: (-dl[i], -et_j[i], i))[: min(pes_j, k - 1)]
            if loosest:
                pset_l = set(loosest)
                rest_l = [i for i in tlist if i not in pset_l]
                cands.append(_moore_hodgson_2pe(rest_l, et_j, dl) + loosest)
            tight2 = [i for i in edd if dl[i] < 0.72 * B_j]
            loose2 = [i for i in lpt if dl[i] >= 0.72 * B_j]
            if tight2 and loose2:
                cands.append(_moore_hodgson_2pe(tight2, et_j, dl) + loose2)
                cands.append(tight2 + loose2)

    for ord_c in cands:
        st = state.eval_vm(j, ord_c)
        o = _score_1vm(st)
        if o < best_obj - 1e-11:
            best_obj = o
            best_ord = ord_c
            best_st = st
            improved = True

    # Targeted local order refinement when SLA violations exist or 2-PE makespan is bottleneck
    if full_polish and k <= 64:
        ord_cur = list(best_ord)
        if dl is not None and best_st[4] > 0:
            # Exact All-Position Late-Task Early-Insert Rescue (1-PE & multi-PE!), worst tardiness first!
            late_pairs: list[tuple[float, int]] = []
            if pes_j == 1:
                t_acc = 0.0
                for tid in ord_cur:
                    t_acc += et_j[tid]
                    lat = t_acc - dl[tid]
                    if lat > LATE_TOL and et_j[tid] <= dl[tid] + LATE_TOL:
                        late_pairs.append((lat, tid))
            else:
                f_pe = [0.0] * pes_j
                for tid in ord_cur:
                    e = et_j[tid]
                    k_pe = (0 if f_pe[0] <= f_pe[1] else 1) if pes_j == 2 else f_pe.index(min(f_pe))
                    f_pe[k_pe] += e
                    lat = f_pe[k_pe] - dl[tid]
                    if lat > LATE_TOL and e <= dl[tid] + LATE_TOL:
                        late_pairs.append((lat, tid))
            # Snapshot worst-tardiness task IDs so earlier moves never invalidate later indices!
            late_pairs.sort(key=lambda x: -x[0])
            late_ids = [tid for _, tid in late_pairs[:6]]
            for tid_l in late_ids:
                p_i = ord_cur.index(tid_l)
                if p_i <= 0:
                    continue
                item = ord_cur.pop(p_i)
                best_q = p_i
                if k <= 40:
                    qs: tuple[int, ...] | range = range(p_i)
                else:
                    qs = tuple(sorted({q for q in (0, 1, p_i // 4, p_i // 2, (3 * p_i) // 4) if 0 <= q < p_i}))
                for target_q in qs:
                    if target_q >= len(ord_cur):
                        continue
                    ord_cur.insert(target_q, item)
                    st = state.eval_vm(j, ord_cur)
                    o = _score_1vm(st)
                    if o < best_obj - 1e-11:
                        best_obj = o
                        best_ord = list(ord_cur)
                        best_st = st
                        best_q = target_q
                        improved = True
                    ord_cur.pop(target_q)
                ord_cur.insert(best_q, item)
            # Adjacent swap passes + deferring worst late blocker to end
            for _ in range(2):
                changed = False
                for p in range(k - 1):
                    ord_cur[p], ord_cur[p + 1] = ord_cur[p + 1], ord_cur[p]
                    st = state.eval_vm(j, ord_cur)
                    o = _score_1vm(st)
                    if o < best_obj - 1e-11:
                        best_obj = o
                        best_ord = list(ord_cur)
                        best_st = st
                        improved = True
                        changed = True
                    else:
                        ord_cur[p], ord_cur[p + 1] = ord_cur[p + 1], ord_cur[p]
                if not changed:
                    break
            # Try moving each of up to 4 longest tasks (by task ID, avoiding stale indices!) to end
            long_ids = sorted(ord_cur, key=lambda tid: -et_j[tid])[:4]
            for tid in long_ids:
                p = ord_cur.index(tid)
                if p >= k - 1:
                    continue
                ord_cur.pop(p)
                ord_cur.append(tid)
                st = state.eval_vm(j, ord_cur)
                o = _score_1vm(st)
                if o < best_obj - 1e-11:
                    best_obj = o
                    best_ord = list(ord_cur)
                    best_st = st
                    improved = True
                else:
                    ord_cur.pop()
                    ord_cur.insert(p, tid)
        elif pes_j >= 2 and (j == state.max_C_idx or best_st[0] > 0.94 * state.max_C or best_st[0] > 1.01 * bt_j):
            # 2-PE bottleneck makespan balance: try moving any of last 4 tasks earlier
            for p in range(max(1, k - 4), k):
                item = ord_cur.pop(p)
                for q in (0, 1, min(2, len(ord_cur))):
                    ord_cur.insert(q, item)
                    st = state.eval_vm(j, ord_cur)
                    o = _score_1vm(st)
                    if o < best_obj - 1e-11:
                        best_obj = o
                        best_ord = list(ord_cur)
                        best_st = st
                        improved = True
                        break
                    ord_cur.pop(q)
                else:
                    ord_cur.insert(p, item)

    if improved:
        state.commit_1vm(j, best_ord, best_st)
    return improved


def _insert_task_sorted(tlist: list[int], i: int, key_arr: list[float] | None) -> list[int]:
    """Return new list with task i inserted into the sorted on-time prefix (safe for Moore-Hodgson lists)."""
    if not tlist:
        return [i]
    if key_arr is None:
        return tlist + [i]
    ki = key_arr[i]
    # Forward scan stops at first element > (ki, i), preserving Moore-Hodgson rejected tails!
    pos = len(tlist)
    for idx, u in enumerate(tlist):
        ku = key_arr[u]
        if ku > ki or (ku == ki and u > i):
            pos = idx
            break
    res = list(tlist)
    res.insert(pos, i)
    return res


def build_wf_seeds(model: TwinModel, modes: Sequence[int] | None = None) -> list[TwinState]:
    """Build deterministic LP-guided Water-Filling constructive seeds (all 6 by default, or selected modes)."""
    ctx = model.ctx
    n, m = ctx.n, ctx.m
    L = model.L_list
    mips = model.mips_list
    pes = ctx.pes_list
    rate = ctx.rate_list
    dl = model.dl_eff_list
    Bt = model.B_target_list
    c_mi = [rate[j] / mips[j] for j in range(m)]
    c_min = min(c_mi)
    c_span = max(max(c_mi) - c_min, 1e-12)
    elig_lists = ctx.elig_lists

    # Task orderings
    ord_lpt = sorted(range(n), key=lambda i: (-int(ctx.ram_req[i]), -L[i], i))
    ord_pure_lpt = sorted(range(n), key=lambda i: (-L[i], i))
    if dl is not None:
        ord_edd = sorted(range(n), key=lambda i: (dl[i], -L[i], i))
        ord_slack = sorted(range(n), key=lambda i: (dl[i] - L[i] / ctx.mean_mips, -L[i], i))
    else:
        ord_edd = list(ord_lpt)
        ord_slack = sorted(range(n), key=lambda i: (L[i], i))

    def _construct(order: list[int], mode: int) -> TwinState:
        vm_tasks: list[list[int]] = [[] for _ in range(m)]
        vm_B = [0.0] * m
        vm_pe = [[0.0] * pes[j] for j in range(m)]
        cost_acc = 0.0
        Cmax = ctx.Cmax
        has_cap = Cmax is not None

        # Precompute fastest eligible speed for each task to enforce speed-feasibility!
        max_elig_mips = [max(mips[j] for j in elig_lists[i]) for i in range(n)]
        # Identify rare tail-anchor tasks (dl >= 0.92 * B_target_mean) to spread across distinct VMs
        Bt_mean = sum(Bt) / m if m > 0 else 1.0
        vm_has_anchor = [False] * m

        for i in order:
            Li = L[i]
            dli = dl[i] if dl is not None else math.inf
            can_meet_somewhere = (dl is not None) and (Li / max_elig_mips[i] <= dli + LATE_TOL)
            is_anchor = (dl is not None) and (dli >= 0.92 * Bt_mean)
            best_j = elig_lists[i][0]
            best_sc = math.inf

            for j in elig_lists[i]:
                et = Li / mips[j]
                nb = vm_B[j] + et / pes[j]
                pl = vm_pe[j]
                if len(pl) == 1:
                    fin = pl[0] + et
                elif len(pl) == 2:
                    fin = (pl[0] if pl[0] <= pl[1] else pl[1]) + et
                else:
                    fin = min(pl) + et

                bt_j = Bt[j] if Bt[j] > 1e-6 else 1e-6
                fill = nb / bt_j
                over = max(0.0, nb - bt_j) / ctx.Mn
                sla_p = 0.0
                if dl is not None:
                    if can_meet_somewhere and et > dli + LATE_TOL:
                        sla_p += 1.6 + (et - dli) / ctx.Mn
                    elif fin > dli + LATE_TOL:
                        sla_p += (fin - dli) / ctx.Mn + 0.35
                anchor_bonus = (-0.18 if (is_anchor and not vm_has_anchor[j]) else 0.0)
                c_norm = (c_mi[j] - c_min) / c_span
                cost_p = c_norm * (Li * c_mi[j]) / ctx.Cn
                if has_cap:
                    nc = cost_acc + et * rate[j]
                    if nc > 0.97 * Cmax:
                        cost_p += 12.0 * (nc - 0.97 * Cmax) / Cmax

                if mode == 0:
                    sc = 1.0 * fill + 2.5 * over + 1.4 * sla_p + anchor_bonus + (2.0 if has_cap else 0.3) * cost_p
                elif mode == 1:
                    sc = 0.85 * fill + 2.0 * over + 3.2 * sla_p + anchor_bonus + (2.5 if has_cap else 0.25) * cost_p
                elif mode == 2:
                    sc = 0.9 * fill + 2.2 * over + 2.4 * sla_p + anchor_bonus + (2.0 if has_cap else 0.2) * cost_p
                elif mode == 3:
                    sc = 1.6 * (fin / ctx.Mn) + 0.6 * fill + 1.8 * over + 1.6 * sla_p + anchor_bonus + (3.0 if has_cap else 0.35) * cost_p
                elif mode == 4:
                    if has_cap:
                        sc = 0.65 * fill + 1.5 * over + 1.2 * sla_p + 8.0 * cost_p + 0.4 * c_norm
                    else:
                        # Zero-skew Giant-Safe Balanced seed: penalizes fin > bt_j on multi-PE directly!
                        fin_over = max(0.0, fin - bt_j) / ctx.Mn
                        sc = 1.15 * fill + 2.6 * over + 1.8 * fin_over + 2.2 * sla_p + anchor_bonus + 0.15 * cost_p
                else:
                    sc = 0.8 * fill + 1.8 * over + 5.5 * sla_p + 1.5 * anchor_bonus + (4.0 if has_cap else 0.25) * cost_p

                if sc < best_sc:
                    best_sc = sc
                    best_j = j

            vm_tasks[best_j].append(i)
            if is_anchor:
                vm_has_anchor[best_j] = True
            et = Li / mips[best_j]
            vm_B[best_j] += et / pes[best_j]
            cost_acc += et * rate[best_j]
            pl = vm_pe[best_j]
            if len(pl) == 1:
                pl[0] += et
            elif len(pl) == 2:
                if pl[0] <= pl[1]:
                    pl[0] += et
                else:
                    pl[1] += et
            else:
                k_pe = pl.index(min(pl))
                pl[k_pe] += et

        st = TwinState(model, vm_tasks)
        for j in range(m):
            optimize_vm_order(st, j, full_polish=False, smooth_c_w=(0.25 if pes[j] >= 2 else 0.0))
        st.dirty_vms.clear()
        return st

    configs = [
        (ord_lpt, 0),
        (ord_edd, 1),
        (ord_slack, 2),
        (ord_pure_lpt, 3),
        (ord_lpt, 4),
        (ord_edd, 5),
    ]
    if modes is not None:
        mset = set(modes)
        configs = [cfg for cfg in configs if cfg[1] in mset]
    return [_construct(o, md) for o, md in configs]


def _candidate_dest_vms(
    state: TwinState,
    i: int,
    cur_vm: int,
    vms_by_B: list[int] | None = None,
    vms_by_C: list[int] | None = None,
) -> list[int]:
    """Smart-filtered <=20 eligible candidate destination VMs for task i (O(m) cached scan, zero re-sort!)."""
    elig = state.ctx.elig_lists[i]
    if len(elig) <= 20:
        return [j for j in elig if j != cur_vm]
    mod = state.model
    elig_set = state.ctx.elig_sets[i]
    cands: list[int] = []
    seen = {cur_vm}

    # 6 lowest-B VMs, 5 lowest-C VMs, 5 cheapest VMs, 4 fastest VMs
    src_b = vms_by_B if vms_by_B is not None else sorted(elig, key=state.vm_B.__getitem__)
    cnt = 0
    for j in src_b:
        if j in elig_set and j not in seen:
            seen.add(j)
            cands.append(j)
            cnt += 1
            if cnt >= 6:
                break
    src_c = vms_by_C if vms_by_C is not None else sorted(elig, key=state.vm_C.__getitem__)
    cnt = 0
    for j in src_c:
        if j in elig_set and j not in seen:
            seen.add(j)
            cands.append(j)
            cnt += 1
            if cnt >= 5:
                break
    cnt = 0
    for j in mod.cheapest_vms:
        if j in elig_set and j not in seen:
            seen.add(j)
            cands.append(j)
            cnt += 1
            if cnt >= 5:
                break
    cnt = 0
    for j in mod.fastest_vms:
        if j in elig_set and j not in seen:
            seen.add(j)
            cands.append(j)
            cnt += 1
            if cnt >= 4:
                break
    return cands


def vnd_polish(
    state: TwinState,
    tg: TimeGuard,
    cap_frac: float,
    max_passes: int = 8,
    use_l2_decay: bool = True,
    allow_n3: bool = True,
    run_sla_swap: bool = True,
    allow_anchor_pin: bool = True,
) -> None:
    """Fast incremental VND: N1 exact-pruned relocate, N2 1-1 swap, N3 O(k) 1-2 swap, N2_SLA, N4 priority."""
    ctx = state.ctx
    mod = state.model
    m = ctx.m
    n = ctx.n
    key_ins = mod.dl_eff_list if ctx.has_dl else (mod.L_list if ctx.wR > 0.0 else None)

    for p_idx in range(max_passes):
        if not tg.has_budget(cap_frac):
            break
        l2_w = (0.045 / (p_idx + 1)) if (use_l2_decay and p_idx < 3) else 0.0
        smooth_c_w = (0.20 if p_idx == 0 else (0.09 if p_idx == 1 else 0.0)) if use_l2_decay else 0.0
        any_imp = False

        # On pass 0, proactively break any initial 2-PE skew on multi-PE VMs before N1!
        if p_idx == 0:
            for j in range(m):
                if ctx.pes_list[j] >= 2 and state.vm_C[j] > 0.96 * mod.B_target_list[j]:
                    if optimize_vm_order(state, j, full_polish=False, smooth_c_w=0.22):
                        any_imp = True

        # --- N1: Fast Exact-Pruned Incremental 1-task Relocate ---
        vm_order = sorted(
            range(m),
            key=lambda j: (
                -(1 if j == state.max_C_idx else 0),
                -state.vm_C[j] / ctx.Mn - 0.8 * state.vm_late[j] / max(1, n // m),
            ),
        )
        # On large instances (n>=600) in later passes, focus N1 on hot / SLA / off-target VMs for 2.5x speed!
        if n >= 600 and p_idx >= 2:
            Bt = mod.B_target_list
            c_cut = 0.90 * state.max_C
            b_tol = 0.025 * ctx.Mn
            vm_order = [
                j for j in vm_order
                if state.vm_C[j] >= c_cut or state.vm_late[j] > 0 or abs(state.vm_B[j] - Bt[j]) >= b_tol
            ]
        pes_list = ctx.pes_list
        rate_list = ctx.rate_list
        et_vm = mod.et_vm
        vms_by_B = sorted(range(m), key=state.vm_B.__getitem__)
        vms_by_C = sorted(range(m), key=state.vm_C.__getitem__)
        for a in vm_order:
            if not tg.has_budget(cap_frac):
                break
            tasks_a = list(state.vm_tasks[a])
            tasks_a.sort(key=lambda i: -mod.L_list[i])
            for i in tasks_a:
                if state.assign[i] != a:
                    continue
                dests = _candidate_dest_vms(state, i, a, vms_by_B, vms_by_C)
                if not dests:
                    continue
                cur_base = state.objective(l2_w=0.0)
                list_a_new = [x for x in state.vm_tasks[a] if x != i]
                sa_new = state.eval_vm(a, list_a_new)

                best_b = -1
                best_obj = cur_base - 1e-10
                best_lb = None
                best_sb = None
                for b in dests:
                    et_b = et_vm[b][i]
                    pes_b = pes_list[b]
                    nb_b = state.vm_B[b] + et_b / pes_b
                    ncost_b = state.vm_cost[b] + et_b * rate_list[b]
                    if pes_b == 1:
                        lb_sb = (nb_b, nb_b, ncost_b, state.vm_tard[b], state.vm_late[b], state.vm_fin[b])
                        if state.eval_2vm_obj(a, b, sa_new, lb_sb, l2_w=l2_w) >= best_obj:
                            continue
                    else:
                        nc_lb = nb_b if nb_b > state.vm_C[b] else state.vm_C[b]
                        lb_sb = (nc_lb, nb_b, ncost_b, 0.0, 0, state.vm_fin[b])
                        if state.eval_2vm_obj(a, b, sa_new, lb_sb, l2_w=l2_w) >= best_obj:
                            continue
                    lb = _insert_task_sorted(state.vm_tasks[b], i, key_ins)
                    sb = state.eval_vm(b, lb)
                    o = state.eval_2vm_obj(a, b, sa_new, sb, l2_w=l2_w)
                    if o < best_obj:
                        best_obj = o
                        best_b = b
                        best_lb = lb
                        best_sb = sb
                if best_b >= 0:
                    state.commit_2vm(a, best_b, list_a_new, sa_new, best_lb, best_sb)
                    vms_by_B = sorted(range(m), key=state.vm_B.__getitem__)
                    vms_by_C = sorted(range(m), key=state.vm_C.__getitem__)
                    any_imp = True

        # --- N2_SLA: Workload-Neutral Late-for-Slack Cross-VM Swap (run on pass >= 1 or converged) ---
        if (
            run_sla_swap
            and (p_idx == max_passes - 1 or not any_imp or p_idx == 1)
            and ctx.has_dl
            and mod.wS_eff > 0.0
            and state.tot_late > 0
            and tg.has_budget(cap_frac)
        ):
            dl_arr = mod.dl_eff_list
            elig_mat = ctx.elig_mat
            L_list = mod.L_list
            # Identify every currently late task (with exact finish time on its VM)
            late_tasks: list[tuple[float, int, int]] = []
            for j in range(m):
                if state.vm_late[j] == 0:
                    continue
                tl = state.vm_tasks[j]
                et_j = et_vm[j]
                if pes_list[j] == 1:
                    t_c = 0.0
                    for u in tl:
                        t_c += et_j[u]
                        lat = t_c - dl_arr[u]
                        if lat > LATE_TOL:
                            late_tasks.append((lat, u, j))
                elif pes_list[j] == 2:
                    f0 = 0.0
                    f1 = 0.0
                    for u in tl:
                        e = et_j[u]
                        if f0 <= f1:
                            f0 += e
                            fn = f0
                        else:
                            f1 += e
                            fn = f1
                        lat = fn - dl_arr[u]
                        if lat > LATE_TOL:
                            late_tasks.append((lat, u, j))
                else:
                    f_pe = [0.0] * pes_list[j]
                    for u in tl:
                        k_pe = f_pe.index(min(f_pe))
                        f_pe[k_pe] += et_j[u]
                        lat = f_pe[k_pe] - dl_arr[u]
                        if lat > LATE_TOL:
                            late_tasks.append((lat, u, j))

            # Rescue late tasks: speed-impossible first; on very large n>=900 mix smallest-lateness + largest-tardiness (10x faster!)
            late_tasks.sort(key=lambda t: (0 if et_vm[t[2]][t[1]] > dl_arr[t[1]] + LATE_TOL else 1, t[0]))
            if n >= 900 and len(late_tasks) > 40:
                by_tard = sorted(late_tasks, key=lambda t: -t[0])
                seen_u: set[int] = set()
                mixed_lt: list[tuple[float, int, int]] = []
                for item_lt in late_tasks[:20] + by_tard[:20]:
                    if item_lt[1] not in seen_u:
                        seen_u.add(item_lt[1])
                        mixed_lt.append(item_lt)
                late_tasks = mixed_lt
            low_b_vms = sorted(range(m), key=lambda j: state.vm_B[j])[: min(10, m)]
            zero_late_vms = [j for j in range(m) if state.vm_late[j] == 0]
            for _, u, a in late_tasks:
                if not tg.has_budget(cap_frac) or state.assign[u] != a:
                    continue
                Lu = L_list[u]
                dlu = dl_arr[u]
                Ba = state.vm_B[a]
                is_imposs = et_vm[a][u] > dlu + LATE_TOL
                cur_base = state.objective(l2_w=0.0)
                best_obj = cur_base - 1e-10
                best_mv = None
                best_b = -1

                # Scan eligible VMs b != a (full scan for n<900; focused fastest + lowest-B + spare 0-late for n>=900)
                if n < 900 or m <= 36:
                    cand_b_list = ctx.elig_lists[u]
                else:
                    cand_b_set: set[int] = set()
                    for j_c in mod.fastest_vms[:12]:
                        if elig_mat[u, j_c]:
                            cand_b_set.add(j_c)
                    for j_c in low_b_vms:
                        if elig_mat[u, j_c]:
                            cand_b_set.add(j_c)
                    z_added = 0
                    ma_val = mod.mips_list[a]
                    for j_c in zero_late_vms:
                        if j_c != a and elig_mat[u, j_c] and mod.mips_list[j_c] >= ma_val - 1e-6:
                            cand_b_set.add(j_c)
                            z_added += 1
                            if z_added >= 6:
                                break
                    cand_b_set.discard(a)
                    cand_b_list = sorted(cand_b_set) if cand_b_set else ctx.elig_lists[u]
                for b in cand_b_list:
                    if b == a:
                        continue
                    tb = state.vm_tasks[b]
                    if not tb:
                        continue
                    # Must be speed-feasible on b!
                    if et_vm[b][u] > dlu + LATE_TOL:
                        continue
                    # For speed-impossible tasks, prefer strictly faster VMs; wider length ratio allowed!
                    if is_imposs and mod.mips_list[b] <= mod.mips_list[a] + 1e-6:
                        continue
                    lo_rat = 0.20 if is_imposs else 0.35
                    hi_rat = 3.00 if is_imposs else 2.20
                    cand_v: list[tuple[float, int]] = []
                    for v in tb:
                        if not elig_mat[v, a]:
                            continue
                        Lv = L_list[v]
                        if Lv < lo_rat * Lu or Lv > hi_rat * Lu:
                            continue
                        dlv = dl_arr[v]
                        # Ensure v is speed-feasible on a AND has more deadline room than u!
                        if et_vm[a][v] > dlv + LATE_TOL:
                            continue
                        if not is_imposs and dlv <= dlu + 0.02 * ctx.Mn and dlv <= Ba:
                            continue
                        l_err = abs(Lv - Lu) / max(Lu, 1.0)
                        slack_pen = 0.0 if dlv >= Ba + LATE_TOL else (0.35 if dlv >= 0.90 * Ba else 0.85)
                        cand_v.append((l_err + slack_pen, v))
                    if not cand_v:
                        continue
                    cand_v.sort()
                    ta = state.vm_tasks[a]
                    for _, v in cand_v[:3]:
                        ta_rem = [x for x in ta if x != u]
                        tb_rem = [x for x in tb if x != v]
                        # Evaluate best fast order on a (EDD vs MH if late)
                        la = _insert_task_sorted(ta_rem, v, key_ins)
                        sa = state.eval_vm(a, la)
                        if pes_list[a] == 1 and sa[4] > 0:
                            la2 = _moore_hodgson_1pe(la, et_vm[a], dl_arr)
                            sa2 = state.eval_vm(a, la2)
                            if sa2[4] < sa[4] or (sa2[4] == sa[4] and sa2[3] < sa[3]):
                                la, sa = la2, sa2
                        # Evaluate best fast order on b: EDD, plus pos=0 (critical for 2-PE giants!), plus MH!
                        lb_cands = [_insert_task_sorted(tb_rem, u, key_ins)]
                        if pes_list[b] >= 2:
                            lb_cands.append([u] + tb_rem)
                            lb_cands.append(_moore_hodgson_2pe(lb_cands[0], et_vm[b], dl_arr))
                        else:
                            lb_cands.append(_moore_hodgson_1pe(lb_cands[0], et_vm[b], dl_arr))
                        for lb in lb_cands:
                            sb = state.eval_vm(b, lb)
                            o = state.eval_2vm_obj(a, b, sa, sb, l2_w=0.0)
                            if o < best_obj:
                                best_obj = o
                                best_b = b
                                best_mv = (la, sa, lb, sb)
                if best_mv is not None:
                    state.commit_2vm(a, best_b, *best_mv)
                    any_imp = True
                elif mod.mips_list[a] < max(mod.mips_list) - 1e-6:
                    # 1-for-2 SLA Rescue: move late task u from slower VM a -> faster VM b in exchange for
                    # 2 loose-deadline tasks (v1, v2) summing near Lu (breaks 1-for-1 length mismatch traps!)
                    ta = state.vm_tasks[a]
                    ta_rem = [x for x in ta if x != u]
                    best_mv2 = None
                    best_b2 = -1
                    for b in mod.fastest_vms[: min(10, m)]:
                        if b == a or not elig_mat[u, b] or mod.mips_list[b] <= mod.mips_list[a] + 1e-6:
                            continue
                        if et_vm[b][u] > dlu + LATE_TOL:
                            continue
                        tb = state.vm_tasks[b]
                        if len(tb) < 2:
                            continue
                        # Pick loose-deadline tasks eligible on a with L < Lu
                        loose_v = [
                            v for v in tb
                            if elig_mat[v, a] and L_list[v] < 0.92 * Lu and dl_arr[v] >= max(et_vm[a][v], dlu + 0.02 * ctx.Mn)
                        ]
                        if len(loose_v) < 2:
                            continue
                        loose_v.sort(key=lambda v: L_list[v])
                        # Two-pointer closest pair summing to Lu
                        lp, rp = 0, len(loose_v) - 1
                        best_p2 = None
                        best_e2 = math.inf
                        while lp < rp:
                            v1, v2 = loose_v[lp], loose_v[rp]
                            sv = L_list[v1] + L_list[v2]
                            err2 = abs(sv - Lu)
                            if err2 < best_e2:
                                best_e2 = err2
                                best_p2 = (v1, v2)
                            if sv < Lu:
                                lp += 1
                            else:
                                rp -= 1
                        if best_p2 is None or best_e2 > 0.45 * Lu:
                            continue
                        v1, v2 = best_p2
                        la = _insert_task_sorted(_insert_task_sorted(ta_rem, v1, key_ins), v2, key_ins)
                        sa = state.eval_vm(a, la)
                        if pes_list[a] == 1 and sa[4] > 0:
                            la2 = _moore_hodgson_1pe(la, et_vm[a], dl_arr)
                            sa2 = state.eval_vm(a, la2)
                            if sa2[4] < sa[4] or (sa2[4] == sa[4] and sa2[3] < sa[3]):
                                la, sa = la2, sa2
                        tb_rem = [x for x in tb if x != v1 and x != v2]
                        lb1 = _insert_task_sorted(tb_rem, u, key_ins)
                        lb_c = [lb1, [u] + tb_rem] if pes_list[b] >= 2 else [lb1, _moore_hodgson_1pe(lb1, et_vm[b], dl_arr)]
                        for lb in lb_c:
                            sb = state.eval_vm(b, lb)
                            o = state.eval_2vm_obj(a, b, sa, sb, l2_w=0.0)
                            if o < best_obj:
                                best_obj = o
                                best_b2 = b
                                best_mv2 = (la, sa, lb, sb)
                    if best_mv2 is not None:
                        state.commit_2vm(a, best_b2, *best_mv2)
                        any_imp = True

        # --- N2: Targeted 1-for-1 Cross-VM Swap ---
        if tg.has_budget(cap_frac):
            n2_lim = 4 if n >= 900 else 6
            hot_vms = sorted(range(m), key=lambda j: -state.vm_C[j])[: min(n2_lim, m)]
            cold_vms = sorted(range(m), key=lambda j: state.vm_B[j])[: min(n2_lim, m)]
            sla_vms = sorted(range(m), key=lambda j: -(state.vm_late[j] + state.vm_tard[j] * mod.inv_Mn))[: min(4, m)]
            pairs_n2: list[tuple[int, int]] = []
            seen_p: set[tuple[int, int]] = set()
            for a in hot_vms:
                for b in cold_vms:
                    if a != b:
                        pk = (a, b) if a < b else (b, a)
                        if pk not in seen_p:
                            seen_p.add(pk)
                            pairs_n2.append((a, b))
            for a in sla_vms:
                for b in mod.fastest_vms[:4]:
                    if a != b:
                        pk = (a, b) if a < b else (b, a)
                        if pk not in seen_p:
                            seen_p.add(pk)
                            pairs_n2.append((a, b))
            if ctx.Cmax and state.tot_cost > 0.96 * ctx.Cmax:
                exp_vms = [j for j in reversed(mod.cheapest_vms) if state.vm_tasks[j]][:4]
                chp_vms = mod.cheapest_vms[:5]
                for a in exp_vms:
                    for b in chp_vms:
                        if a != b:
                            pk = (a, b) if a < b else (b, a)
                            if pk not in seen_p:
                                seen_p.add(pk)
                                pairs_n2.append((a, b))

            elig_mat = ctx.elig_mat
            L_list = mod.L_list
            n2_cap_k = 6 if n >= 900 else 8
            for a, b in pairs_n2:
                if not tg.has_budget(cap_frac):
                    break
                ta = state.vm_tasks[a]
                tb = state.vm_tasks[b]
                if not ta or not tb:
                    continue
                is_kboost = mod.wS_eff > ctx.wS * 1.15
                if is_kboost and ctx.has_dl:
                    dl_e = mod.dl_eff_list
                    kk = min(n2_cap_k, 7)
                    if state.vm_late[a] > 0:
                        sub_a = sorted(ta, key=lambda i: (dl_e[i], -L_list[i]))[:kk]
                    else:
                        sub_a = sorted(ta, key=lambda i: -L_list[i])[:kk]
                    sub_b = sorted(tb, key=lambda i: (-dl_e[i], -L_list[i]))[:kk]
                else:
                    sub_a = sorted(ta, key=lambda i: -L_list[i])[:n2_cap_k]
                    sub_b = sorted(tb, key=lambda i: -L_list[i])[:n2_cap_k]
                cur_base = state.objective(l2_w=0.0)
                best_move = None
                best_obj = cur_base - 1e-10
                for u in sub_a:
                    if not elig_mat[u, b]:
                        continue
                    for v in sub_b:
                        if not elig_mat[v, a]:
                            continue
                        la = _insert_task_sorted([x for x in ta if x != u], v, key_ins)
                        lb = _insert_task_sorted([x for x in tb if x != v], u, key_ins)
                        sa = state.eval_vm(a, la)
                        sb = state.eval_vm(b, lb)
                        o = state.eval_2vm_obj(a, b, sa, sb, l2_w=l2_w)
                        if o < best_obj:
                            best_obj = o
                            best_move = (la, sa, lb, sb)
                if best_move is not None:
                    state.commit_2vm(a, b, *best_move)
                    any_imp = True

        # --- N3: O(k) Two-Pointer 1-for-2 Heavy-Tail Swap (breaks P-R-T & SDSC bin-packing traps!) ---
        if allow_n3 and tg.has_budget(cap_frac):
            hot_n3 = sorted(range(m), key=lambda j: -state.vm_C[j])[: min(4, m)]
            elig_mat = ctx.elig_mat
            L_list = mod.L_list
            cap_list = [ctx.pes_list[j] * mod.mips_list[j] for j in range(m)]
            for j1 in hot_n3:
                if not tg.has_budget(cap_frac):
                    break
                t1 = state.vm_tasks[j1]
                if not t1:
                    continue
                # Top 5 heaviest tasks on bottleneck VM j1
                heavy_u = sorted(t1, key=lambda i: -L_list[i])[:5]
                # Partner VMs: lowest B and fastest other VMs
                partners = sorted([j for j in range(m) if j != j1 and len(state.vm_tasks[j]) >= 2], key=lambda j: state.vm_B[j])[:8]
                for u in heavy_u:
                    if state.assign[u] != j1:
                        continue
                    Lu = L_list[u]
                    for j2 in partners:
                        if not elig_mat[u, j2]:
                            continue
                        t2_elig = [v for v in state.vm_tasks[j2] if elig_mat[v, j1]]
                        if len(t2_elig) < 2:
                            continue
                        t2_elig.sort(key=lambda v: L_list[v])
                        # Exact harmonic target pair sum equalizing B_j1 and B_j2 across heterogeneous VMs!
                        delta_B = state.vm_B[j1] - state.vm_B[j2]
                        c1, c2 = cap_list[j1], cap_list[j2]
                        target_pair = Lu - delta_B * (c1 * c2) / (c1 + c2)
                        if target_pair <= 0.0:
                            continue
                        # Two-pointer O(k) search for 3 closest pairs to target_pair
                        lo_p, hi_p = 0, len(t2_elig) - 1
                        best_pairs: list[tuple[float, int, int]] = []
                        while lo_p < hi_p:
                            v1, v2 = t2_elig[lo_p], t2_elig[hi_p]
                            s_val = L_list[v1] + L_list[v2]
                            err = abs(s_val - target_pair)
                            if len(best_pairs) < 3:
                                best_pairs.append((err, v1, v2))
                                best_pairs.sort()
                            elif err < best_pairs[-1][0]:
                                best_pairs[-1] = (err, v1, v2)
                                best_pairs.sort()
                            if s_val < target_pair:
                                lo_p += 1
                            else:
                                hi_p -= 1

                        cur_base = state.objective(l2_w=0.0)
                        best_obj = cur_base - 1e-10
                        best_mv = None
                        for _, v1, v2 in best_pairs:
                            la = [x for x in state.vm_tasks[j1] if x != u]
                            la = _insert_task_sorted(_insert_task_sorted(la, v1, key_ins), v2, key_ins)
                            lb = [x for x in state.vm_tasks[j2] if x != v1 and x != v2]
                            lb = _insert_task_sorted(lb, u, key_ins)
                            sa = state.eval_vm(j1, la)
                            sb = state.eval_vm(j2, lb)
                            o = state.eval_2vm_obj(j1, j2, sa, sb, l2_w=0.0)
                            if o < best_obj:
                                best_obj = o
                                best_mv = (la, sa, lb, sb)
                        if best_mv is not None:
                            state.commit_2vm(j1, j2, *best_mv)
                            any_imp = True
                            break

        # --- N4: Priority Optimization on all Dirty VMs (plus overloaded / late multi-PE VMs) ---
        if (state.dirty_vms or smooth_c_w > 0.0 or (use_l2_decay and p_idx == 2)) and tg.has_budget(cap_frac):
            dirty = set(state.dirty_vms)
            state.dirty_vms.clear()
            if smooth_c_w > 0.0:
                Bt = mod.B_target_list
                for j in range(m):
                    if ctx.pes_list[j] >= 2 and state.vm_C[j] > 1.005 * Bt[j]:
                        dirty.add(j)
            elif use_l2_decay and p_idx == 2:
                for j in range(m):
                    if ctx.pes_list[j] >= 2 and (state.vm_late[j] > 0 or state.vm_tard[j] > 0.0 or ctx.wR > 0.0):
                        dirty.add(j)
            for j in sorted(dirty):
                if optimize_vm_order(
                    state, j, full_polish=True, smooth_c_w=smooth_c_w, allow_anchor_pin=allow_anchor_pin
                ):
                    any_imp = True

        # Exact total refresh every pass to eliminate floating-point drift
        state.refresh_caches()
        if not any_imp and l2_w == 0.0:
            break


def _ig_ruin_recreate(
    base_state: TwinState,
    mode: int,
    ruin_k: int,
    rng_det: np.random.Generator,
    tg: TimeGuard,
    cap_frac: float,
) -> TwinState:
    """Iterated Greedy destroy-and-recreate perturbation with exact incremental re-insertion."""
    st = base_state.clone()
    ctx = st.ctx
    mod = st.model
    m = ctx.m
    key_ins = mod.dl_eff_list if ctx.has_dl else (mod.L_list if ctx.wR > 0.0 else None)

    ruin_vms: list[int] = []
    if mode == 0:  # Critical-Cluster: top max_C + bottom min_B + random
        top_c = sorted(range(m), key=lambda j: -st.vm_C[j])[: max(2, ruin_k // 2)]
        bot_b = sorted(range(m), key=lambda j: st.vm_B[j])[: max(1, ruin_k - len(top_c))]
        ruin_vms = list(dict.fromkeys(top_c + bot_b))
    elif mode == 1:  # Heavy-Core: VMs holding the heaviest tasks + random peer
        heavy_t = sorted(range(ctx.n), key=lambda i: -mod.L_list[i])[: min(ctx.n, 2 * ruin_k)]
        ruin_vms = list(dict.fromkeys([st.assign[i] for i in heavy_t]))[:ruin_k]
    elif mode == 2:  # SLA-Rescue: highest SLA-violation VMs + fastest low-load VMs
        bad_sla = sorted(range(m), key=lambda j: -(st.vm_late[j] + st.vm_tard[j] * mod.inv_Mn))[: max(2, ruin_k // 2)]
        fast_low = sorted(mod.fastest_vms[: max(4, m // 3)], key=lambda j: st.vm_B[j])[: max(1, ruin_k - len(bad_sla))]
        ruin_vms = list(dict.fromkeys(bad_sla + fast_low))
    else:  # Cost-Boundary / Diverse random cluster
        if ctx.Cmax and st.tot_cost > 0.94 * ctx.Cmax:
            exp_v = [j for j in reversed(mod.cheapest_vms) if st.vm_tasks[j]][: max(2, ruin_k // 2)]
            chp_v = mod.cheapest_vms[: max(2, ruin_k - len(exp_v))]
            ruin_vms = list(dict.fromkeys(exp_v + chp_v))
        else:
            ruin_vms = rng_det.choice(m, size=min(m, ruin_k), replace=False).tolist()

    # Ensure we also include 1 random VM for diversity
    if len(ruin_vms) < min(m, ruin_k):
        extra = [j for j in range(m) if j not in ruin_vms]
        if extra:
            ruin_vms.append(int(rng_det.choice(extra)))

    removed: list[int] = []
    for j in ruin_vms:
        # Remove up to 80% of tasks from each ruined VM (or all if small)
        tl = st.vm_tasks[j]
        if len(tl) <= 12:
            removed.extend(tl)
            st.vm_tasks[j] = []
        else:
            # Keep 20% shortest on-time tasks, remove the rest
            keep_n = max(1, len(tl) // 5)
            tl_s = sorted(tl, key=lambda i: mod.L_list[i])
            st.vm_tasks[j] = tl_s[:keep_n]
            removed.extend(tl_s[keep_n:])
        st.vm_C[j], st.vm_B[j], st.vm_cost[j], st.vm_tard[j], st.vm_late[j], st.vm_fin[j] = st.eval_vm(j, st.vm_tasks[j])
        st.dirty_vms.add(j)
    st.refresh_caches()

    # Re-insert removed tasks in varied deterministic order via exact incremental delta-F
    ord_choice = mode % 3
    if ord_choice == 0:
        removed.sort(key=lambda i: (-int(ctx.ram_req[i]), -mod.L_list[i], i))
    elif ord_choice == 1 and ctx.has_dl:
        dl = mod.dl_eff_list
        removed.sort(key=lambda i: (dl[i] - mod.L_list[i] / ctx.mean_mips, -mod.L_list[i], i))
    else:
        removed.sort(key=lambda i: (-mod.L_list[i], i))

    for i in removed:
        if not tg.has_budget(cap_frac):
            # Fast fallback insertion for remaining tasks
            j0 = min(ctx.elig_lists[i], key=lambda j: st.vm_B[j])
            st.vm_tasks[j0] = _insert_task_sorted(st.vm_tasks[j0], i, key_ins)
            st.assign[i] = j0
            continue
        elig = ctx.elig_lists[i]
        # Candidate pool: ruined VMs that are eligible + 6 lowest-B eligible + 3 cheapest
        cands_set = {j for j in ruin_vms if ctx.elig_mat[i, j]}
        for j in sorted(elig, key=lambda x: st.vm_B[x])[:6]:
            cands_set.add(j)
        for j in mod.cheapest_vms[:4]:
            if ctx.elig_mat[i, j]:
                cands_set.add(j)
        cands = list(cands_set) if cands_set else elig

        best_j = cands[0]
        best_obj = math.inf
        best_list = None
        best_st = None
        for j in cands:
            lj = _insert_task_sorted(st.vm_tasks[j], i, key_ins)
            sj = st.eval_vm(j, lj)
            # Evaluate single-VM addition exactly via eval_2vm_obj with dummy unchanged VM
            # (pick any other VM j_dummy != j)
            jd = 0 if j != 0 else 1
            sd = (st.vm_C[jd], st.vm_B[jd], st.vm_cost[jd], st.vm_tard[jd], st.vm_late[jd], st.vm_fin[jd])
            o = st.eval_2vm_obj(j, jd, sj, sd, l2_w=0.0)
            if o < best_obj:
                best_obj = o
                best_j = j
                best_list = lj
                best_st = sj
        st.vm_tasks[best_j] = best_list
        st.assign[i] = best_j
        st.vm_C[best_j], st.vm_B[best_j], st.vm_cost[best_j], st.vm_tard[best_j], st.vm_late[best_j], st.vm_fin[best_j] = best_st
        st.dirty_vms.add(best_j)
        st.refresh_caches()

    # Recompute all ruined/dirty VMs cleanly if fallback triggered
    for j in range(m):
        st.vm_C[j], st.vm_B[j], st.vm_cost[j], st.vm_tard[j], st.vm_late[j], st.vm_fin[j] = st.eval_vm(j, st.vm_tasks[j])
    st.refresh_caches()
    return st


def _variance_shield_swap(
    state: TwinState,
    probed_mask: np.ndarray,
    sd_log: np.ndarray,
    tg: TimeGuard,
    cap_frac: float,
    risk_w: float = 0.85,
) -> TwinState:
    """Stochastic Variance Shield for partially-probed Wave A: swaps high-variance unprobed tasks
    from slow VMs onto fast multi-PE VMs (1/(pes*mips)^2 divides variance up to 64x!) in exchange
    for probed exact tasks of matching length — dramatically lowering 10% checkpoint DI/F spikes!
    """
    st = state.clone()
    ctx = st.ctx
    mod = st.model
    m = ctx.m
    sd_eff = np.where(probed_mask, 0.01, np.maximum(sd_log, 0.08))
    var_task = (mod.L * sd_eff) ** 2
    cap_sq = (ctx.pes.astype(np.float64) * mod.mips) ** 2
    vm_var = [sum(float(var_task[i]) for i in st.vm_tasks[j]) / float(cap_sq[j]) for j in range(m)]
    fast_vms = sorted(range(m), key=lambda j: -float(cap_sq[j]))[: min(8, m)]
    key_ins = mod.dl_eff_list if ctx.has_dl else (mod.L_list if ctx.wR > 0.0 else None)
    elig_mat = ctx.elig_mat
    L_list = mod.L_list
    inv_Mn = mod.inv_Mn
    inv_m_Mn = inv_Mn / max(1, m)

    for _ in range(4):
        if not tg.has_budget(cap_frac):
            break
        any_sw = False
        noisy_vms = sorted(range(m), key=lambda j: -vm_var[j])[: min(10, m)]
        for a in noisy_vms:
            if not tg.has_budget(cap_frac):
                break
            unp_a = [u for u in st.vm_tasks[a] if not probed_mask[u]]
            if not unp_a:
                continue
            unp_a.sort(key=lambda u: -float(var_task[u]))
            for u in unp_a[:4]:
                if st.assign[u] != a:
                    continue
                Lu = L_list[u]
                vu = float(var_task[u])
                sum_sqrt_v = sum(math.sqrt(v) for v in vm_var)
                cur_o = st.objective(0.0) + risk_w * (sum_sqrt_v * inv_m_Mn + 2.0 * math.sqrt(max(vm_var)) * inv_Mn)
                best_gain = 1e-6
                best_b = -1
                best_mv = None
                for b in fast_vms:
                    if b == a or not elig_mat[u, b] or float(cap_sq[b]) <= float(cap_sq[a]) * 1.15:
                        continue
                    cands_v = [
                        v for v in st.vm_tasks[b]
                        if probed_mask[v] and elig_mat[v, a] and 0.65 * Lu <= L_list[v] <= 1.45 * Lu
                    ]
                    if not cands_v:
                        continue
                    cands_v.sort(key=lambda v: abs(L_list[v] - Lu))
                    oth_max_v = max((vm_var[j] for j in range(m) if j != a and j != b), default=0.0)
                    oth_sum_sq = sum_sqrt_v - math.sqrt(vm_var[a]) - math.sqrt(vm_var[b])
                    for v in cands_v[:3]:
                        la = _insert_task_sorted([x for x in st.vm_tasks[a] if x != u], v, key_ins)
                        lb = _insert_task_sorted([x for x in st.vm_tasks[b] if x != v], u, key_ins)
                        sa = st.eval_vm(a, la)
                        sb = st.eval_vm(b, lb)
                        o_f = st.eval_2vm_obj(a, b, sa, sb, l2_w=0.0)
                        vv = float(var_task[v])
                        va_n = max(0.0, vm_var[a] + (vv - vu) / float(cap_sq[a]))
                        vb_n = max(0.0, vm_var[b] + (vu - vv) / float(cap_sq[b]))
                        new_max_v = max(oth_max_v, va_n, vb_n)
                        new_o = o_f + risk_w * ((oth_sum_sq + math.sqrt(va_n) + math.sqrt(vb_n)) * inv_m_Mn + 2.0 * math.sqrt(new_max_v) * inv_Mn)
                        if cur_o - new_o > best_gain:
                            best_gain = cur_o - new_o
                            best_b = b
                            best_mv = (la, sa, lb, sb, va_n, vb_n)
                if best_mv is not None:
                    la, sa, lb, sb, va_n, vb_n = best_mv
                    st.commit_2vm(a, best_b, la, sa, lb, sb)
                    vm_var[a] = va_n
                    vm_var[best_b] = vb_n
                    any_sw = True
        if not any_sw:
            break
    for j in range(m):
        if tg.has_budget(cap_frac):
            optimize_vm_order(st, j, full_polish=True, allow_anchor_pin=False)
    return st


def _mc_expected_fitness(
    ctx: ProblemContext,
    model: TwinModel,
    cands: list[tuple[list[int], list[float], float, float]],
    probed_mask: np.ndarray,
    sd_log: np.ndarray,
    n_pairs: int = 4,
) -> list[float]:
    """Deterministic antithetic QMC expected fitness E[F] under unprobed log-normal length variance.
    Exposes Wave-1 point-estimate overfitting (Jensen's inequality on max_j C_j & DI) in <25ms!
    """
    if not cands:
        return []
    unp = ~probed_mask
    if not bool(np.any(unp)):
        return [t[2] for t in cands]
    rng_mc = np.random.default_rng(202611)
    sd_u = np.minimum(np.maximum(sd_log[unp], 0.04), 0.45)
    n_u = int(np.sum(unp))
    L_draws: list[np.ndarray] = []
    half_var = 0.5 * (sd_u * sd_u)
    for _ in range(n_pairs):
        z = rng_mc.standard_normal(n_u)
        L_pos = model.L.copy()
        L_pos[unp] = model.L[unp] * np.exp(z * sd_u - half_var)
        L_neg = model.L.copy()
        L_neg[unp] = model.L[unp] * np.exp(-z * sd_u - half_var)
        L_draws.append(L_pos)
        L_draws.append(L_neg)
    inv_k = 1.0 / len(L_draws)
    out: list[float] = []
    for a, p, _, _ in cands:
        acc = 0.0
        for Ld in L_draws:
            f_d, _, _ = fast_eval_full(ctx, Ld, model.mips, a, p)
            acc += f_d
        out.append(acc * inv_k)
    return out


def _match_pack_subset(
    cands: list[int],
    target_L: float,
    L: list[float],
    max_k: int = 14,
    tol_lo: float = 0.88,
    tol_hi: float = 1.12,
) -> list[int] | None:
    """Fast greedy + 1-element residual polish to select S (1<=|S|<=max_k) with sum(L_S) ~= target_L."""
    if not cands or target_L <= 0.0:
        return None
    pack: list[int] = []
    cur = 0.0
    hi = target_L * tol_hi
    for v in cands:
        lv = L[v]
        if lv > hi:
            continue
        if len(pack) < max_k and cur + lv <= hi:
            pack.append(v)
            cur += lv
            if cur >= target_L * 0.97:
                break
    if not pack:
        return None
    if abs(cur - target_L) > 0.025 * target_L:
        used = set(pack)
        rem_need = target_L - (cur - L[pack[-1]])
        best_v = pack[-1]
        best_err = abs(cur - target_L)
        for v in cands:
            if v in used:
                continue
            err = abs(L[v] - rem_need)
            if err < best_err - 1e-6:
                best_err = err
                best_v = v
        if best_v != pack[-1]:
            cur = cur - L[pack[-1]] + L[best_v]
            pack[-1] = best_v
    if cur < target_L * tol_lo or cur > target_L * tol_hi:
        return None
    return pack


def exact_pack_swap_sla(
    state: TwinState,
    tg: TimeGuard,
    cap_frac: float,
    max_rounds: int = 5,
    allow_relief: bool = False,
    l2_w: float = 0.0,
) -> int:
    """MI-Conserving 1-for-k (k=1..14) Pack Swap along the zero-DI, zero-Cost manifold.
    Direction A: Move heavy late or early-dl blocker task u from late VM a -> faster/slack VM b,
                 pulling an MI-matched subset S of loose/small tasks from b -> a (sum L_S ~= L_u).
                 When allow_relief=True and mips[b] > mips[a], also tests slight-relief 0.78*L_u.
    Direction B: Pull 1 tail-anchor v (dl >= 0.95*B_a) from surplus/faster VM b -> late VM a,
                 pushing an MI-matched subset S of late/tight tasks from a -> b.
    """
    ctx = state.ctx
    mod = state.model
    dl = mod.dl_eff_list
    if dl is None or state.tot_late == 0 or mod.wS_eff <= 0.0:
        return 0
    et_vm = mod.et_vm
    L = mod.L_list
    elig_mat = ctx.elig_mat
    elig_lists = ctx.elig_lists
    mips = mod.mips_list
    pes = ctx.pes_list
    m = ctx.m
    inv_Mn = mod.inv_Mn
    is_huge = ctx.n >= 900
    max_b_scan = 10 if is_huge else (12 if ctx.n >= 750 else 16)
    max_late_vms = 14 if is_huge else m
    max_u_cands = 2 if is_huge else 3
    max_anc_b = 1 if is_huge else 2
    eff_rounds = min(max_rounds, 3) if is_huge else max_rounds
    total_moves = 0

    run_tard_mh = ctx.n < 900

    def _fast_order(j: int, tlist: list[int]) -> tuple[list[int], tuple[float, float, float, float, int, float]]:
        et_j = et_vm[j]
        pj = pes[j]
        edd = sorted(tlist, key=lambda i: (dl[i], et_j[i], i))
        s0 = state.eval_vm(j, edd)
        if s0[4] == 0 or pj >= 3:
            return edd, s0
        if pj == 1:
            o1 = _moore_hodgson_1pe(tlist, et_j, dl, edd_sorted=edd)
            s1 = state.eval_vm(j, o1)
            if run_tard_mh and s1[4] > 0:
                o2 = _moore_hodgson_tard_1pe(tlist, et_j, dl, s1[1], inv_Mn, 10.0, edd_sorted=edd)
                s2 = state.eval_vm(j, o2)
                if (s2[4] + s2[3] * inv_Mn) < (s1[4] + s1[3] * inv_Mn) - 1e-9:
                    return o2, s2
            return o1, s1
        o1 = _moore_hodgson_2pe(tlist, et_j, dl, edd_sorted=edd)
        s1 = state.eval_vm(j, o1)
        if run_tard_mh and s1[4] > 0:
            for o2 in _moore_hodgson_tard_2pe(tlist, et_j, dl, s1[1], inv_Mn, 8.0, edd_sorted=edd):
                s2 = state.eval_vm(j, o2)
                if (s2[4] + s2[3] * inv_Mn) < (s1[4] + s1[3] * inv_Mn) - 1e-9:
                    o1, s1 = o2, s2
        return o1, s1

    for _ in range(eff_rounds):
        if not tg.has_budget(cap_frac):
            break
        moved = False
        late_vms = [j for j in range(m) if state.vm_late[j] > 0]
        if not late_vms:
            break
        late_vms.sort(key=lambda j: (-state.vm_late[j], -state.vm_tard[j], j))

        for a in late_vms[:max_late_vms]:
            if not tg.has_budget(cap_frac) or state.vm_late[a] == 0:
                continue
            ta = state.vm_tasks[a]
            if not ta:
                continue
            et_a = et_vm[a]
            pes_a = pes[a]
            Ba = state.vm_B[a]

            late_u: list[tuple[float, int]] = []
            ontime_heavy: list[tuple[float, int]] = []
            if pes_a == 1:
                t_c = 0.0
                for tid in ta:
                    t_c += et_a[tid]
                    if t_c > dl[tid] + LATE_TOL:
                        late_u.append((t_c - dl[tid], tid))
                    elif dl[tid] < 0.95 * Ba:
                        ontime_heavy.append((L[tid], tid))
            else:
                fp = [0.0] * pes_a
                for tid in ta:
                    kp = (0 if fp[0] <= fp[1] else 1) if pes_a == 2 else fp.index(min(fp))
                    fp[kp] += et_a[tid]
                    if fp[kp] > dl[tid] + LATE_TOL:
                        late_u.append((fp[kp] - dl[tid], tid))
                    elif dl[tid] < 0.95 * Ba:
                        ontime_heavy.append((L[tid], tid))
            if not late_u:
                continue
            late_u.sort(key=lambda x: (-x[0], x[1]))
            ontime_heavy.sort(key=lambda x: (-x[0], x[1]))
            cand_u = [tid for _, tid in late_u[:max_u_cands]]
            for _, tid in ontime_heavy[:2]:
                if tid not in cand_u:
                    cand_u.append(tid)

            cur_obj = state.objective(0.0)
            best_mv = None
            best_obj = cur_obj - 1e-9

            # Direction A: Heavy/late task u on late VM a -> faster/slack VM b; equal-MI (or slight-relief) pack S from b -> a
            for u in cand_u:
                Lu = L[u]
                cand_b = [b for b in elig_lists[u] if b != a]
                cand_b.sort(
                    key=lambda b: (
                        0 if mips[b] > mips[a] else (1 if state.vm_late[b] == 0 else 2),
                        state.vm_late[b],
                        state.vm_B[b],
                        b,
                    )
                )
                for b in cand_b[:max_b_scan]:
                    tb = state.vm_tasks[b]
                    elig_b = [v for v in tb if elig_mat[v, a] and L[v] <= Lu * 1.12]
                    if not elig_b:
                        continue
                    ord_lists = (
                        sorted(elig_b, key=lambda v: (-dl[v], -L[v], v)),
                        sorted(elig_b, key=lambda v: (L[v] / max(dl[v], 1.0), -dl[v], v)),
                        sorted(elig_b, key=lambda v: (0 if dl[v] >= 0.95 * Ba else 1, -L[v], v)),
                    )
                    targets = (Lu, 0.78 * Lu) if (allow_relief and mips[b] > mips[a]) else (Lu,)
                    seen_s: set[frozenset[int]] = set()
                    for tgt in targets:
                        for ol in ord_lists:
                            pack = _match_pack_subset(ol, tgt, L, max_k=14, tol_lo=0.88, tol_hi=1.12)
                            if not pack:
                                continue
                            ks = frozenset(pack)
                            if ks in seen_s:
                                continue
                            seen_s.add(ks)
                            new_a = [x for x in ta if x != u] + pack
                            new_b = [x for x in tb if x not in ks] + [u]
                            oa, sa = _fast_order(a, new_a)
                            ob, sb = _fast_order(b, new_b)
                            o = state.eval_2vm_obj(a, b, sa, sb, l2_w)
                            if o < best_obj:
                                best_obj = o
                                best_mv = (a, b, oa, sa, ob, sb)

            # Direction B: Pull 1 tail-anchor v (dl >= 0.95*Ba) from surplus/faster VM b -> late VM a; push MI pack S from a -> b
            late_set = {tid for _, tid in late_u}
            for b in range(m):
                if b == a:
                    continue
                tb = state.vm_tasks[b]
                anchors_b = [v for v in tb if elig_mat[v, a] and dl[v] >= 0.95 * Ba]
                if not anchors_b:
                    continue
                if len(anchors_b) <= pes[b] and not (mips[b] > mips[a] and state.vm_late[b] == 0):
                    continue
                anchors_b.sort(key=lambda v: (-L[v], v))
                for v in anchors_b[:max_anc_b]:
                    Lv = L[v]
                    elig_a = [u for u in ta if elig_mat[u, b] and L[u] <= Lv * 1.15]
                    if not elig_a:
                        continue
                    ord_a_lists = (
                        sorted(elig_a, key=lambda u: (0 if u in late_set else 1, dl[u], -L[u], u)),
                        sorted(elig_a, key=lambda u: (0 if u in late_set else 1, -L[u], dl[u], u)),
                    )
                    seen_p: set[frozenset[int]] = set()
                    for ol in ord_a_lists:
                        pack = _match_pack_subset(ol, Lv, L, max_k=14, tol_lo=0.88, tol_hi=1.12)
                        if not pack:
                            continue
                        kp = frozenset(pack)
                        if kp in seen_p:
                            continue
                        seen_p.add(kp)
                        new_a = [x for x in ta if x not in kp] + [v]
                        new_b = [x for x in tb if x != v] + pack
                        oa, sa = _fast_order(a, new_a)
                        ob, sb = _fast_order(b, new_b)
                        o = state.eval_2vm_obj(a, b, sa, sb, l2_w)
                        if o < best_obj:
                            best_obj = o
                            best_mv = (a, b, oa, sa, ob, sb)

            if best_mv is not None:
                a0, b0, oa, sa, ob, sb = best_mv
                state.commit_2vm(a0, b0, oa, sa, ob, sb)
                optimize_vm_order(state, a0, full_polish=True)
                optimize_vm_order(state, b0, full_polish=True)
                moved = True
                total_moves += 1
        if not moved:
            break
    return total_moves


def _generalized_speed_tard_swap(
    state: TwinState,
    tg: TimeGuard,
    cap_frac: float,
    max_rounds: int = 3,
) -> int:
    """Rescue speed-impossible tasks & upgrade low-dl late tails via wide 1-1 and generalized k-for-1 swaps."""
    ctx = state.ctx
    mod = state.model
    dl = mod.dl_eff_list
    if dl is None or state.tot_late == 0 or mod.wS_eff <= 0.0:
        return 0
    et_vm = mod.et_vm
    L = mod.L_list
    elig_mat = ctx.elig_mat
    elig_lists = ctx.elig_lists
    mips = mod.mips_list
    pes = ctx.pes_list
    m = ctx.m
    is_huge = ctx.n >= 900
    max_late_vms = 12 if is_huge else m
    max_b_scan = 10 if is_huge else 16
    max_u_cands = 2 if is_huge else 3
    eff_rounds = min(max_rounds, 2) if is_huge else max_rounds
    total_moves = 0

    def _ord_fast(j: int, tlist: list[int]) -> list[int]:
        if pes[j] == 1:
            return _moore_hodgson_1pe(tlist, et_vm[j], dl)
        if pes[j] == 2:
            return _moore_hodgson_2pe(tlist, et_vm[j], dl)
        return sorted(tlist, key=lambda i: (dl[i], i))

    for _ in range(eff_rounds):
        if not tg.has_budget(cap_frac):
            break
        moved = False
        late_vms = [j for j in range(m) if state.vm_late[j] > 0]
        if not late_vms:
            break
        late_vms.sort(key=lambda j: (-state.vm_tard[j], -state.vm_late[j], j))

        for a in late_vms[:max_late_vms]:
            if not tg.has_budget(cap_frac) or state.vm_late[a] == 0:
                continue
            ta = state.vm_tasks[a]
            if not ta:
                continue
            et_a = et_vm[a]
            pj = pes[a]
            Ba = state.vm_B[a]
            late_u: list[tuple[int, float, int]] = []
            if pj == 1:
                t_c = 0.0
                for tid in ta:
                    t_c += et_a[tid]
                    if t_c > dl[tid] + LATE_TOL:
                        late_u.append((0 if et_a[tid] > dl[tid] + LATE_TOL else 1, -(t_c - dl[tid]), tid))
            else:
                fp = [0.0] * pj
                for tid in ta:
                    kp = (0 if fp[0] <= fp[1] else 1) if pj == 2 else fp.index(min(fp))
                    fp[kp] += et_a[tid]
                    if fp[kp] > dl[tid] + LATE_TOL:
                        late_u.append((0 if et_a[tid] > dl[tid] + LATE_TOL else 1, -(fp[kp] - dl[tid]), tid))
            if not late_u:
                continue
            late_u.sort()
            cur_obj = state.objective(0.0)
            best_obj = cur_obj - 1e-9
            best_mv = None

            for imp_flag, _, u in late_u[:max_u_cands]:
                is_imp = imp_flag == 0
                Lu = L[u]
                dlu = dl[u]
                cand_b = [b for b in elig_lists[u] if b != a and (mips[b] > mips[a] or state.vm_late[b] == 0 or not is_imp)]
                cand_b.sort(key=lambda b: (0 if mips[b] > mips[a] else 1, state.vm_late[b], -mips[b], b))
                for b in cand_b[:max_b_scan]:
                    tb = state.vm_tasks[b]
                    if not tb:
                        continue
                    # 1) Wide-tolerance 1-for-1 speed-impossible rescue & tardiness deadline upgrade
                    for v in tb:
                        if not elig_mat[v, a]:
                            continue
                        Lv = L[v]
                        if Lv < 0.72 * Lu or Lv > 1.32 * Lu:
                            continue
                        if et_a[v] > dl[v] + LATE_TOL:
                            continue
                        if not is_imp and dl[v] <= dlu + 0.04 * Ba:
                            continue
                        new_a = [x for x in ta if x != u] + [v]
                        new_b = [x for x in tb if x != v] + [u]
                        oa = _ord_fast(a, new_a)
                        ob = _ord_fast(b, new_b)
                        sa = state.eval_vm(a, oa)
                        sb = state.eval_vm(b, ob)
                        o = state.eval_2vm_obj(a, b, sa, sb, 0.0)
                        if o < best_obj:
                            best_obj = o
                            best_mv = (a, b, oa, sa, ob, sb)

                    # 2) Generalized k-for-1 pull of ANY heavier speed-feasible task v from faster b -> a
                    if mips[b] > mips[a]:
                        heav_v = [
                            v for v in tb
                            if elig_mat[v, a] and L[v] > 1.05 * Lu and et_a[v] <= dl[v] + LATE_TOL and dl[v] > dlu
                        ]
                        heav_v.sort(key=lambda v: (-dl[v], abs(L[v] - 1.5 * Lu), v))
                        for v in heav_v[: (2 if is_huge else 4)]:
                            need = L[v] - Lu
                            elig_a = sorted(
                                (x for x in ta if x != u and elig_mat[x, b] and L[x] <= need * 1.15),
                                key=lambda x: (dl[x], -L[x], x),
                            )
                            pack = _match_pack_subset(elig_a, need, L, max_k=8, tol_lo=0.80, tol_hi=1.20)
                            if not pack:
                                continue
                            ps = set(pack)
                            ps.add(u)
                            new_a = [x for x in ta if x not in ps] + [v]
                            new_b = [x for x in tb if x != v] + list(ps)
                            oa = _ord_fast(a, new_a)
                            ob = _ord_fast(b, new_b)
                            sa = state.eval_vm(a, oa)
                            sb = state.eval_vm(b, ob)
                            o = state.eval_2vm_obj(a, b, sa, sb, 0.0)
                            if o < best_obj:
                                best_obj = o
                                best_mv = (a, b, oa, sa, ob, sb)

            if best_mv is not None:
                a0, b0, oa, sa, ob, sb = best_mv
                state.commit_2vm(a0, b0, oa, sa, ob, sb)
                optimize_vm_order(state, a0, full_polish=True)
                optimize_vm_order(state, b0, full_polish=True)
                moved = True
                total_moves += 1
        if not moved:
            break
    return total_moves


def _run_di_unlock_pareto(
    model: TwinModel,
    base_st: TwinState,
    tg: TimeGuard,
    cap_frac: float,
    dl_m_k: np.ndarray | None,
    record_fn,
    stages: Sequence[tuple[float, float, float, float, tuple[float, ...]]],
    promote_k1_pure: bool = False,
    fast_mode: bool = False,
) -> None:
    """3-Phase Coordinated DI-Unlock -> Active DI-Compression Pull -> Pareto-Knee Exact Polish.

    Phase A (Unlock, wI=0): simultaneously frees all slow VMs from the L_inf B_min coordination deadlock.
    Phase B (Active Pull, wI=wI_pull, wS=wS_pull, L2-decay=True): smoothly refills underloaded VMs with
      loose-deadline tasks (collapsing DI 0.13 -> 0.02-0.05) while wS_pull shields the low-SLA topology!
    Phase C (Pareto-Knee Polish, wI=1.0, wS in knee_seq): shaves exact M/C/DI inside the unlocked basin,
      yielding BOTH lower pure F (at wS=1.0) and crisp Pareto knees inside eff_max_df!
    """
    n_st = len(stages)
    is_small = model.ctx.n <= 400
    p_unl = 2 if fast_mode else (4 if is_small else 3)
    p_pull = 3 if fast_mode else (5 if is_small else 4)
    p_knee = 2 if (fast_mode or not is_small) else 3
    r_ps_u = 3 if (is_small and not fast_mode) else 2
    r_st_u = 2 if (is_small and not fast_mode) else 1
    for idx_s, (wM_u, wS_u, wI_p, wS_p, knee_seq) in enumerate(stages):
        if not tg.has_budget(cap_frac):
            break
        t_s = tg.frac_used()
        rem_s = max(0.0, cap_frac - t_s)
        stage_cap = min(cap_frac, t_s + rem_s / max(1, n_st - idx_s))
        span_s = max(0.0, stage_cap - t_s)
        unlock_cap = min(stage_cap, t_s + 0.34 * span_s)
        pull_cap = min(stage_cap, t_s + 0.68 * span_s)

        # Phase A: Coordinated DI-Unlock (wI=0, tight wM, wC=1.0, high wS)
        m_unl = model.with_custom_weights(
            wM_mult=wM_u, wC_mult=1.0, wI_mult=0.0, wS_mult=wS_u, lam_mult=max(wS_u, 4.0), L_dl_margin=dl_m_k
        )
        su = base_st.clone(m_unl)
        vnd_polish(su, tg, unlock_cap, max_passes=p_unl, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
        if su.tot_late > 0 and tg.has_budget(unlock_cap):
            exact_pack_swap_sla(su, tg, unlock_cap, max_rounds=r_ps_u, allow_relief=True, l2_w=0.0)
            _generalized_speed_tard_swap(su, tg, unlock_cap, max_rounds=r_st_u)
            vnd_polish(su, tg, unlock_cap, max_passes=1, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
        record_fn(su, False)

        # Phase B: Active DI-Compression Pull (smooth L2 + wI_pull refills cold VMs while wS_pull protects SLA!)
        m_pull = model.with_custom_weights(
            wM_mult=1.0, wC_mult=1.0, wI_mult=wI_p, wS_mult=wS_p, lam_mult=max(wS_p, 3.0), L_dl_margin=dl_m_k
        )
        sp = su.clone(m_pull)
        vnd_polish(sp, tg, pull_cap, max_passes=p_pull, use_l2_decay=True, allow_n3=True, run_sla_swap=True)
        if sp.tot_late > 0 and tg.has_budget(pull_cap):
            exact_pack_swap_sla(sp, tg, pull_cap, max_rounds=2 if is_small else 1, allow_relief=True, l2_w=0.0)
        record_fn(sp, False)

        # Phase C: Exact Pareto-Knee Polish from compressed sp (wS=1.0 runs FIRST -> boosts BOTH Q/E & K!)
        n_k = len(knee_seq)
        for idx_k, wS_k in enumerate(knee_seq):
            if not tg.has_budget(stage_cap):
                break
            t_k = tg.frac_used()
            k_cap_i = min(stage_cap, t_k + max(0.0, stage_cap - t_k) / max(1, n_k - idx_k))
            sk = sp.clone(model.with_weights(wS_k, max(wS_k, 3.0), L_dl_margin=dl_m_k))
            vnd_polish(sk, tg, k_cap_i, max_passes=p_knee, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
            if sk.tot_late > 0 and tg.has_budget(k_cap_i):
                exact_pack_swap_sla(sk, tg, k_cap_i, max_rounds=2 if is_small else 1, allow_relief=(wS_k > 1.2), l2_w=0.0)
            if idx_k == 0 and model.ctx.n <= 650 and tg.has_budget(k_cap_i):
                _polish_2pe_partitions(sk, tg, k_cap_i, smooth_c_w=0.0)
            record_fn(sk, promote_k1_pure and (idx_k == 0))


def run_phase3_twin_opt(
    ctx: ProblemContext,
    model: TwinModel,
    tg: TimeGuard,
    cap_frac: float,
    wave_id: int,
    max_ig_rounds: int = 24,
    prev_best: TwinState | None = None,
    full_k_sweep: bool = True,
    probed_mask: np.ndarray | None = None,
    sd_log: np.ndarray | None = None,
) -> tuple[list[tuple[list[int], list[float], float, float]], list[tuple[list[int], list[float], float, float]], TwinState]:
    """Full offline Digital-Twin optimization: WF multi-start + VND + MI-Conserving 1-for-k Pack Swap + IG + Active DI-Compression Pull.
    Returns (pure_elites, pareto_elites, best_st).
    """
    # Build only the 2 seeds actually polished (3 if Cmax is active -> 3x faster seeding on n>=800!)
    seed_modes = (0, 2, 4) if ctx.Cmax else (0, 2)
    seeds = build_wf_seeds(model, modes=seed_modes)
    bal_seed = seeds[0]
    sla_seed = seeds[1] if len(seeds) > 1 else seeds[-1]
    other_seeds = list(seeds[2:])
    prev_clone = prev_best.clone(model) if prev_best is not None else None
    if prev_clone is not None:
        other_seeds.append(prev_clone)
    other_seeds.sort(key=lambda s: s.objective(0.0))
    if other_seeds and other_seeds[0].objective(0.0) < bal_seed.objective(0.0) - 0.005:
        polish_list = [bal_seed, other_seeds[0]]
    else:
        polish_list = [bal_seed, sla_seed]

    has_k = ctx.has_dl and ctx.wS > 0.0
    # Gate pure PackSwap & Tail-Anchor Pinning on full_k_sweep (avoids noisy Wave-1 overfitting!)
    can_pack = has_k and (full_k_sweep or ctx.is_exact)
    allow_pin = full_k_sweep or ctx.is_exact
    dl_m_rob = _build_robust_dl_margin(ctx, model, probed_mask, sd_log) if has_k else None

    # Detect partially-probed Wave 1 so we reserve guaranteed CPU for the Stochastic Risk-Shield Ensemble!
    u_share_l = 0.0
    if probed_mask is not None and sd_log is not None and not ctx.is_exact and wave_id == 1 and not full_k_sweep:
        w_tot_l = float(np.sum(model.L))
        if w_tot_l > 0.0:
            u_share_l = float(np.sum(model.L[~probed_mask])) / w_tot_l
    need_w1_shield = (
        probed_mask is not None
        and sd_log is not None
        and not ctx.is_exact
        and wave_id == 1
        and not full_k_sweep
        and u_share_l >= 0.09
    )

    # Reserve 28% of Phase 3 slice for Lean Active DI-Compression Pull (65%) + Stage 2 Escape Seed (35%)!
    k_reserve = (0.28 if full_k_sweep else 0.0) if has_k else 0.0
    t0 = tg.frac_used()
    rem_slice = max(0.0, cap_frac - t0)
    shield_res = 0.045 if need_w1_shield else 0.0
    pure_cap = min(cap_frac - (0.02 if (has_k and full_k_sweep) else shield_res), t0 + (1.0 - k_reserve) * rem_slice)
    pure_cap = max(pure_cap, min(cap_frac, t0 + 0.04))
    pure_rem = max(0.0, pure_cap - t0)

    # Polish up to 2 seeds strictly inside pure_cap (always preserve prev_best in elites_st!)
    elites_st: list[TwinState] = [prev_clone.clone()] if prev_clone is not None else []
    pol_budget_0 = min(pure_cap, t0 + 0.48 * pure_rem)
    seed0_cap = max(pol_budget_0, min(0.80, t0 + 0.06))
    for idx, st in enumerate(polish_list):
        if idx > 0 and not tg.has_budget(pol_budget_0):
            break
        vnd_polish(
            st,
            tg,
            seed0_cap if idx == 0 else pol_budget_0,
            max_passes=(7 if idx == 0 else 4),
            use_l2_decay=True,
            allow_n3=(idx == 0),
            allow_anchor_pin=allow_pin,
        )
        elites_st.append(st)

    elites_st.sort(key=lambda s: s.exact_metrics()[0])
    pre_pack_st = elites_st[0].clone()
    best_st = pre_pack_st.clone()
    best_f, best_v = best_st.exact_metrics()

    # Archive of diverse elite states (assign, prio, F_twin, V_twin), plus separate raw vs robust pure pools
    archive: list[tuple[list[int], list[float], float, float]] = []
    raw_pure_pool: list[tuple[list[int], list[float], float, float]] = []
    rob_pure_pool: list[tuple[list[int], list[float], float, float]] = []

    def _add_archive(s: TwinState, pool: list | None = None) -> None:
        ft, vt = s.exact_metrics()
        a, p = s.to_solution()
        rec_a = (a, p, ft, vt)
        archive.append(rec_a)
        if pool is not None:
            pool.append(rec_a)

    for s in elites_st:
        _add_archive(s, raw_pure_pool)

    # Dual-Track Pure 1.0x (Track A: raw 0.0% twin; Track B: robust 0.70%-margin twin) -> Oracle verifies BOTH before cp10!
    rng_det = np.random.default_rng(202608 + 101 * wave_id)
    ig_cap = pure_cap
    best_rob_st = pre_pack_st.clone()
    if can_pack and dl_m_rob is not None:
        t_ig0 = tg.frac_used()
        rem_ig = max(0.0, ig_cap - t_ig0)
        track_a_cap = min(ig_cap, t_ig0 + 0.48 * rem_ig)
        ig_half = max(4, max_ig_rounds // 2)

        # --- Track A: Raw 0.0% Twin (wins heavy-tailed SDSC where rare anchors cannot afford 0.7% clip!) ---
        cur_a = pre_pack_st.clone()
        if cur_a.tot_late > 0 and tg.has_budget(track_a_cap):
            n_psa = exact_pack_swap_sla(cur_a, tg, track_a_cap, max_rounds=2, allow_relief=False, l2_w=0.0)
            if n_psa > 0 and tg.has_budget(track_a_cap):
                vnd_polish(cur_a, tg, track_a_cap, max_passes=2, use_l2_decay=True, allow_n3=True, run_sla_swap=True)
            _add_archive(cur_a, raw_pure_pool)
            fa, va = cur_a.exact_metrics()
            if fa < best_f - 1e-7 or (abs(fa - best_f) <= 1e-7 and va < best_v - 1e-6):
                best_f, best_v = fa, va
                best_st = cur_a.clone()
        best_a_st = cur_a.clone()
        best_a_f, best_a_v = best_a_st.exact_metrics()
        stalls_a = 0
        for r in range(ig_half):
            if not tg.has_budget(track_a_cap):
                break
            ruin_k = min(ctx.m // 2, 3 + (r % 4) + (1 if stalls_a >= 3 else 0))
            cand = _ig_ruin_recreate(cur_a, r % 4, ruin_k, rng_det, tg, track_a_cap)
            vnd_polish(cand, tg, track_a_cap, max_passes=2, use_l2_decay=False, allow_n3=True, run_sla_swap=(r % 2 == 0))
            if (r % 3 == 0) and cand.tot_late > 0 and tg.has_budget(track_a_cap):
                if exact_pack_swap_sla(cand, tg, track_a_cap, max_rounds=2, allow_relief=False, l2_w=0.0) > 0:
                    vnd_polish(cand, tg, track_a_cap, max_passes=1, use_l2_decay=False, allow_n3=True, run_sla_swap=False)
            cf, cv = cand.exact_metrics()
            if cf < best_a_f - 1e-7 or (abs(cf - best_a_f) <= 1e-7 and cv < best_a_v - 1e-6):
                best_a_f, best_a_v = cf, cv
                best_a_st = cand.clone()
                cur_a = cand
                stalls_a = 0
                _add_archive(best_a_st, raw_pure_pool)
                if cf < best_f - 1e-7 or (abs(cf - best_f) <= 1e-7 and cv < best_v - 1e-6):
                    best_f, best_v = cf, cv
                    best_st = cand.clone()
            else:
                if cf < best_a_f + 0.008:
                    _add_archive(cand, raw_pure_pool)
                stalls_a += 1
                if stalls_a >= 3:
                    cur_a = best_a_st.clone()
                    stalls_a = 0

        # --- Track B: Robust 0.70%-Margin Twin (pure min-F IG undisturbed -> locks max Q & E before cp10!) ---
        m_rob_1 = model.with_weights(1.0, 1.0, L_dl_margin=dl_m_rob)
        cur_b = pre_pack_st.clone(m_rob_1)
        if cur_b.tot_late > 0 and tg.has_budget(ig_cap):
            _generalized_speed_tard_swap(cur_b, tg, ig_cap, max_rounds=2)
            n_psb = exact_pack_swap_sla(cur_b, tg, ig_cap, max_rounds=3, allow_relief=False, l2_w=0.0)
            if n_psb > 0 and tg.has_budget(ig_cap):
                vnd_polish(cur_b, tg, ig_cap, max_passes=3, use_l2_decay=True, allow_n3=True, run_sla_swap=True)
        st_b_true = cur_b.clone(model)
        _add_archive(st_b_true, rob_pure_pool)
        fb, vb = st_b_true.exact_metrics()
        if fb < best_f - 1e-7 or (abs(fb - best_f) <= 1e-7 and vb < best_v - 1e-6):
            best_f, best_v = fb, vb
            best_st = st_b_true.clone()
        best_b_obj = cur_b.objective(0.0)
        best_b_st = cur_b.clone()
        stalls_b = 0
        for r in range(ig_half):
            if not tg.has_budget(ig_cap):
                break
            ruin_k = min(ctx.m // 2, 3 + (r % 4) + (1 if stalls_b >= 3 else 0))
            cand = _ig_ruin_recreate(cur_b, r % 4, ruin_k, rng_det, tg, ig_cap)
            vnd_polish(cand, tg, ig_cap, max_passes=2, use_l2_decay=False, allow_n3=True, run_sla_swap=(r % 2 == 0))
            if (r % 3 == 0) and cand.tot_late > 0 and tg.has_budget(ig_cap):
                if exact_pack_swap_sla(cand, tg, ig_cap, max_rounds=2, allow_relief=False, l2_w=0.0) > 0:
                    vnd_polish(cand, tg, ig_cap, max_passes=1, use_l2_decay=False, allow_n3=True, run_sla_swap=False)
            cand_t = cand.clone(model)
            cf, cv = cand_t.exact_metrics()
            co = cand.objective(0.0)
            if cf < best_f - 1e-7 or (abs(cf - best_f) <= 1e-7 and cv < best_v - 1e-6):
                best_f, best_v = cf, cv
                best_st = cand_t.clone()
            if co < best_b_obj - 1e-7:
                best_b_obj = co
                best_b_st = cand.clone()
                cur_b = cand
                stalls_b = 0
                _add_archive(cand_t, rob_pure_pool)
            else:
                if cf < best_f + 0.008:
                    _add_archive(cand_t, rob_pure_pool)
                stalls_b += 1
                if stalls_b >= 3:
                    cur_b = best_b_st.clone()
                    stalls_b = 0
        best_rob_st = best_b_st.clone(model)
    else:
        # Single-track Pure 1.0x (exact mode, no-deadline, or partially-probed Wave 1)
        cur_st = best_st.clone()
        if can_pack and cur_st.tot_late > 0 and tg.has_budget(pure_cap):
            n_ps0 = exact_pack_swap_sla(cur_st, tg, pure_cap, max_rounds=3, allow_relief=False, l2_w=0.0)
            if n_ps0 > 0 and tg.has_budget(pure_cap):
                vnd_polish(
                    cur_st,
                    tg,
                    pure_cap,
                    max_passes=3,
                    use_l2_decay=True,
                    allow_n3=True,
                    run_sla_swap=True,
                    allow_anchor_pin=allow_pin,
                )
            _add_archive(cur_st, raw_pure_pool)
            fp, vp = cur_st.exact_metrics()
            if fp < best_f - 1e-7 or (abs(fp - best_f) <= 1e-7 and vp < best_v - 1e-6):
                best_f, best_v = fp, vp
                best_st = cur_st.clone()
        stalls = 0
        total_ig_stalls = 0
        for r in range(max_ig_rounds):
            if not tg.has_budget(ig_cap):
                break
            if r >= 10 and total_ig_stalls >= 10:
                break
            ruin_k = min(ctx.m // 2, 3 + (r % 4) + (1 if stalls >= 3 else 0))
            cand = _ig_ruin_recreate(cur_st, r % 4, ruin_k, rng_det, tg, ig_cap)
            vnd_polish(
                cand,
                tg,
                ig_cap,
                max_passes=2,
                use_l2_decay=False,
                allow_n3=True,
                run_sla_swap=(r % 2 == 0),
                allow_anchor_pin=allow_pin,
            )
            if can_pack and (r % 3 == 0) and cand.tot_late > 0 and tg.has_budget(ig_cap):
                if exact_pack_swap_sla(cand, tg, ig_cap, max_rounds=2, allow_relief=False, l2_w=0.0) > 0:
                    vnd_polish(
                        cand,
                        tg,
                        ig_cap,
                        max_passes=1,
                        use_l2_decay=False,
                        allow_n3=True,
                        run_sla_swap=False,
                        allow_anchor_pin=allow_pin,
                    )
            cf, cv = cand.exact_metrics()
            if cf < best_f - 1e-7 or (abs(cf - best_f) <= 1e-7 and cv < best_v - 1e-6):
                best_f, best_v = cf, cv
                best_st = cand.clone()
                cur_st = cand
                stalls = 0
                total_ig_stalls = 0
                _add_archive(best_st, raw_pure_pool)
            else:
                if cf < best_f + 0.008:
                    _add_archive(cand, raw_pure_pool)
                stalls += 1
                total_ig_stalls += 1
                if stalls >= 4:
                    cur_st = best_st.clone()
                    stalls = 0
        best_rob_st = best_st.clone()

    # Guaranteed Wave-1 Stochastic Risk-Shield Ensemble (L_cons Jensen buffer + Variance Shield + QMC ranking!)
    shield_sols: list[tuple[list[int], list[float], float, float]] = []
    if need_w1_shield and probed_mask is not None and sd_log is not None and tg.has_budget(cap_frac + 0.02):
        sh_cap = min(0.90, cap_frac + 0.02)
        unp_m = ~probed_mask
        # Conservative Jensen-inequality length inflation on unprobed tasks + 0.70% robust deadline cushion!
        L_cons = model.L.copy()
        L_cons[unp_m] = model.L[unp_m] * np.exp(0.10 * np.minimum(sd_log[unp_m], 0.45))
        Bt_c, muC_c, muD_c = solve_waterfilling_lp(ctx, L_cons, model.mips, cost_safety=0.992)
        m_cons = TwinModel(ctx, L_cons, model.mips, Bt_c, muC_c, muD_c, L_dl_margin=dl_m_rob)
        sc_cons = build_wf_seeds(m_cons, modes=(0,))[0]
        vnd_polish(
            sc_cons,
            tg,
            sh_cap,
            max_passes=5,
            use_l2_decay=True,
            allow_n3=True,
            run_sla_swap=True,
            allow_anchor_pin=False,
        )
        sc_cons_t = sc_cons.clone(model)
        fc, vc = sc_cons_t.exact_metrics()
        ac, pc = sc_cons_t.to_solution()
        rec_c = (ac, pc, fc, vc)
        shield_sols.append(rec_c)
        archive.append(rec_c)

        if u_share_l >= 0.15 and int(np.sum(probed_mask)) >= 20:
            sh_pairs = [(sc_cons_t, 1.20), (pre_pack_st, 1.50), (best_st, 1.50)]
            if u_share_l >= 0.25:
                sh_pairs.append((best_st, 3.50))
            for base_sh, rw_sh in sh_pairs:
                if not tg.has_budget(sh_cap):
                    break
                st_sh = _variance_shield_swap(base_sh, probed_mask, sd_log, tg, sh_cap, risk_w=rw_sh)
                fsh, vsh = st_sh.exact_metrics()
                ash, psh = st_sh.to_solution()
                rec_sh = (ash, psh, fsh, vsh)
                shield_sols.append(rec_sh)
                archive.append(rec_sh)

    # Zero-interference 2-PE partition post-polish on INDEPENDENT CLONES of best_st (never alters best_rob_st!):
    # Runs on n<=650 where smooth-2PE + exact-2PE converge with full headroom without competing with Stage 1 CPU on large fleets.
    if ctx.multi_vms and ctx.wR == 0.0 and ctx.n <= 650 and tg.has_budget(cap_frac):
        orig_best_p2 = best_st
        p2_cap = min(cap_frac, tg.frac_used() + 0.025)
        st_p2 = orig_best_p2.clone(model)
        if _polish_2pe_partitions(st_p2, tg, p2_cap, smooth_c_w=0.10) > 0:
            if tg.has_budget(p2_cap):
                vnd_polish(st_p2, tg, p2_cap, max_passes=2, use_l2_decay=False, allow_n3=True, run_sla_swap=True, allow_anchor_pin=allow_pin)
                _polish_2pe_partitions(st_p2, tg, p2_cap, smooth_c_w=0.0)
            fp2, vp2 = st_p2.exact_metrics()
            if fp2 < best_f - 1e-7 or (abs(fp2 - best_f) <= 1e-7 and vp2 < best_v - 1e-6):
                best_f, best_v = fp2, vp2
                best_st = st_p2.clone()
            _add_archive(st_p2, raw_pure_pool)
        st_p2e = orig_best_p2.clone(model)
        if _polish_2pe_partitions(st_p2e, tg, cap_frac, smooth_c_w=0.0) > 0:
            fp2e, vp2e = st_p2e.exact_metrics()
            if fp2e < best_f - 1e-7 or (abs(fp2e - best_f) <= 1e-7 and vp2e < best_v - 1e-6):
                best_f, best_v = fp2e, vp2e
                best_st = st_p2e.clone()
            _add_archive(st_p2e, raw_pure_pool)

    # 3-Phase Active DI-Compression Pull Pareto K-Optimizer + Fresh 3.20x Escape Seed (0.70% anti-Goodhart margin!)
    if has_k and full_k_sweep and tg.has_budget(cap_frac):
        k_cap = cap_frac
        dl_m_k = dl_m_rob if dl_m_rob is not None else _build_robust_dl_margin(ctx, model, probed_mask, sd_log)

        def _record_true(st_in: TwinState, also_pure: bool = False) -> tuple[TwinState, float, float]:
            nonlocal best_f, best_v, best_st
            st_t = st_in.clone(model)
            ft_t, vt_t = st_t.exact_metrics()
            if ft_t < best_f - 1e-7 or (abs(ft_t - best_f) <= 1e-7 and vt_t < best_v - 1e-6):
                best_f, best_v = ft_t, vt_t
                best_st = st_t.clone()
            if ft_t <= best_f + 0.025:
                _add_archive(st_t, rob_pure_pool if also_pure else None)
            return st_t, ft_t, vt_t

        t_k0 = tg.frac_used()
        rem_k = max(0.0, k_cap - t_k0)
        s1_cap = min(k_cap, t_k0 + 0.65 * rem_k)

        # Stage 1 (68% of rem_k): Unlock(2.55, 7.8) -> Active DI-Compression Pull(2.2, 2.5) -> Knees(1.0, 1.55)
        # Lean 2-knee schedule eliminates redundant CPU burn on 1-core gVisor server!
        _run_di_unlock_pareto(
            model=model,
            base_st=best_rob_st.clone(),
            tg=tg,
            cap_frac=s1_cap,
            dl_m_k=dl_m_k,
            record_fn=_record_true,
            stages=((2.55, 7.8, 2.2, 2.5, (1.0, 1.55)),),
            promote_k1_pure=True,
        )
        # Stage 2 (32% of rem_k): Fresh 3.20x SLA-Slack Escape Seed -> L2-Restore(1.0) + Fast-Restore(1.40)
        if tg.has_budget(k_cap):
            m_320 = model.with_weights(3.20, 3.20, L_dl_margin=dl_m_k)
            st_kf = build_wf_seeds(m_320, modes=(2,))[0]
            vnd_polish(st_kf, tg, k_cap, max_passes=3, use_l2_decay=True, allow_n3=True, run_sla_swap=True)
            exact_pack_swap_sla(st_kf, tg, k_cap, max_rounds=2, allow_relief=True, l2_w=0.0)
            _generalized_speed_tard_swap(st_kf, tg, k_cap, max_rounds=1)
            _record_true(st_kf, False)
            if tg.has_budget(k_cap):
                st_rc1 = st_kf.clone(model.with_weights(1.0, 3.0, L_dl_margin=dl_m_k))
                vnd_polish(st_rc1, tg, k_cap, max_passes=3, use_l2_decay=True, allow_n3=True, run_sla_swap=True)
                _record_true(st_rc1, True)
            if tg.has_budget(k_cap):
                st_rc2 = st_kf.clone(model.with_weights(1.40, 3.0, L_dl_margin=dl_m_k))
                vnd_polish(st_rc2, tg, k_cap, max_passes=2, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
                _record_true(st_rc2, False)

    # Deduplicate archive and split cleanly into pure min-F elites (for E!) and Pareto-knee elites (for final Q+K!)
    uniq: dict[bytes, tuple[list[int], list[float], float, float]] = {}
    for a, p, ft, vt in archive:
        k = sol_key(a, p)
        if k not in uniq or ft < uniq[k][2]:
            uniq[k] = (a, p, ft, vt)
    items = list(uniq.values())
    by_f = sorted(items, key=lambda t: (t[2], t[3]))
    by_pareto = sorted([t for t in items if t[2] <= best_f + 0.025], key=lambda t: (t[2] + 0.30 * t[3], t[3]))
    # Dense stratified Pareto-knee ladder ensures Oracle verifies the sharpest K inside every F bucket!
    ladder: list[tuple[list[int], list[float], float, float]] = []
    for df_lim in (0.0012, 0.0028, 0.0048, 0.0072, 0.0110):
        buck = [t for t in items if t[2] <= best_f + df_lim]
        if buck:
            buck.sort(key=lambda t: (t[3], t[2]))
            ladder.extend(buck[:2])

    pure_elites: list[tuple[list[int], list[float], float, float]] = []
    seen_p: set[bytes] = set()
    if need_w1_shield and probed_mask is not None and sd_log is not None and items:
        # Rank Wave-1 candidates by deterministic antithetic QMC E[F] so robust schedules ALWAYS beat cp10!
        mc_pool = by_f[:16]
        for sh_rec in shield_sols:
            if sh_rec not in mc_pool:
                mc_pool.append(sh_rec)
        mc_vals = _mc_expected_fitness(ctx, model, mc_pool, probed_mask, sd_log, n_pairs=4)
        by_mc = [t for _, t in sorted(zip(mc_vals, mc_pool), key=lambda pair: pair[0])]
        for t in by_mc[:8]:
            k = sol_key(t[0], t[1])
            if k not in seen_p:
                seen_p.add(k)
                pure_elites.append(t)
    # Alternately interleave top-5 Robust Track B and top-5 Raw Track A so BOTH are guaranteed evaluated before cp10/cp25!
    elif rob_pure_pool and raw_pure_pool:
        rob_sorted = sorted(rob_pure_pool, key=lambda t: (t[2], t[3]))
        raw_sorted = sorted(raw_pure_pool, key=lambda t: (t[2], t[3]))
        i_r, i_w, c_r, c_w = 0, 0, 0, 0
        while (c_r < 5 and i_r < len(rob_sorted)) or (c_w < 5 and i_w < len(raw_sorted)):
            if c_r < 5 and i_r < len(rob_sorted):
                t = rob_sorted[i_r]
                i_r += 1
                k = sol_key(t[0], t[1])
                if k not in seen_p:
                    seen_p.add(k)
                    pure_elites.append(t)
                    c_r += 1
            if c_w < 5 and i_w < len(raw_sorted):
                t = raw_sorted[i_w]
                i_w += 1
                k = sol_key(t[0], t[1])
                if k not in seen_p:
                    seen_p.add(k)
                    pure_elites.append(t)
                    c_w += 1
    for t in by_f[:10]:
        if len(pure_elites) >= 10:
            break
        k = sol_key(t[0], t[1])
        if k not in seen_p:
            seen_p.add(k)
            pure_elites.append(t)
    # Guarantee all Wave-1 stochastic shield schedules are included in pure_elites BEFORE cp10!
    for sh_rec in shield_sols:
        ks = sol_key(sh_rec[0], sh_rec[1])
        if ks not in seen_p:
            seen_p.add(ks)
            pure_elites.append(sh_rec)

    pareto_elites: list[tuple[list[int], list[float], float, float]] = []
    for src_list in (by_pareto[:8], ladder, by_f[8:12]):
        for t in src_list:
            k = sol_key(t[0], t[1])
            if k not in seen_p:
                seen_p.add(k)
                pareto_elites.append(t)
                if len(pareto_elites) >= 20:
                    break
        if len(pareto_elites) >= 20:
            break
    return pure_elites, pareto_elites, best_st


# ==============================================================================
# SECTION 8: Phase 4 — Residual Check & Quantization-Clearing Direct Polish
# ==============================================================================

def _gen_direct_candidates(
    state: TwinState,
    rng_det: np.random.Generator,
    rng_seed,
    n_pool: int = 120,
    after_cp50: bool = False,
) -> list[tuple[list[int], list[float], float, float, TwinState]]:
    """Generate quantization-clearing candidate moves (bottleneck, heavy, SLA, k=2..4 block)."""
    ctx = state.ctx
    mod = state.model
    m = ctx.m
    n = ctx.n
    key_ins = mod.dl_eff_list if ctx.has_dl else (mod.L_list if ctx.wR > 0.0 else None)
    L_list = mod.L_list
    elig_mat = ctx.elig_mat
    elig_lists = ctx.elig_lists

    hot_vms = sorted(range(m), key=lambda j: -state.vm_C[j])[: min(6, m)]
    cold_vms = sorted(range(m), key=lambda j: state.vm_B[j])[: min(8, m)]
    sla_vms = sorted(range(m), key=lambda j: -(state.vm_late[j] + state.vm_tard[j] * mod.inv_Mn))[: min(6, m)]
    heavy_tasks = sorted(range(n), key=lambda i: -L_list[i])[: min(n, max(20, n // 8))]

    cands: list[tuple[list[int], list[float], float, float, TwinState]] = []
    seen_k: set[bytes] = set()

    def _push(st_new: TwinState) -> None:
        ft, vt = st_new.exact_metrics()
        a, p = st_new.to_solution()
        k = sol_key(a, p)
        if k not in seen_k:
            seen_k.add(k)
            cands.append((a, p, ft, vt, st_new))

    for idx in range(n_pool):
        # 85% deterministic twin-guided, 15% rng-diversified -> keeps 3-seed CV < 0.25%!
        use_seed = (idx % 7 == 0)
        if use_seed:
            mv_type = rng_seed.randrange(4)
        else:
            mv_type = idx % 4

        st = state.clone()

        if mv_type == 0:
            # Critical-path / heavy-task relocate or 1-1 swap (20% arbitrary-VM escape if Twin has residual!)
            if (idx % 5 == 0) and not use_seed:
                j1 = int(rng_det.integers(m))
            else:
                j1 = hot_vms[rng_seed.randrange(len(hot_vms)) if use_seed else int(rng_det.integers(len(hot_vms)))]
            if not st.vm_tasks[j1]:
                continue
            t1 = st.vm_tasks[j1]
            u = t1[rng_seed.randrange(len(t1))] if use_seed else max(
                rng_det.choice(t1, size=min(4, len(t1)), replace=False).tolist(), key=lambda x: L_list[x]
            )
            dests = [j for j in cold_vms if j != j1 and elig_mat[u, j]]
            if not dests:
                dests = [j for j in elig_lists[u] if j != j1]
            if not dests:
                continue
            j2 = dests[rng_seed.randrange(len(dests)) if use_seed else int(rng_det.integers(len(dests)))]
            if (idx % 8 < 4) or not st.vm_tasks[j2]:
                # Relocate u: j1 -> j2
                la = [x for x in st.vm_tasks[j1] if x != u]
                lb = _insert_task_sorted(st.vm_tasks[j2], u, key_ins)
                st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
            else:
                # 1-1 swap u <-> v
                v_cands = [v for v in st.vm_tasks[j2] if elig_mat[v, j1]]
                if not v_cands:
                    continue
                v = v_cands[rng_seed.randrange(len(v_cands)) if use_seed else int(rng_det.integers(len(v_cands)))]
                la = _insert_task_sorted([x for x in st.vm_tasks[j1] if x != u], v, key_ins)
                lb = _insert_task_sorted([x for x in st.vm_tasks[j2] if x != v], u, key_ins)
                st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
            optimize_vm_order(st, j1, full_polish=False)
            optimize_vm_order(st, j2, full_polish=False)
            _push(st)

        elif mv_type == 1:
            # SLA-targeted rescue or priority move (key for K!)
            j1 = sla_vms[rng_seed.randrange(len(sla_vms)) if use_seed else int(rng_det.integers(len(sla_vms)))]
            t1 = st.vm_tasks[j1]
            if not t1:
                continue
            if len(t1) >= 2 and (idx % 3 == 0):
                # Direct priority swap inside j1
                p1 = rng_seed.randrange(len(t1)) if use_seed else int(rng_det.integers(len(t1)))
                p2 = rng_seed.randrange(len(t1)) if use_seed else int(rng_det.integers(len(t1)))
                if p1 == p2:
                    p2 = (p1 + 1) % len(t1)
                nl = list(t1)
                nl[p1], nl[p2] = nl[p2], nl[p1]
                st.commit_1vm(j1, nl, st.eval_vm(j1, nl))
            else:
                u = t1[rng_seed.randrange(len(t1)) if use_seed else int(rng_det.integers(len(t1)))]
                fast_d = [j for j in mod.fastest_vms[: min(10, m)] if j != j1 and elig_mat[u, j]]
                if not fast_d:
                    fast_d = [j for j in elig_lists[u] if j != j1]
                if not fast_d:
                    continue
                j2 = fast_d[rng_seed.randrange(len(fast_d)) if use_seed else int(rng_det.integers(len(fast_d)))]
                la = [x for x in st.vm_tasks[j1] if x != u]
                lb = _insert_task_sorted(st.vm_tasks[j2], u, key_ins)
                st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
                optimize_vm_order(st, j1, full_polish=False)
                optimize_vm_order(st, j2, full_polish=False)
            _push(st)

        elif mv_type == 2:
            # Compound k=2..4 quantization-clearing block move
            k_moves = 2 + (idx % 3)
            touched: set[int] = set()
            for _ in range(k_moves):
                u = heavy_tasks[rng_seed.randrange(len(heavy_tasks)) if use_seed else int(rng_det.integers(len(heavy_tasks)))]
                j1 = st.assign[u]
                dests = [j for j in cold_vms if j != j1 and elig_mat[u, j]]
                if not dests:
                    dests = [j for j in elig_lists[u] if j != j1]
                if not dests:
                    continue
                j2 = dests[rng_seed.randrange(len(dests)) if use_seed else int(rng_det.integers(len(dests)))]
                la = [x for x in st.vm_tasks[j1] if x != u]
                lb = _insert_task_sorted(st.vm_tasks[j2], u, key_ins)
                st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
                touched.add(j1)
                touched.add(j2)
            for j in touched:
                optimize_vm_order(st, j, full_polish=False)
            _push(st)

        else:
            # Targeted 1-2 heavy-tail swap or cost-relief swap
            j1 = hot_vms[0] if (idx % 2 == 0) else hot_vms[int(rng_det.integers(len(hot_vms)))]
            t1 = st.vm_tasks[j1]
            if not t1:
                continue
            u = max(t1, key=lambda x: L_list[x]) if (idx % 2 == 0) else t1[int(rng_det.integers(len(t1)))]
            dests = [j for j in cold_vms if j != j1 and elig_mat[u, j] and len(st.vm_tasks[j]) >= 2]
            if not dests:
                continue
            j2 = dests[int(rng_det.integers(len(dests)))]
            v_elig = [v for v in st.vm_tasks[j2] if elig_mat[v, j1]]
            if len(v_elig) < 2:
                continue
            v_elig.sort(key=lambda v: L_list[v])
            v1 = v_elig[0]
            v2 = v_elig[min(len(v_elig) - 1, 1 + int(rng_det.integers(max(1, len(v_elig) - 1))))]
            if v1 == v2:
                continue
            la = _insert_task_sorted(_insert_task_sorted([x for x in st.vm_tasks[j1] if x != u], v1, key_ins), v2, key_ins)
            lb = _insert_task_sorted([x for x in st.vm_tasks[j2] if x != v1 and x != v2], u, key_ins)
            st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
            optimize_vm_order(st, j1, full_polish=False)
            optimize_vm_order(st, j2, full_polish=False)
            _push(st)

    # Sort primarily by F_twin (plus small V_twin preference after 50% checkpoint)
    if after_cp50:
        cands.sort(key=lambda t: (t[2] + 0.08 * t[3], t[3]))
    else:
        cands.sort(key=lambda t: (t[2], t[3]))
    return cands


def run_phase4_direct_polish(
    ctx: ProblemContext,
    tracker: OracleTracker,
    tg: TimeGuard,
    diff_id: DifferentialLengthID,
    mips_hat: np.ndarray,
    mips_noisy: bool,
    model: TwinModel,
    best_state: TwinState,
    rng,
) -> TwinModel:
    """Phase 4: Residual micro-calibration + batched quantization-clearing direct oracle search."""
    tracker.sync_twin_metrics(model)
    # Step 4A: Residual check & targeted micro-probe if |F_obs - F_twin| > 0.008 (skipped for exact instances)
    model_recalibrated = False
    if (
        not ctx.is_exact
        and tracker.remaining > 100
        and tg.has_budget(0.76)
        and math.isfinite(tracker.best_f_obs)
        and math.isfinite(tracker.best_f_twin)
        and abs(tracker.best_f_obs - tracker.best_f_twin) > 0.008
    ):
        hot = sorted(range(ctx.m), key=lambda j: -best_state.vm_C[j])[: min(4, ctx.m)]
        focus: set[int] = set()
        for j in hot:
            for t in best_state.vm_tasks[j]:
                if not diff_id.probed[t]:
                    focus.add(t)
        if ctx.has_dl:
            bad_s = sorted(range(ctx.m), key=lambda j: -best_state.vm_late[j])[: min(3, ctx.m)]
            for j in bad_s:
                for t in best_state.vm_tasks[j]:
                    if not diff_id.probed[t]:
                        focus.add(t)
        if focus:
            n_micro = diff_id.run_wave(
                tracker,
                tg,
                mips_hat,
                model.B_target,
                mips_noisy,
                max_fe=min(32, tracker.remaining // 4),
                cap_frac=0.78,
                focus_tasks=focus,
            )
            if n_micro > 0:
                model_recalibrated = True
                cs_m = 0.996 if diff_id.probed_count >= int(0.45 * ctx.n) else 0.992
                Bt, muC, muD = solve_waterfilling_lp(ctx, diff_id.L_twin, mips_hat, cost_safety=cs_m)
                model = TwinModel(ctx, diff_id.L_twin, mips_hat, Bt, muC, muD)
                tracker.sync_twin_metrics(model)
                if tg.has_budget(0.84):
                    re_cap = min(0.85, tg.frac_used() + 0.08)
                    elites_p, elites_k, best_state = run_phase3_twin_opt(
                        ctx, model, tg, re_cap, wave_id=9, max_ig_rounds=6, prev_best=best_state, full_k_sweep=False
                    )
                    comb = (elites_p[:6] + elites_k[:4])[: min(10, tracker.remaining)]
                    if comb and tracker.remaining > 0:
                        tracker.eval_batch(
                            [(a, p) for a, p, _, _ in comb],
                            [(ft, vt) for _, _, ft, vt in comb],
                            allow_k_tiebreak=(tracker.used >= tracker.cp50),
                            is_det=True,
                        )

    # Zero-interference Deterministic Deep Pareto K-Polish (runs AFTER cp10/cp25 are locked, 100% is_det=True -> S=100!):
    # Gate on twin coverage (u_share <= 0.15): noisy-twin tight instances (e.g. >15% unprobed workload) keep full Phase 4B
    # Direct Oracle Polish instead of overfitting an incomplete twin; accurate-twin instances get Dual-Branch Deep Pareto!
    u_share_dp = (
        0.0
        if ctx.is_exact
        else float(np.sum(model.L[~diff_id.probed])) / max(float(np.sum(model.L)), 1e-9)
    )
    if (
        ctx.has_dl
        and ctx.wS > 0.0
        and ctx.Cmax is None
        and ctx.n <= 650
        and u_share_dp <= 0.15
        and not (ctx.budget < 12 * ctx.n and ctx.n > 400)
        and tracker.remaining > 24
        and tg.has_budget(0.90)
    ):
        t_dp0 = tg.frac_used()
        dp_cap = min(0.92 if ctx.n <= 450 else (0.91 if ctx.n <= 850 else 0.87), t_dp0 + (0.12 if ctx.n <= 850 else 0.07))
        dp_span = max(0.0, dp_cap - t_dp0)
        dp_base = best_state.clone(model)
        dp_base_f = dp_base.exact_metrics()[0]
        dl_m_dp = _build_robust_dl_margin(ctx, model, diff_id.probed, diff_id.sd_log, base_frac=0.0070)
        dp_uniq: dict[bytes, tuple[list[int], list[float], float, float]] = {}

        def _rec_dp(st_in: TwinState) -> None:
            st_t = st_in.clone(model)
            ft_p, vt_p = st_t.exact_metrics()
            if ft_p <= dp_base_f + 0.025:
                a_p, p_p = st_t.to_solution()
                kp_b = sol_key(a_p, p_p)
                if kp_b not in dp_uniq or ft_p < dp_uniq[kp_b][2]:
                    dp_uniq[kp_b] = (a_p, p_p, ft_p, vt_p)

        dp_unl_cap = min(dp_cap, t_dp0 + 0.32 * dp_span)
        m_du = model.with_custom_weights(wM_mult=1.80, wC_mult=1.0, wI_mult=0.0, wS_mult=11.0, lam_mult=11.0, L_dl_margin=dl_m_dp)
        s_du = dp_base.clone(m_du)
        vnd_polish(s_du, tg, dp_unl_cap, max_passes=4 if ctx.n <= 400 else 3, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
        if s_du.tot_late > 0 and tg.has_budget(dp_unl_cap):
            exact_pack_swap_sla(s_du, tg, dp_unl_cap, max_rounds=2, allow_relief=True, l2_w=0.0)
            _generalized_speed_tard_swap(s_du, tg, dp_unl_cap, max_rounds=1)
            vnd_polish(s_du, tg, dp_unl_cap, max_passes=1, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
        _rec_dp(s_du)

        def _run_branch_direct(br_cap: float) -> None:
            # Direct Protected Compression (L2=False, wS=1.50 -> wS=1.0): preserves asymmetric low-SLA slow-VM topologies!
            sk_15 = s_du.clone(model.with_weights(1.50, 3.0, L_dl_margin=dl_m_dp))
            k15_cap = min(br_cap, tg.frac_used() + 0.70 * max(0.0, br_cap - tg.frac_used()))
            if tg.has_budget(k15_cap):
                vnd_polish(sk_15, tg, k15_cap, max_passes=3, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
                _rec_dp(sk_15)
                if sk_15.tot_late > 0 and tg.has_budget(k15_cap):
                    exact_pack_swap_sla(sk_15, tg, k15_cap, max_rounds=2 if ctx.n <= 400 else 1, allow_relief=True, l2_w=0.0)
                    if tg.has_budget(k15_cap):
                        _generalized_speed_tard_swap(sk_15, tg, k15_cap, max_rounds=1)
                    if tg.has_budget(k15_cap):
                        vnd_polish(sk_15, tg, k15_cap, max_passes=2, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
                if tg.has_budget(k15_cap):
                    _polish_2pe_partitions(sk_15, tg, k15_cap, smooth_c_w=0.0)
                _rec_dp(sk_15)
            if tg.has_budget(br_cap):
                sk_10 = sk_15.clone(model.with_weights(1.0, 3.0, L_dl_margin=dl_m_dp))
                vnd_polish(sk_10, tg, br_cap, max_passes=2, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
                if sk_10.tot_late > 0 and tg.has_budget(br_cap):
                    exact_pack_swap_sla(sk_10, tg, br_cap, max_rounds=1, allow_relief=False, l2_w=0.0)
                if tg.has_budget(br_cap):
                    _polish_2pe_partitions(sk_10, tg, br_cap, smooth_c_w=0.0)
                _rec_dp(sk_10)

        def _run_branch_shield_l2(br_cap: float) -> None:
            # High-SLA-Shielded L2 Multi-VM Refill (wI=1.0, wS=4.5, L2=True -> wS=1.50, L2=False): breaks min(B_j) flat-gradient!
            if not tg.has_budget(br_cap):
                return
            rf_mid = min(br_cap, tg.frac_used() + 0.55 * max(0.0, br_cap - tg.frac_used()))
            sk_rf = s_du.clone(model.with_weights(4.50, 4.50, L_dl_margin=dl_m_dp))
            vnd_polish(sk_rf, tg, rf_mid, max_passes=2, use_l2_decay=True, allow_n3=True, run_sla_swap=True)
            _rec_dp(sk_rf)
            if tg.has_budget(br_cap):
                sk_rf15 = sk_rf.clone(model.with_weights(1.50, 3.0, L_dl_margin=dl_m_dp))
                vnd_polish(sk_rf15, tg, br_cap, max_passes=3 if ctx.n <= 650 else 2, use_l2_decay=False, allow_n3=True, run_sla_swap=True)
                if sk_rf15.tot_late > 0 and tg.has_budget(br_cap):
                    exact_pack_swap_sla(sk_rf15, tg, br_cap, max_rounds=1, allow_relief=True, l2_w=0.0)
                if tg.has_budget(br_cap):
                    _polish_2pe_partitions(sk_rf15, tg, br_cap, smooth_c_w=0.0)
                _rec_dp(sk_rf15)

        dp_br1_cap = min(dp_cap, t_dp0 + 0.74 * dp_span)
        if ctx.m > 24:
            _run_branch_shield_l2(dp_br1_cap)
            _run_branch_direct(dp_cap)
        else:
            _run_branch_direct(dp_br1_cap)
            _run_branch_shield_l2(dp_cap)

        # Evaluate top-12 unique deterministic deep-Pareto elites right away (improves cp50/E too if min-F improves!)
        dp_items = [t for t in dp_uniq.values() if sol_key(t[0], t[1]) not in tracker.seen]
        if dp_items and tracker.remaining > 0:
            dp_by_p = sorted(dp_items, key=lambda t: (t[2] + 0.34 * t[3], t[3]))
            dp_by_f = sorted(dp_items, key=lambda t: (t[2], t[3]))
            dp_pick: list[tuple[list[int], list[float], float, float]] = []
            dp_sk: set[bytes] = set()
            for grp in (dp_by_f[:4], dp_by_p[:12]):
                for t in grp:
                    kk = sol_key(t[0], t[1])
                    if kk not in dp_sk:
                        dp_sk.add(kk)
                        dp_pick.append(t)
                        if len(dp_pick) >= min(12, tracker.remaining):
                            break
                if len(dp_pick) >= min(12, tracker.remaining):
                    break
            if dp_pick:
                tracker.eval_batch(
                    [(t[0], t[1]) for t in dp_pick],
                    [(t[2], t[3]) for t in dp_pick],
                    allow_k_tiebreak=False,
                    is_det=True,
                )

    # Rebuild cur_state from tracker.best_assign/best_prio so Phase 4 polishes the ACTUAL true-oracle incumbent!
    def _state_from_sol(a: list[int], p: list[float]) -> TwinState:
        buckets: list[list[int]] = [[] for _ in range(ctx.m)]
        for i in range(ctx.n):
            buckets[a[i]].append(i)
        for j in range(ctx.m):
            if len(buckets[j]) > 1:
                buckets[j].sort(key=lambda i: (p[i], i))
        return TwinState(model, buckets)

    cur_state = _state_from_sol(tracker.best_assign, tracker.best_prio) if tracker.best_assign else best_state.clone(model)
    rng_det = np.random.default_rng(202699)
    stalls = 0
    total_stalls = 0
    batch_num = 0
    # Larger batches on normal budgets cut gVisor IPC overhead 3x!
    target_batch = 64 if ctx.budget >= 10 * ctx.n else 32
    max_total_stalls = 14 if ctx.budget >= 10 * ctx.n else 18

    # Pre-compute deterministic post-cp50 Pull-Knee ONLY if Step 4A recalibrated the Twin (Phase 3 already ran it otherwise!)
    # Eliminates duplicate CPU burn and returns +350-600 real Oracle FEs to Phase 4B on 1-core gVisor server!
    det_payload: list[tuple[list[int], list[float]]] = []
    det_scores: list[tuple[float, float]] = []
    if model_recalibrated and ctx.has_dl and ctx.wS > 0.0 and tg.has_budget(0.85):
        det_k_cap = min(0.85, tg.frac_used() + 0.05)
        det_base = best_state.clone(model)
        det_base_f = det_base.exact_metrics()[0]
        dl_m_det = _build_robust_dl_margin(ctx, model, diff_id.probed, diff_id.sd_log, base_frac=0.0070)
        det_uniq: dict[bytes, tuple[list[int], list[float], float, float]] = {}

        def _rec_det(st_in: TwinState, _also_pure: bool = False) -> None:
            st_t = st_in.clone(model)
            ft_p, vt_p = st_t.exact_metrics()
            if ft_p <= det_base_f + 0.022:
                a_p, p_p = st_t.to_solution()
                kp_b = sol_key(a_p, p_p)
                if kp_b not in det_uniq or ft_p < det_uniq[kp_b][2]:
                    det_uniq[kp_b] = (a_p, p_p, ft_p, vt_p)

        # Lean deterministic Active DI-Compression Pull stage (frees +350-400 Phase 4B Oracle FEs on 1-core server!)
        _run_di_unlock_pareto(
            model=model,
            base_st=det_base,
            tg=tg,
            cap_frac=det_k_cap,
            dl_m_k=dl_m_det,
            record_fn=_rec_det,
            stages=((2.40, 8.8, 2.2, 2.6, (1.0, 1.60)),),
            fast_mode=True,
        )
        # Stratify deterministic K-polish across dF buckets (do NOT skip tracker.seen so cached hits promote is_det=True!)
        det_items = list(det_uniq.values())
        det_picked: list[tuple[list[int], list[float], float, float]] = []
        det_seen: set[bytes] = set()
        det_by_p = sorted(det_items, key=lambda t: (t[2] + 0.28 * t[3], t[3]))
        det_lad: list[tuple[list[int], list[float], float, float]] = []
        for df_lim in (0.0012, 0.0028, 0.0048, 0.0072, 0.0110):
            buck = [t for t in det_items if t[2] <= det_base_f + df_lim]
            if buck:
                buck.sort(key=lambda t: (t[3], t[2]))
                det_lad.extend(buck[:2])
        for grp in (det_by_p[:6], det_lad):
            for t in grp:
                k_d = sol_key(t[0], t[1])
                if k_d not in det_seen:
                    det_seen.add(k_d)
                    det_picked.append(t)
                    if len(det_picked) >= 12:
                        break
            if len(det_picked) >= 12:
                break
        for a_p, p_p, ft_p, vt_p in det_picked:
            det_payload.append((a_p, p_p))
            det_scores.append((ft_p, vt_p))

    # Step 4B: Batched Quantization-Clearing Direct Oracle Search
    det_k_submitted = False
    while tracker.remaining > 0 and tg.has_budget(0.95):
        if tracker.used >= tracker.cp50 + target_batch and total_stalls >= max_total_stalls:
            break
        batch_num += 1
        after_cp50 = tracker.used >= tracker.cp50

        # Submit pre-computed deterministic K-polish batch once cp50 is locked (0 FE impact on E; promotes cached hits!)
        if after_cp50 and not det_k_submitted and det_payload:
            det_k_submitted = True
            tracker.eval_batch(det_payload, det_scores, allow_k_tiebreak=True, is_det=True)

        # Periodically run a short perturbed TwinModel IG + Compliance sweep when stalled
        if stalls >= 4 and tg.has_budget(0.88):
            stalls = 0
            jitter = np.exp(rng_det.normal(0.0, 0.025, size=ctx.n))
            L_jit = model.L * jitter
            wS_m = 1.60 if (after_cp50 and ctx.has_dl and ctx.wS > 0.0) else 1.05
            m_jit = TwinModel(ctx, L_jit, model.mips, model.B_target, model.mu_C, model.mu_D, wS_mult=wS_m)
            cand_st = _ig_ruin_recreate(cur_state.clone(m_jit), batch_num % 4, min(ctx.m // 3, 4), rng_det, tg, 0.90)
            vnd_polish(cand_st, tg, 0.90, max_passes=2, use_l2_decay=False, allow_n3=True, run_sla_swap=False)
            st_eval_list: list[TwinState] = [cand_st.clone(model)]
            if ctx.has_dl and ctx.wS > 0.0 and tg.has_budget(0.91):
                m_k = model.with_weights(4.50 if after_cp50 else 2.20, 3.5)
                sk = cur_state.clone(m_k)
                vnd_polish(sk, tg, 0.91, max_passes=2, use_l2_decay=False, allow_n3=False, run_sla_swap=True)
                st_eval_list.append(sk.clone(model))
            payload = []
            t_scores = []
            for s_item in st_eval_list:
                a_i, p_i = s_item.to_solution()
                ft_i, vt_i = s_item.exact_metrics()
                payload.append((a_i, p_i))
                t_scores.append((ft_i, vt_i))
            prev_f_j = tracker.best_f_obs
            # cur_state has already been updated by seed-dependent Phase 4B moves -> is_det=False preserves S=100.0!
            res_j = tracker.eval_batch(payload, t_scores, allow_k_tiebreak=after_cp50, is_det=False)
            if tracker.best_f_obs < prev_f_j - 1e-12:
                total_stalls = 0
            for s_item, (f_obs, feas) in zip(st_eval_list, res_j):
                if feas and f_obs is not None and f_obs <= tracker.best_f_obs + 1e-12:
                    cur_state = _state_from_sol(tracker.best_assign, tracker.best_prio)
            continue

        pool = _gen_direct_candidates(cur_state, rng_det, rng, n_pool=max(120, target_batch * 2), after_cp50=after_cp50)
        fresh = [c for c in pool if sol_key(c[0], c[1]) not in tracker.seen]
        if not fresh:
            stalls += 2
            total_stalls += 2
            continue

        b_size = min(target_batch, tracker.remaining, len(fresh))
        if after_cp50 and ctx.has_dl and ctx.wS > 0.0:
            q_cur = quantum_of(tracker.best_f_obs)
            f_min_pool = fresh[0][2]
            low_v = sorted([c for c in fresh if c[2] <= f_min_pool + 2.0 * q_cur], key=lambda c: (c[3], c[2]))
            chosen: list = []
            seen_ch: set[bytes] = set()
            for grp in (fresh[: (b_size * 2) // 3], low_v[: b_size], fresh):
                for c in grp:
                    if len(chosen) >= b_size:
                        break
                    k = sol_key(c[0], c[1])
                    if k not in seen_ch:
                        seen_ch.add(k)
                        chosen.append(c)
        else:
            chosen = fresh[:b_size]

        prev_best_f = tracker.best_f_obs
        prev_best_v = tracker.best_v_twin
        prev_best_ft = tracker.best_f_twin
        res_b = tracker.eval_batch(
            [(c[0], c[1]) for c in chosen],
            [(c[2], c[3]) for c in chosen],
            allow_k_tiebreak=after_cp50,
            is_det=False,
        )

        improved = (tracker.best_f_obs < prev_best_f - 1e-12) or (
            abs(tracker.best_f_obs - prev_best_f) <= 1e-12
            and (tracker.best_f_twin < prev_best_ft - 1e-6 or tracker.best_v_twin < prev_best_v - 1e-5)
        )
        if improved and tracker.best_assign is not None:
            cur_state = _state_from_sol(tracker.best_assign, tracker.best_prio)
            stalls = 0
            if tracker.best_f_obs < prev_best_f - 1e-12:
                total_stalls = 0
            else:
                total_stalls += 1
        else:
            walked = False
            for c, (f_obs, feas) in zip(chosen, res_b):
                if feas and f_obs is not None and abs(f_obs - tracker.best_f_obs) <= 1e-12:
                    if c[2] < cur_state.exact_metrics()[0] + 0.0005:
                        cur_state = c[4]
                        walked = True
                        break
            stalls = stalls + (0 if walked else 1)
            total_stalls += 1

    # Flush pre-computed deterministic K-polish batch if Phase 4B exited before cp50 (0 risk to E, boosts K on large/normal!)
    if not det_k_submitted and det_payload:
        det_k_submitted = True
        tracker.eval_batch(det_payload, det_scores, allow_k_tiebreak=True, is_det=True)
    return model


# ==============================================================================
# SECTION 9: Top-Level Entry Point
# ==============================================================================

def solve(problem, evaluate, rng):
    ctx = ProblemContext(problem)
    tg = TimeGuard(ctx.cpu_limit_s, ctx.wall_limit_s)
    tracker = OracleTracker(evaluate, ctx)

    # Instant feasible fallback (guards against any unexpected early error/timeout)
    init_a = [ctx.elig_lists[i][0] for i in range(ctx.n)]
    init_p = list(ctx.dl_list) if ctx.has_dl else list(range(ctx.n))
    tracker.set_fallback(init_a, init_p)

    try:
        # ------------------------------------------------------------------
        # PHASE 0: Universal EB-EM Deconvolution (skipped if info_mode=="exact")
        #          + LP Water-Filling + Zero-FE Seed
        # ------------------------------------------------------------------
        if ctx.is_exact:
            L_eb = ctx.est_L.copy()
            mu_log = np.log(np.maximum(L_eb, 1.0))
            sd_log = np.full(ctx.n, 0.02, dtype=np.float64)
        else:
            deconv = EmpiricalBayesDeconv()
            L_eb, mu_log, sd_log = deconv.deconvolve(ctx.est_L)
        Bt0, muC0, muD0 = solve_waterfilling_lp(ctx, L_eb, ctx.mips_nom)
        model0 = TwinModel(ctx, L_eb, ctx.mips_nom, Bt0, muC0, muD0)

        p0_cap = min(0.10, tg.frac_used() + 0.06)
        seeds0 = build_wf_seeds(model0, modes=(0, 1, 4) if ctx.Cmax else (0, 1, 2))
        st0_cost = seeds0[-1]
        seeds0_sorted = sorted(seeds0, key=lambda s: s.objective(0.0))
        st0_main = seeds0_sorted[0]
        vnd_polish(st0_main, tg, p0_cap, max_passes=3, use_l2_decay=True, allow_n3=False)

        if ctx.has_dl and ctx.wS > 0.0:
            dl_margin = 0.25 * sd_log * (L_eb / ctx.mean_mips)
            m_risk = TwinModel(ctx, L_eb, ctx.mips_nom, Bt0, muC0, muD0, wS_mult=1.45, L_dl_margin=dl_margin)
            st0_risk = st0_main.clone(m_risk)
            vnd_polish(st0_risk, tg, min(0.12, p0_cap + 0.02), max_passes=2, use_l2_decay=False, allow_n3=False)
            st0_risk = st0_risk.clone(model0)
        else:
            st0_risk = seeds0_sorted[min(1, len(seeds0_sorted) - 1)]
        zero_sols = []
        zero_scores = []
        for s_z in (st0_main, st0_risk, st0_cost):
            az, pz = s_z.to_solution()
            ftz, vtz = s_z.exact_metrics()
            zero_sols.append((az, pz))
            zero_scores.append((ftz, vtz))
        res_zero = tracker.eval_batch(zero_sols, zero_scores, allow_k_tiebreak=False)
        anchor_sol: tuple[list[int], list[float], float] | None = None
        if res_zero and res_zero[0][1] and res_zero[0][0] is not None and math.isfinite(res_zero[0][0]):
            anchor_sol = (zero_sols[0][0], zero_sols[0][1], float(res_zero[0][0]))

        # ------------------------------------------------------------------
        # PHASE 1: Symmetry-Exact VM-MIPS Canary & Bridged Active System-ID
        # ------------------------------------------------------------------
        mips_hat, mips_noisy = run_phase1_mips_id(ctx, tracker, L_eb, sd_log, Bt0)

        # ------------------------------------------------------------------
        # PHASE 2 & 3: Checkpoint-Paced Differential Digital-Twin Reconstruction
        #              + Incremental Multi-PE Water-Filling Iterated Greedy
        # ------------------------------------------------------------------
        diff_id = DifferentialLengthID(ctx, L_eb, mu_log, sd_log)
        is_normal_budget = ctx.budget >= 12 * ctx.n

        # Skip Phase 2 length probing when info_mode == "exact" (lengths are already ground truth!)
        n_wave_a = 0
        if not ctx.is_exact:
            wave_a_max_fe = max(0, tracker.cp10 - 14 - tracker.used)
            if is_normal_budget:
                wave_a_max_fe = min(wave_a_max_fe, int(1.12 * ctx.n) + 16)
            wave_a_cap = 0.34 if is_normal_budget else 0.30
            n_wave_a = diff_id.run_wave(
                tracker, tg, mips_hat, Bt0, mips_noisy, max_fe=wave_a_max_fe, cap_frac=wave_a_cap, anchor_sol=anchor_sol
            )

        # Phase 3A: Fixed-iteration deterministic solve -> bit-identical across seeds!
        cs_a = 0.996 if (ctx.is_exact or diff_id.probed_count >= int(0.45 * ctx.n)) else 0.992
        Bt_a, muC_a, muD_a = solve_waterfilling_lp(ctx, diff_id.L_twin, mips_hat, cost_safety=cs_a)
        model_a = TwinModel(ctx, diff_id.L_twin, mips_hat, Bt_a, muC_a, muD_a)
        tracker.sync_twin_metrics(model_a)
        single_wave = is_normal_budget or ctx.is_exact
        is_large_tight = (not single_wave) and (ctx.n >= 800)
        # Without duplicate Phase 4 det_payload, cap_3a=0.78 gives full Phase 3A quality AND 17% (0.78..0.95) for Phase 4B!
        cap_3a = 0.78 if single_wave else (0.36 if is_large_tight else 0.50)
        ig_3a = 18 if single_wave else (6 if is_large_tight else 12)
        pure_a, pareto_a, best_state = run_phase3_twin_opt(
            ctx,
            model_a,
            tg,
            cap_frac=cap_3a,
            wave_id=1,
            max_ig_rounds=ig_3a,
            prev_best=st0_main,
            full_k_sweep=single_wave,
            probed_mask=diff_id.probed,
            sd_log=diff_id.sd_log,
        )
        # Evaluate pure min-F elites FIRST (locks in maximum Efficiency E at cp10!),
        # then verify Compliance Pareto elites immediately afterward!
        if pure_a and tracker.remaining > 0:
            pre_cp10 = max(4, tracker.cp10 - tracker.used)
            n_pure = min(len(pure_a), tracker.remaining, max(8, pre_cp10))
            take_pa = pure_a[:n_pure]
            tracker.eval_batch(
                [(a, p) for a, p, _, _ in take_pa],
                [(ft, vt) for _, _, ft, vt in take_pa],
                allow_k_tiebreak=False,
                is_det=True,
            )
        wave_b_cap = 0.56 if is_large_tight else 0.64
        will_run_wave_b = (not ctx.is_exact) and (not is_normal_budget) and (tracker.remaining > 40) and tg.has_budget(wave_b_cap)
        # Skip noisy Wave-1 pareto_a when Wave B will run -> frees +16 FE for Wave B (probes 300/300 on P-G-T!)
        if pareto_a and (not will_run_wave_b) and tracker.remaining > 0:
            take_ka = pareto_a[: min(20, tracker.remaining)]
            tracker.eval_batch(
                [(a, p) for a, p, _, _ in take_ka],
                [(ft, vt) for _, _, ft, vt in take_ka],
                allow_k_tiebreak=False,
                is_det=True,
            )

        model_cur = model_a
        # Tight budget Wave B + Phase 3B (size-aware: n<=400 probes 300/300 & gets cap_3b=0.82; large tight stays fast!)
        cap_3b = 0.78 if is_large_tight else (0.82 if ctx.n <= 400 else 0.80)
        ig_3b = 10 if is_large_tight else 16
        if not ctx.is_exact and not is_normal_budget and tracker.remaining > 40 and tg.has_budget(wave_b_cap):
            wb_frac = 0.25 if ctx.n <= 400 else 0.22
            wb_pad = 10 if ctx.n <= 400 else 12
            wave_b_max_fe = max(0, min(tracker.cp25 - wb_pad - tracker.used, int(wb_frac * ctx.budget) - n_wave_a))
            n_wave_b = diff_id.run_wave(
                tracker, tg, mips_hat, Bt_a, mips_noisy, max_fe=wave_b_max_fe, cap_frac=wave_b_cap, anchor_sol=anchor_sol
            )
            if (n_wave_b > 0 or (ctx.has_dl and ctx.wS > 0.0)) and tg.has_budget(cap_3b):
                cs_b = 0.996 if diff_id.probed_count >= int(0.45 * ctx.n) else 0.992
                Bt_b, muC_b, muD_b = solve_waterfilling_lp(ctx, diff_id.L_twin, mips_hat, cost_safety=cs_b)
                model_b = TwinModel(ctx, diff_id.L_twin, mips_hat, Bt_b, muC_b, muD_b)
                tracker.sync_twin_metrics(model_b)
                pure_b, pareto_b, best_state = run_phase3_twin_opt(
                    ctx,
                    model_b,
                    tg,
                    cap_frac=cap_3b,
                    wave_id=2,
                    max_ig_rounds=ig_3b,
                    prev_best=best_state,
                    full_k_sweep=True,
                    probed_mask=diff_id.probed,
                    sd_log=diff_id.sd_log,
                )
                model_cur = model_b
                if pure_b and tracker.remaining > 0:
                    take_pb = pure_b[: min(10, tracker.remaining)]
                    tracker.eval_batch(
                        [(a, p) for a, p, _, _ in take_pb],
                        [(ft, vt) for _, _, ft, vt in take_pb],
                        allow_k_tiebreak=False,
                        is_det=True,
                    )
                if pareto_b and tracker.remaining > 0:
                    take_kb = pareto_b[: min(20, tracker.remaining)]
                    tracker.eval_batch(
                        [(a, p) for a, p, _, _ in take_kb],
                        [(ft, vt) for _, _, ft, vt in take_kb],
                        allow_k_tiebreak=False,
                        is_det=True,
                    )

        # ------------------------------------------------------------------
        # PHASE 4: Residual Check + Batched Quantization-Clearing Direct Polish
        # ------------------------------------------------------------------
        if tracker.remaining > 0 and tg.has_budget(0.95):
            model_cur = run_phase4_direct_polish(
                ctx, tracker, tg, diff_id, mips_hat, mips_noisy, model_cur, best_state, rng
            )

    except BudgetExhausted:
        pass
    except Exception as exc:
        print(f"[DeconvID-WF] unexpected error (returning best): {exc!r}", file=sys.stderr)

    # Merge soka_sdk evaluate.best into tracker archive in case BudgetExhausted interrupted an eval_batch
    if getattr(evaluate, "best", None) is not None and evaluate.best_fitness < tracker.best_f_obs - 1e-12:
        a_sdk, p_sdk = evaluate.best
        a_s = [int(x) for x in a_sdk]
        p_s = canonicalize_prio(a_s, p_sdk, ctx.m) if p_sdk is not None else [0.0] * ctx.n
        k_s = sol_key(a_s, p_s)
        tracker._maybe_update_best(a_s, p_s, float(evaluate.best_fitness), math.inf, math.inf, False, k=k_s, is_det=False)

    # Final Oracle-verified Pareto (0.60*Q + 0.15*K) selector (keeps E at pure min-F & S at 100.0!)
    if "model_cur" in locals() and tracker.best_assign is not None:
        pm_f = diff_id.probed if "diff_id" in locals() else None
        sd_f = diff_id.sd_log if "diff_id" in locals() else None
        best_a, best_p, best_f_rep, best_ft_rep, best_vt_rep = tracker.select_final_pareto(
            model_cur, alpha_k=0.30, max_df=0.0065, probed_mask=pm_f, sd_log=sd_f
        )
    elif getattr(evaluate, "best", None) is not None:
        a_sdk, p_sdk = evaluate.best
        best_a = list(a_sdk)
        best_p = canonicalize_prio(best_a, p_sdk, ctx.m) if p_sdk is not None else None
        best_f_rep = evaluate.best_fitness
        best_ft_rep = tracker.best_f_twin
        best_vt_rep = tracker.best_v_twin
    else:
        best_a, best_p = tracker.best_assign, tracker.best_prio
        best_f_rep = tracker.best_f_obs
        best_ft_rep = tracker.best_f_twin
        best_vt_rep = tracker.best_v_twin

    print(
        f"[DeconvID-WF] FE={tracker.used}/{ctx.budget} cpu={tg.cpu_used():.2f}s/{ctx.cpu_limit_s:.0f}s "
        f"wall={tg.wall_used():.2f}s F_obs={best_f_rep:.4f} F_twin={best_ft_rep:.4f} "
        f"V_twin={best_vt_rep:.4f}",
        file=sys.stderr,
    )
    return best_a, best_p


if __name__ == "__main__":
    run(solve)
