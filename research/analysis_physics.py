"""Deep scientific analysis of SOKA Hybrid Task Scheduling 2026 physics.

Investigates:
  A. Empirical-Bayes deconvolution of est_length -> E[true_length | est_length]
     using ONLY est_length and calibration.json's conditional_table (no family hardcoding).
  B. Zero-FE Optimization Bound (before spending 1 FE):
     Compare raw est_length vs Bayesian-debiased L_hat vs posterior-risk-aware L_hat
     vs clairvoyant true_length on all 6 public instances (exact true-oracle F, Q, K, breakdown).
  C. Quantization & Sensitivity Analysis of round_sig(F, 4) across move operators.
  D. Online Calibration / System-ID Signal Strength:
     Error attribution (global scale, top-K heavy tasks, SLA-crossing tasks, hidden VM MIPS +-15%)
     and active/online recovery accuracy within 10-15% of FE budget.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "soka-kit" / "soka-kit"
sys.path.insert(0, str(KIT))

from soka.instance import Instance
from soka.oracle import LATE_TOLERANCE_S, Oracle, round_sig
from soka.scoring import compliance, quality, violation_measure
from soka.vmconfig import perturb_mips


# ==============================================================================
# PART A: Empirical-Bayes Deconvolution Model (Universal, Zero Family Hardcoding)
# ==============================================================================

class ConditionalErrorModel:
    """Smooth conditional density K(log(est/true) | rank_bin) built from calibration.json."""

    def __init__(self, cal_path: Path = KIT / "calibration.json", n_delta: int = 401):
        cal = json.loads(cal_path.read_text())
        self.ct = np.array(cal["estimate_error"]["conditional_table"]["values"], dtype=float)  # (20, 51)
        self.n_bins, self.n_q = self.ct.shape
        self.log_ct = np.log(self.ct)  # log(r) = log(est/true)
        self.e_inv_r = np.mean(1.0 / self.ct, axis=1)  # E[1/r | bin]
        self.e_log_r = np.mean(self.log_ct, axis=1)
        self.sd_log_r = np.std(self.log_ct, axis=1)

        # Build fast lookup table for K(delta | bin) on fine delta grid
        self.d_min = -0.80
        self.d_max = 1.85
        self.n_delta = n_delta
        self.d_grid = np.linspace(self.d_min, self.d_max, n_delta)
        self.d_step = (self.d_max - self.d_min) / (n_delta - 1)

        # KDE over the 51 quantiles per bin (smooth, strictly positive, handles ties cleanly)
        self.pdf_table = np.zeros((self.n_bins, n_delta), dtype=float)
        for b in range(self.n_bins):
            z = self.log_ct[b]  # (51,)
            # Adaptive bandwidth: preserves sharp support of top bins & smoothness of noisy bottom bins
            h = max(0.018, 0.30 * float(np.std(z)))
            diff = (self.d_grid[:, None] - z[None, :]) / h
            dens = np.mean(np.exp(-0.5 * diff * diff) / (math.sqrt(2.0 * math.pi) * h), axis=1)
            # Tiny floor for out-of-window robustness (e.g. real SDSC windows)
            dens = dens + 1e-6 * np.exp(-0.5 * ((self.d_grid - z.mean()) / 0.65) ** 2)
            # Normalize integral
            dens /= np.trapezoid(dens, self.d_grid)
            self.pdf_table[b] = dens

    def _eval_kernel(self, delta: np.ndarray, bin_pos: np.ndarray) -> np.ndarray:
        """Evaluate K(delta[i,k] | bin_pos[k]) via bilinear interpolation on (bin, delta).

        delta: (n, G), bin_pos: (G,) in [0, n_bins-1].
        """
        n, G = delta.shape
        # Delta index interpolation
        pos_d = (delta - self.d_min) / self.d_step
        pos_d = np.clip(pos_d, 0.0, self.n_delta - 1.000001)
        id0 = pos_d.astype(np.int64)
        fd = pos_d - id0

        # Bin interpolation
        bp = np.clip(bin_pos, 0.0, self.n_bins - 1.000001)
        ib0 = bp.astype(np.int64)  # (G,)
        fb = (bp - ib0)[None, :]  # (1, G)
        ib0_2d = ib0[None, :]

        v00 = self.pdf_table[ib0_2d, id0]
        v01 = self.pdf_table[ib0_2d, id0 + 1]
        v10 = self.pdf_table[ib0_2d + 1, id0]
        v11 = self.pdf_table[ib0_2d + 1, id0 + 1]
        v0 = v00 * (1.0 - fd) + v01 * fd
        v1 = v10 * (1.0 - fd) + v11 * fd
        return v0 * (1.0 - fb) + v1 * fb

    def naive_rank_deconv(self, est_length: np.ndarray) -> np.ndarray:
        """Baseline 1: bin by observed rank of est_length, multiply by E[1/r | bin]."""
        n = len(est_length)
        order = np.argsort(est_length, kind="mergesort")
        ranks = np.empty(n)
        ranks[order] = (np.arange(n) + 0.5) / n
        bins = np.clip((ranks * self.n_bins).astype(int), 0, self.n_bins - 1)
        return est_length * self.e_inv_r[bins]

    def iterated_rank_deconv(self, est_length: np.ndarray, iters: int = 8) -> np.ndarray:
        """Baseline 2: fixed-point iteration on rank(L_hat) -> E[1/r | bin]."""
        L_hat = est_length.astype(float).copy()
        n = len(L_hat)
        for _ in range(iters):
            order = np.argsort(L_hat, kind="mergesort")
            ranks = np.empty(n)
            ranks[order] = (np.arange(n) + 0.5) / n
            bins = np.clip((ranks * self.n_bins).astype(int), 0, self.n_bins - 1)
            L_new = est_length * self.e_inv_r[bins]
            L_hat = 0.5 * L_hat + 0.5 * L_new
        return L_hat

    def eb_deconvolve(
        self,
        est_length: np.ndarray,
        n_grid: int = 160,
        n_iter: int = 30,
        smooth_w: float = 0.15,
    ) -> dict[str, np.ndarray]:
        """Nonparametric Empirical-Bayes EM Deconvolution (universal, no family assumptions).

        Solves p_est(y) = sum_k w_k K(y - x_k | F_w(x_k)) via damped EM,
        returning posterior mean E[L|y], geometric mean exp(E[log L|y]),
        posterior log-std sigma_i, and full posterior matrix P (n, G) on grid x_grid.
        """
        y = np.log(est_length.astype(float))
        n = len(y)
        x_lo = float(y.min()) - 1.50  # account for max r ~ 4.2 -> log(4.2)=1.44
        x_hi = float(y.max()) + 0.55  # account for min r ~ 0.61 -> -log(0.61)=0.49
        x_grid = np.linspace(x_lo, x_hi, n_grid)
        exp_x = np.exp(x_grid)
        delta = y[:, None] - x_grid[None, :]  # (n, G)

        # Initialize prior w from smooth histogram of y shifted slightly
        w, _ = np.histogram(y, bins=n_grid, range=(x_lo, x_hi))
        w = w.astype(float) + 0.25
        w /= w.sum()

        # 3-point smoothing kernel for regularization
        k_sm = np.array([0.5 * smooth_w, 1.0 - smooth_w, 0.5 * smooth_w])

        for it in range(n_iter):
            # Induced CDF midpoint rank u_k in (0, 1) -> continuous bin index in [0, 19]
            cdf = np.cumsum(w) - 0.5 * w
            bin_pos = np.clip(cdf * self.n_bins - 0.5, 0.0, self.n_bins - 1.0)
            K = self._eval_kernel(delta, bin_pos)  # (n, G)
            post = K * w[None, :]
            row_sum = post.sum(axis=1, keepdims=True)
            post /= np.maximum(row_sum, 1e-300)
            w_new = post.mean(axis=0)
            if smooth_w > 0 and it < n_iter - 3:
                w_pad = np.pad(w_new, 1, mode="edge")
                w_new = k_sm[0] * w_pad[:-2] + k_sm[1] * w_pad[1:-1] + k_sm[2] * w_pad[2:]
            w_new = np.maximum(w_new, 1e-12)
            w_new /= w_new.sum()
            # Damped update for stability since bin_pos depends on w
            damp = 0.55 if it < 15 else 0.35
            w = (1.0 - damp) * w + damp * w_new

        # Final posterior pass
        cdf = np.cumsum(w) - 0.5 * w
        bin_pos = np.clip(cdf * self.n_bins - 0.5, 0.0, self.n_bins - 1.0)
        K = self._eval_kernel(delta, bin_pos)
        post = K * w[None, :]
        post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-300)

        mu_log = post @ x_grid
        var_log = np.maximum(0.0, (post @ (x_grid * x_grid)) - mu_log * mu_log)
        sd_log = np.sqrt(var_log)
        L_mean = post @ exp_x
        L_geo = np.exp(mu_log)
        # Posterior 75th percentile (risk-averse upper quantile)
        post_cdf = np.cumsum(post, axis=1)
        idx75 = np.clip(np.argmax(post_cdf >= 0.75, axis=1), 0, n_grid - 1)
        L_q75 = exp_x[idx75]

        return {
            "L_mean": L_mean,
            "L_geo": L_geo,
            "L_q75": L_q75,
            "mu_log": mu_log,
            "sd_log": sd_log,
            "x_grid": x_grid,
            "post": post,
            "w": w,
        }


# ==============================================================================
# Fast Vectorized Surrogate & Zero-FE Optimizer (for Part B & Part C & Part D)
# ==============================================================================

class FastSurrogate:
    """Fast NumPy surrogate matching Oracle.evaluate exactly, with custom L and mips."""

    def __init__(self, inst: Instance, L: np.ndarray | None = None, mips: np.ndarray | None = None):
        self.inst = inst
        self.n, self.m = inst.n, inst.m
        self.ids = np.arange(self.n)
        self.L = (inst.est_length if L is None else L).astype(float).copy()
        self.mips = (inst.mips_nominal if mips is None else mips).astype(float).copy()
        self.pes = inst.pes.astype(np.int64)
        self.rate = inst.rate.astype(float)
        self.elig = inst.eligible()
        self.elig_list = [np.flatnonzero(self.elig[i]) for i in range(self.n)]
        w = inst.weights
        self.wM = float(w["makespan"])
        self.wC = float(w["cost"])
        self.wI = float(w["imbalance"])
        self.wS = float(w.get("sla", 0.0)) if inst.deadline is not None else 0.0
        self.wR = float(w.get("response", 0.0))
        self.lam = float(w.get("lambda", 3.0))
        self.Mn = float(inst.bounds["makespan_norm"])
        self.Cn = float(inst.bounds["cost_norm"])
        self.D = inst.constraints.get("deadline_s")
        self.Cmax = inst.constraints.get("cost_max")
        self.dl = None if inst.deadline is None else inst.deadline.astype(float)
        self.multi_vms = [int(j) for j in np.flatnonzero(self.pes > 1)]

    def eval_vm(self, j: int, tasks: list[int], et: np.ndarray) -> tuple[float, float, float, int, float]:
        """Compute (C_j, busy_j, tard_sum_j, late_cnt_j, finish_sum_j) for a single VM j.
        Assumes `tasks` is already sorted in execution order (prio asc, id asc)."""
        if not tasks:
            return 0.0, 0.0, 0.0, 0, 0.0
        k = int(self.pes[j])
        dl = self.dl
        tard_sum = 0.0
        late_cnt = 0
        fin_sum = 0.0
        if k == 1:
            t = 0.0
            for i in tasks:
                t += float(et[i])
                fin_sum += t
                if dl is not None:
                    lat = t - float(dl[i])
                    if lat > 0.0:
                        tard_sum += lat
                        if lat > LATE_TOLERANCE_S:
                            late_cnt += 1
            return t, t, tard_sum, late_cnt, fin_sum
        else:
            f = [0.0] * k
            busy = 0.0
            for i in tasks:
                e = float(et[i])
                busy += e
                # find min PE (k=2 usually)
                x = 0 if f[0] <= f[1] else 1
                if k > 2:
                    x = f.index(min(f))
                f[x] += e
                fin = f[x]
                fin_sum += fin
                if dl is not None:
                    lat = fin - float(dl[i])
                    if lat > 0.0:
                        tard_sum += lat
                        if lat > LATE_TOLERANCE_S:
                            late_cnt += 1
            return max(f), busy / k, tard_sum, late_cnt, fin_sum

    def evaluate(self, assign: np.ndarray, prio: np.ndarray | None = None) -> float:
        et = self.L / self.mips[assign]
        order = np.lexsort((self.ids, self.ids if prio is None else prio, assign))
        a_s, et_s = assign[order], et[order]
        new_seg = np.empty(self.n, dtype=bool)
        new_seg[0] = True
        new_seg[1:] = a_s[1:] != a_s[:-1]
        cs = np.cumsum(et_s)
        starts = np.flatnonzero(new_seg)
        seg = np.cumsum(new_seg) - 1
        fin_s = cs - (cs[starts] - et_s[starts])[seg]
        if self.multi_vms:
            seg_vm = a_s[starts]
            ends = np.r_[starts[1:], self.n]
            for s0, s1, j in zip(starts.tolist(), ends.tolist(), seg_vm.tolist()):
                k = int(self.pes[j])
                if k == 1:
                    continue
                f = [0.0] * k
                for pos in range(s0, s1):
                    x = 0 if (k == 2 and f[0] <= f[1]) else (1 if k == 2 else f.index(min(f)))
                    f[x] += et_s[pos]
                    fin_s[pos] = f[x]
        fin = np.empty(self.n)
        fin[order] = fin_s
        C = np.zeros(self.m)
        np.maximum.at(C, assign, fin)
        M = float(C.max())
        cost = float(np.sum(et * self.rate[assign]))
        B = np.bincount(assign, weights=et, minlength=self.m) / self.pes
        meanB = float(B.mean())
        DI = float((B.max() - B.min()) / meanB) if meanB > 0 else 0.0
        F = self.wM * M / self.Mn + self.wC * cost / self.Cn + self.wI * DI
        if self.wR > 0:
            F += self.wR * float(fin.mean()) / self.Mn
        if self.dl is not None and self.wS > 0:
            lat = fin - self.dl
            tard = np.maximum(0.0, lat)
            late = lat > LATE_TOLERANCE_S
            F += self.wS * (float(tard.mean()) / self.Mn + float(late.mean()))
        pen = 0.0
        if self.D:
            pen += max(0.0, M - self.D) / self.D
        if self.Cmax:
            pen += max(0.0, cost - self.Cmax) / self.Cmax
        return float(F + self.lam * pen)


def zero_fe_optimize(
    inst: Instance,
    L_model: np.ndarray,
    mips_model: np.ndarray | None = None,
    L_sla_margin: np.ndarray | None = None,
    max_ls_passes: int = 12,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast incremental local-search optimizer running purely offline (0 FE) on L_model.

    Key physics-informed design:
      1. Analytic target busy-time B_target[j] = W_hat / sum(pes * mips) (equal B minimizes
         0.35*M/Mn + 0.25*C/Cn + 0.10*DI under default weights without active cost_max).
      2. Multi-start constructive seeding (LPT load-balanced + EDD-balanced + slack-LPT)
         picking the best surrogate seed (escapes the max/min plateau trap completely!).
      3. Incremental 1-task relocate + 2-task cross-VM swap with tiny L2 variance tie-breaker
         so tied bottleneck VMs still provide a smooth gradient.
      4. Per-VM Moore-Hodgson SLA queue ordering + 2-PE makespan balancing.
    """
    surr = FastSurrogate(inst, L=L_model, mips=mips_model)
    n, m = surr.n, surr.m
    L = surr.L
    L_dl = L if L_sla_margin is None else L_sla_margin.astype(float)
    mips = surr.mips
    pes = surr.pes
    rate = surr.rate
    dl = surr.dl

    et_mat = L[:, None] / mips[None, :]
    et_dl_mat = L_dl[:, None] / mips[None, :]
    cost_mat = et_mat * rate[None, :]
    target_B = float(L.sum()) / float(np.sum(pes * mips))

    def calc_vm(j: int, tlist: list[int]) -> tuple[float, float, float, int, float]:
        if not tlist:
            return 0.0, 0.0, 0.0, 0, 0.0
        k = int(pes[j])
        tard_s = 0.0
        late_c = 0
        fin_s = 0.0
        if k == 1:
            t = 0.0
            t_dl = 0.0
            for i in tlist:
                t += float(et_mat[i, j])
                t_dl += float(et_dl_mat[i, j])
                fin_s += t
                if dl is not None:
                    lat = t_dl - float(dl[i])
                    if lat > 0.0:
                        tard_s += lat
                        if lat > LATE_TOLERANCE_S:
                            late_c += 1
            return t, t, tard_s, late_c, fin_s
        f = [0.0] * k
        f_dl = [0.0] * k
        busy = 0.0
        for i in tlist:
            e = float(et_mat[i, j])
            e_dl = float(et_dl_mat[i, j])
            busy += e
            x = 0 if f[0] <= f[1] else 1
            f[x] += e
            f_dl[x] += e_dl
            fin_s += f[x]
            if dl is not None:
                lat = f_dl[x] - float(dl[i])
                if lat > 0.0:
                    tard_s += lat
                    if lat > LATE_TOLERANCE_S:
                        late_c += 1
        return max(f), busy / k, tard_s, late_c, fin_s

    def total_F(C_arr, B_arr, tard_tot, late_tot, fin_tot, cost_tot, l2_w: float = 0.0) -> float:
        M = float(C_arr.max())
        meanB = float(B_arr.mean())
        DI = float((B_arr.max() - B_arr.min()) / meanB) if meanB > 0 else 0.0
        F = surr.wM * M / surr.Mn + surr.wC * cost_tot / surr.Cn + surr.wI * DI
        if surr.wR > 0:
            F += surr.wR * (fin_tot / n) / surr.Mn
        if dl is not None and surr.wS > 0:
            F += surr.wS * ((tard_tot / n) / surr.Mn + late_tot / n)
        pen = 0.0
        if surr.D and M > surr.D:
            pen += (M - surr.D) / surr.D
        if surr.Cmax and cost_tot > surr.Cmax:
            pen += (cost_tot - surr.Cmax) / surr.Cmax
        if l2_w > 0.0 and meanB > 0.0:
            # Smooth tie-breaker on C_arr and B_arr variance to escape max/min plateaus
            F += l2_w * (float(np.mean((B_arr / meanB - 1.0) ** 2)) + float(np.mean((C_arr / max(M, 1e-9) - 1.0) ** 2)))
        return F + surr.lam * pen

    # Step 1: Multi-start constructive seeds matching equal-B physics + deadline awareness
    prio_base = dl.copy() if dl is not None else (L.copy() if surr.wR > 0 else -L.copy())

    def build_seed(mode: str) -> tuple[np.ndarray, float]:
        pe_free = [[0.0] * int(pes[j]) for j in range(m)]
        vm_b = np.zeros(m)
        a = np.zeros(n, dtype=np.int64)
        if mode == "lpt_mct":
            order = sorted(range(n), key=lambda i: (-float(L[i]), float(dl[i]) if dl is not None else i))
        elif mode == "edd_mct":
            order = sorted(range(n), key=lambda i: (float(dl[i]) if dl is not None else i, -float(L[i])))
        elif mode == "ram_lpt":
            order = sorted(range(n), key=lambda i: (-int(inst.ram_req[i]), -float(L[i])))
        else:  # slack_lpt: urgent small-slack or huge tasks first
            order = sorted(
                range(n),
                key=lambda i: (float(dl[i]) - float(L_dl[i]) / float(mips.max())) if dl is not None else -float(L[i]),
            )
        for i in order:
            el = surr.elig_list[i]
            best_j, best_sc = int(el[0]), math.inf
            di = float(dl[i]) if dl is not None else math.inf
            for j in el.tolist():
                e = float(et_mat[i, j])
                e_dl = float(et_dl_mat[i, j])
                mp = min(pe_free[j])
                fin = mp + e
                new_b = (vm_b[j] + e) / float(pes[j])
                if mode in ("lpt_mct", "ram_lpt"):
                    # Pure load-balancing MCT with soft SLA penalty
                    sc = fin / surr.Mn + 0.15 * new_b / max(target_B, 1e-9)
                    if dl is not None and surr.wS > 0:
                        lat = (mp + e_dl) - di
                        if lat > 0.0:
                            sc += 0.5 * (lat / surr.Mn) + (0.04 if lat > LATE_TOLERANCE_S else 0.0)
                else:
                    sc = fin / surr.Mn + 0.10 * new_b / max(target_B, 1e-9)
                    if dl is not None and surr.wS > 0:
                        lat = (mp + e_dl) - di
                        if lat > 0.0:
                            sc += 1.2 * (lat / surr.Mn) + (0.15 if lat > LATE_TOLERANCE_S else 0.0)
                if sc < best_sc:
                    best_sc, best_j = sc, j
            a[i] = best_j
            k = pe_free[best_j].index(min(pe_free[best_j]))
            pe_free[best_j][k] += float(et_mat[i, best_j])
            vm_b[best_j] += float(et_mat[i, best_j])
        # Evaluate seed exact surrogate F
        v_t: list[list[int]] = [[] for _ in range(m)]
        for i in range(n):
            v_t[int(a[i])].append(i)
        vC, vB = np.zeros(m), np.zeros(m)
        td, lt, fn, cs = 0.0, 0, 0.0, 0.0
        for j in range(m):
            v_t[j].sort(key=lambda i: (float(prio_base[i]), i))
            vC[j], vB[j], tdj, ltj, fnj = calc_vm(j, v_t[j])
            td += tdj; lt += ltj; fn += fnj
            cs += sum(float(cost_mat[i, j]) for i in v_t[j])
        return a, total_F(vC, vB, td, lt, fn, cs)

    best_seed_a, best_seed_f = None, math.inf
    for mode in ("lpt_mct", "edd_mct", "ram_lpt", "slack_lpt"):
        a_s, f_s = build_seed(mode)
        if f_s < best_seed_f:
            best_seed_f, best_seed_a = f_s, a_s

    assign = best_seed_a.copy()
    prio = prio_base.copy()
    vm_tasks: list[list[int]] = [[] for _ in range(m)]
    for i in range(n):
        vm_tasks[int(assign[i])].append(i)
    for j in range(m):
        vm_tasks[j].sort(key=lambda i: (float(prio[i]), i))

    vm_C = np.zeros(m)
    vm_B = np.zeros(m)
    vm_tard = np.zeros(m)
    vm_late = np.zeros(m, dtype=np.int64)
    vm_fins = np.zeros(m)
    total_cost = 0.0
    for j in range(m):
        vm_C[j], vm_B[j], vm_tard[j], vm_late[j], vm_fins[j] = calc_vm(j, vm_tasks[j])
        total_cost += sum(float(cost_mat[i, j]) for i in vm_tasks[j])

    tard_tot = float(vm_tard.sum())
    late_tot = int(vm_late.sum())
    fin_tot = float(vm_fins.sum())

    # Step 2: Incremental relocate + cross-VM 2-swap + Moore-Hodgson with L2 smoothing decay
    rng = np.random.default_rng(seed)
    for it in range(max_ls_passes):
        # Smooth L2 tie-breaker early, exact objective in final 3 passes
        l2_w = 0.015 * (0.65 ** it) if it < max_ls_passes - 3 else 0.0
        cur_F = total_F(vm_C, vm_B, tard_tot, late_tot, fin_tot, total_cost, l2_w=l2_w)
        improved = False

        # 2a. 1-task relocate pass (heavy tasks first on even passes, random on odd)
        order = np.argsort(-L) if (it % 2 == 0) else rng.permutation(n)
        for i in order.tolist():
            j_old = int(assign[i])
            elig_j = surr.elig_list[i]
            if len(elig_j) <= 1:
                continue
            new_old_list = [x for x in vm_tasks[j_old] if x != i]
            c_old_n, b_old_n, td_old_n, lt_old_n, fn_old_n = calc_vm(j_old, new_old_list)

            best_j = j_old
            best_F = cur_F - 1e-11
            best_state = None
            pi = float(prio[i])
            if len(elig_j) > 22:
                # Smart candidate VMs: 8 lightest-B, 8 lightest-C, 6 cheapest/fastest
                c_b = elig_j[np.argsort(vm_B[elig_j])[:8]]
                c_c = elig_j[np.argsort(vm_C[elig_j])[:8]]
                c_f = elig_j[np.argsort(-mips[elig_j])[:6]]
                cand_vms = np.unique(np.concatenate([c_b, c_c, c_f]))
            else:
                cand_vms = elig_j
            for j_new in cand_vms.tolist():
                if j_new == j_old:
                    continue
                dst = vm_tasks[j_new]
                ins = 0
                while ins < len(dst) and (float(prio[dst[ins]]), dst[ins]) < (pi, i):
                    ins += 1
                new_dst = dst[:ins] + [i] + dst[ins:]
                c_new_n, b_new_n, td_new_n, lt_new_n, fn_new_n = calc_vm(j_new, new_dst)

                oc1, oc2, ob1, ob2 = vm_C[j_old], vm_C[j_new], vm_B[j_old], vm_B[j_new]
                vm_C[j_old], vm_C[j_new] = c_old_n, c_new_n
                vm_B[j_old], vm_B[j_new] = b_old_n, b_new_n
                cand_tard = tard_tot - vm_tard[j_old] - vm_tard[j_new] + td_old_n + td_new_n
                cand_late = late_tot - vm_late[j_old] - vm_late[j_new] + lt_old_n + lt_new_n
                cand_fin = fin_tot - vm_fins[j_old] - vm_fins[j_new] + fn_old_n + fn_new_n
                cand_cost = total_cost - float(cost_mat[i, j_old]) + float(cost_mat[i, j_new])
                cand_F = total_F(vm_C, vm_B, cand_tard, cand_late, cand_fin, cand_cost, l2_w=l2_w)
                vm_C[j_old], vm_C[j_new] = oc1, oc2
                vm_B[j_old], vm_B[j_new] = ob1, ob2

                if cand_F < best_F:
                    best_F = cand_F
                    best_j = j_new
                    best_state = (new_old_list, new_dst, c_old_n, b_old_n, td_old_n, lt_old_n, fn_old_n,
                                  c_new_n, b_new_n, td_new_n, lt_new_n, fn_new_n, cand_tard, cand_late, cand_fin, cand_cost)

            if best_state is not None:
                (new_old_list, new_dst, c_old_n, b_old_n, td_old_n, lt_old_n, fn_old_n,
                 c_new_n, b_new_n, td_new_n, lt_new_n, fn_new_n, cand_tard, cand_late, cand_fin, cand_cost) = best_state
                vm_tasks[j_old] = new_old_list
                vm_tasks[best_j] = new_dst
                assign[i] = best_j
                vm_C[j_old], vm_C[best_j] = c_old_n, c_new_n
                vm_B[j_old], vm_B[best_j] = b_old_n, b_new_n
                vm_tard[j_old], vm_tard[best_j] = td_old_n, td_new_n
                vm_late[j_old], vm_late[best_j] = lt_old_n, lt_new_n
                vm_fins[j_old], vm_fins[best_j] = fn_old_n, fn_new_n
                tard_tot, late_tot, fin_tot, total_cost = cand_tard, cand_late, cand_fin, cand_cost
                cur_F = best_F
                improved = True

        # 2b. Bottleneck-to-Lightest 2-task swap (crucial when single-task moves fail on tight VMs!)
        hot_vms = np.argsort(-vm_C)[: min(4, max(2, m // 10))].tolist()
        cold_vms = np.argsort(vm_B)[: min(4, max(2, m // 10))].tolist()
        for j1 in hot_vms:
            for j2 in cold_vms:
                if j1 == j2 or not vm_tasks[j1] or not vm_tasks[j2]:
                    continue
                t1_cands = vm_tasks[j1][-min(4, len(vm_tasks[j1])):]
                t2_cands = vm_tasks[j2][:min(4, len(vm_tasks[j2]))]
                best_sw = None
                best_sw_F = cur_F - 1e-11
                for u in t1_cands:
                    if not surr.elig[u, j2]:
                        continue
                    for v in t2_cands:
                        if not surr.elig[v, j1]:
                            continue
                        l1 = [x for x in vm_tasks[j1] if x != u] + [v]
                        l1.sort(key=lambda x: (float(prio[x]), x))
                        l2 = [x for x in vm_tasks[j2] if x != v] + [u]
                        l2.sort(key=lambda x: (float(prio[x]), x))
                        c1, b1, td1, lt1, fn1 = calc_vm(j1, l1)
                        c2, b2, td2, lt2, fn2 = calc_vm(j2, l2)
                        oc1, oc2, ob1, ob2 = vm_C[j1], vm_C[j2], vm_B[j1], vm_B[j2]
                        vm_C[j1], vm_C[j2], vm_B[j1], vm_B[j2] = c1, c2, b1, b2
                        ctd = tard_tot - vm_tard[j1] - vm_tard[j2] + td1 + td2
                        clt = late_tot - vm_late[j1] - vm_late[j2] + lt1 + lt2
                        cfn = fin_tot - vm_fins[j1] - vm_fins[j2] + fn1 + fn2
                        cc = total_cost - float(cost_mat[u, j1]) - float(cost_mat[v, j2]) + float(cost_mat[u, j2]) + float(cost_mat[v, j1])
                        cF = total_F(vm_C, vm_B, ctd, clt, cfn, cc, l2_w=l2_w)
                        vm_C[j1], vm_C[j2], vm_B[j1], vm_B[j2] = oc1, oc2, ob1, ob2
                        if cF < best_sw_F:
                            best_sw_F = cF
                            best_sw = (u, v, l1, l2, c1, b1, td1, lt1, fn1, c2, b2, td2, lt2, fn2, ctd, clt, cfn, cc)
                if best_sw is not None:
                    (u, v, l1, l2, c1, b1, td1, lt1, fn1, c2, b2, td2, lt2, fn2, ctd, clt, cfn, cc) = best_sw
                    vm_tasks[j1], vm_tasks[j2] = l1, l2
                    assign[u], assign[v] = j2, j1
                    vm_C[j1], vm_C[j2] = c1, c2
                    vm_B[j1], vm_B[j2] = b1, b2
                    vm_tard[j1], vm_tard[j2] = td1, td2
                    vm_late[j1], vm_late[j2] = lt1, lt2
                    vm_fins[j1], vm_fins[j2] = fn1, fn2
                    tard_tot, late_tot, fin_tot, total_cost = ctd, clt, cfn, cc
                    cur_F = best_sw_F
                    improved = True

        # 2c. Per-VM priority optimization (Moore-Hodgson push-to-back + 2-PE balance)
        if dl is not None and surr.wS > 0:
            for j in range(m):
                tlist = vm_tasks[j]
                if len(tlist) <= 1:
                    continue
                if vm_late[j] > 0:
                    best_tl = None
                    best_vm_F = cur_F - 1e-11
                    for pos in range(len(tlist) - 1):
                        cand_tl = tlist[:pos] + tlist[pos + 1:] + [tlist[pos]]
                        c_n, b_n, td_n, lt_n, fn_n = calc_vm(j, cand_tl)
                        old_c = vm_C[j]
                        vm_C[j] = c_n
                        cand_F = total_F(
                            vm_C, vm_B,
                            tard_tot - vm_tard[j] + td_n,
                            late_tot - vm_late[j] + lt_n,
                            fin_tot - vm_fins[j] + fn_n,
                            total_cost, l2_w=l2_w,
                        )
                        vm_C[j] = old_c
                        if cand_F < best_vm_F:
                            best_vm_F = cand_F
                            best_tl = (cand_tl, c_n, b_n, td_n, lt_n, fn_n)
                    if best_tl is not None:
                        cand_tl, c_n, b_n, td_n, lt_n, fn_n = best_tl
                        vm_tasks[j] = cand_tl
                        tard_tot += td_n - vm_tard[j]
                        late_tot += lt_n - vm_late[j]
                        fin_tot += fn_n - vm_fins[j]
                        vm_C[j], vm_B[j], vm_tard[j], vm_late[j], vm_fins[j] = c_n, b_n, td_n, lt_n, fn_n
                        cur_F = best_vm_F
                        improved = True
                elif pes[j] > 1 and vm_C[j] > vm_B[j] * 1.005:
                    best_tl = None
                    best_vm_F = cur_F - 1e-11
                    for pos in range(max(0, len(tlist) - 8), len(tlist)):
                        for pos2 in range(pos + 1, len(tlist)):
                            cand_tl = list(tlist)
                            cand_tl[pos], cand_tl[pos2] = cand_tl[pos2], cand_tl[pos]
                            c_n, b_n, td_n, lt_n, fn_n = calc_vm(j, cand_tl)
                            old_c = vm_C[j]
                            vm_C[j] = c_n
                            cand_F = total_F(
                                vm_C, vm_B,
                                tard_tot - vm_tard[j] + td_n,
                                late_tot - vm_late[j] + lt_n,
                                fin_tot - vm_fins[j] + fn_n,
                                total_cost, l2_w=l2_w,
                            )
                            vm_C[j] = old_c
                            if cand_F < best_vm_F:
                                best_vm_F = cand_F
                                best_tl = (cand_tl, c_n, b_n, td_n, lt_n, fn_n)
                    if best_tl is not None:
                        cand_tl, c_n, b_n, td_n, lt_n, fn_n = best_tl
                        vm_tasks[j] = cand_tl
                        tard_tot += td_n - vm_tard[j]
                        late_tot += lt_n - vm_late[j]
                        fin_tot += fn_n - vm_fins[j]
                        vm_C[j], vm_B[j], vm_tard[j], vm_late[j], vm_fins[j] = c_n, b_n, td_n, lt_n, fn_n
                        cur_F = best_vm_F
                        improved = True

        if not improved and l2_w == 0.0:
            break

    prio_out = np.zeros(n, dtype=float)
    for j in range(m):
        for r_idx, tid in enumerate(vm_tasks[j]):
            prio_out[tid] = float(r_idx)
    return assign, prio_out


# ==============================================================================
# Main Experiments: Parts A, B, C, D
# ==============================================================================

def load_public_instances() -> list[tuple[Instance, dict]]:
    out = []
    for p in sorted((KIT / "instances").glob("P-*.json")):
        if p.name.endswith(".oracle.json"):
            continue
        raw = json.loads(p.read_text())
        inst = Instance.load(p)
        out.append((inst, raw))
    return out


def run_part_a(instances: list[tuple[Instance, dict]], model: ConditionalErrorModel) -> dict[str, dict]:
    print("=" * 96)
    print("PART A: EMPIRICAL-BAYES DECONVOLUTION OF est_length -> E[true_length | est_length]")
    print("=" * 96)
    eb_results: dict[str, dict] = {}
    hdr = (
        f"{'Inst':6s} | {'Method':12s} | {'MSE(log)':8s} | {'RMSE(log)':9s} | "
        f"{'SumRat':7s} | {'Top10T_R':8s} | {'Top10T_RMSE':11s} | {'Top10E_R':8s} | {'Spearman':8s} | {'ms':5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for inst, _ in instances:
        L_est = inst.est_length.astype(float)
        L_true = inst.true_lengths().astype(float)
        top10_true = L_true >= np.percentile(L_true, 90)
        top10_est = L_est >= np.percentile(L_est, 90)

        t0 = time.perf_counter()
        eb = model.eb_deconvolve(L_est)
        eb_ms = (time.perf_counter() - t0) * 1000.0
        eb_results[inst.id] = eb

        methods = [
            ("Raw est", L_est, 0.0),
            ("NaiveRank", model.naive_rank_deconv(L_est), 0.1),
            ("IterRank", model.iterated_rank_deconv(L_est), 0.5),
            ("EB-Mean", eb["L_mean"], eb_ms),
            ("EB-GeoMean", eb["L_geo"], eb_ms),
        ]
        for name, L_hat, ms in methods:
            log_err = np.log(L_hat / L_true)
            mse = float(np.mean(log_err ** 2))
            rmse = math.sqrt(mse)
            sum_rat = float(L_hat.sum() / L_true.sum())
            t10t_rat = float(L_hat[top10_true].sum() / L_true[top10_true].sum())
            t10t_rmse = float(np.sqrt(np.mean(np.log(L_hat[top10_true] / L_true[top10_true]) ** 2)))
            t10e_rat = float(L_hat[top10_est].sum() / L_true[top10_est].sum())
            rho = float(spearmanr(L_hat, L_true).statistic)
            print(
                f"{inst.id:6s} | {name:12s} | {mse:8.4f} | {rmse:9.4f} | "
                f"{sum_rat:7.4f} | {t10t_rat:8.4f} | {t10t_rmse:11.4f} | {t10e_rat:8.4f} | {rho:8.4f} | {ms:5.1f}"
            )
        print("-" * len(hdr))
    return eb_results


def run_part_b(instances: list[tuple[Instance, dict]], eb_results: dict[str, dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    print("\n" + "=" * 112)
    print("PART B: ZERO-FE OPTIMIZATION BOUND (BEFORE SPENDING EVEN 1 FE!)")
    print("=" * 112)
    hdr = (
        f"{'Inst':6s} | {'Model':14s} | {'F_true':7s} | {'Q':5s} | {'K':5s} | "
        f"{'0.35M':6s} | {'0.25C':6s} | {'0.10DI':6s} | {'0.30SLA':7s} | {'Late':4s} | {'M/Mn':5s} | {'C/Cn':5s} | {'DI':5s} | {'ms':5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    best_zero_fe: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    q_totals: dict[str, list[float]] = {"Raw est": [], "EB-Mean": [], "EB-RiskSLA": [], "Clairvoyant": []}
    k_totals: dict[str, list[float]] = {"Raw est": [], "EB-Mean": [], "EB-RiskSLA": [], "Clairvoyant": []}

    for inst, raw in instances:
        anc = raw["anchors"]
        refs = raw["compliance_refs"]
        ora = Oracle(inst, use_true=True)
        eb = eb_results[inst.id]
        L_est = inst.est_length.astype(float)
        L_true = inst.true_lengths().astype(float)
        # Risk-averse SLA length: L_mean * exp(0.35 * sd_log) for deadline checks only!
        L_risk_dl = eb["L_mean"] * np.exp(0.35 * eb["sd_log"])

        configs = [
            ("Raw est", L_est, None),
            ("EB-Mean", eb["L_mean"], None),
            ("EB-RiskSLA", eb["L_mean"], L_risk_dl),
            ("Clairvoyant", L_true, None),
        ]
        for cname, Lm, Ldl in configs:
            t0 = time.perf_counter()
            a, p = zero_fe_optimize(inst, Lm, L_sla_margin=Ldl, max_ls_passes=8, seed=1)
            ms = (time.perf_counter() - t0) * 1000.0
            res = ora.evaluate(a, p, detail=True)
            m_d = res.metrics
            q = quality(res.fitness, anc)
            vm = violation_measure(m_d, inst.weights.get("lambda", 3.0))
            k = compliance(vm, refs)
            q_totals[cname].append(q)
            k_totals[cname].append(k)
            if cname == "EB-RiskSLA":
                best_zero_fe[inst.id] = (a, p)
            Mn, Cn = inst.bounds["makespan_norm"], inst.bounds["cost_norm"]
            w = inst.weights
            cM = w["makespan"] * m_d["makespan"] / Mn
            cC = w["cost"] * m_d["cost"] / Cn
            cI = w["imbalance"] * m_d["di"]
            cS = w["sla"] * m_d.get("sla", 0.0)
            print(
                f"{inst.id:6s} | {cname:14s} | {res.fitness:7.4f} | {q:5.1f} | {k:5.1f} | "
                f"{cM:6.4f} | {cC:6.4f} | {cI:6.4f} | {cS:7.4f} | {m_d.get('sla_violations',0):4d} | "
                f"{m_d['makespan']/Mn:5.3f} | {m_d['cost']/Cn:5.3f} | {m_d['di']:5.3f} | {ms:5.0f}"
            )
        print(f"  [Anchors: A1={anc['A1']:.4f}(50)  A2={anc['A2']:.4f}(80)  A3={anc['A3']:.4f}(100) | R1={refs['R1']:.4f} Rbest={refs['Rbest']:.4f}]")
        print("-" * len(hdr))

    print("\nZERO-FE MEAN ACROSS 6 PUBLIC INSTANCES:")
    for cname in ("Raw est", "EB-Mean", "EB-RiskSLA", "Clairvoyant"):
        qm = float(np.mean(q_totals[cname]))
        km = float(np.mean(k_totals[cname]))
        # Hypothetical Nilai if S=100, E=Q (since attained at FE=1!)
        est_nilai = 0.60 * qm + 0.10 * 100.0 + 0.15 * qm + 0.15 * km
        print(f"  {cname:14s}: Mean Q={qm:5.1f}  Mean K={km:5.1f}  (Zero-FE Implied Nilai w/ S=100,E=Q: {est_nilai:5.1f})")
    return best_zero_fe


def run_part_c(instances: list[tuple[Instance, dict]], base_schedules: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    print("\n" + "=" * 108)
    print("PART C: QUANTIZATION & SENSITIVITY ANALYSIS OF round_sig(F, 4)")
    print("=" * 108)
    rng = np.random.default_rng(42)
    N_SAMPLES = 250

    for inst, _ in instances:
        ora = Oracle(inst, use_true=True)
        a0, p0 = base_schedules[inst.id]
        r0 = ora.evaluate(a0, p0, detail=True)
        F0 = r0.fitness
        F0_q = round_sig(F0, 4)
        quantum = 10.0 ** (math.floor(math.log10(abs(F0))) - 3)
        sla_step = inst.weights.get("sla", 0.30) / inst.n
        elig_list = [np.flatnonzero(inst.eligible()[i]) for i in range(inst.n)]

        # Identify bottleneck VMs & late/heavy tasks
        vm_C = np.array(r0.metrics["vm_completion"])
        bot_vms = np.argsort(-vm_C)[: max(2, inst.m // 10)]
        bot_tasks = np.flatnonzero(np.isin(a0, bot_vms))
        fin = np.array(r0.metrics["finish"])
        late_tasks = np.flatnonzero((fin - inst.deadline) > -0.05 * inst.bounds["makespan_norm"]) if inst.deadline is not None else np.arange(inst.n)
        heavy_tasks = np.argsort(-inst.est_length)[: max(10, inst.n // 10)]

        print(f"\n{inst.id} (n={inst.n}, m={inst.m}): F0={F0:.6f}, round_sig(4)={F0_q}, quantum q={quantum:.5f}, 1-SLA-flip={sla_step:.5f} ({sla_step/quantum:.2f}q)")
        print(f"  {'Move Operator':28s} | {'med|dF|':9s} | {'p75|dF|':9s} | {'p90|dF|':9s} | {'med/q':6s} | {'%|dF|>=q':8s} | {'%SigFlip':8s}")

        def sample_op(name: str, gen_fn):
            dFs = []
            flips = 0
            for _ in range(N_SAMPLES):
                a1, p1 = gen_fn()
                F1 = ora.evaluate(a1, p1).fitness
                dFs.append(abs(F1 - F0))
                if round_sig(F1, 4) != F0_q:
                    flips += 1
            arr = np.array(dFs)
            print(
                f"  {name:28s} | {np.median(arr):9.6f} | {np.percentile(arr,75):9.6f} | {np.percentile(arr,90):9.6f} | "
                f"{np.median(arr)/quantum:6.2f} | {100*np.mean(arr >= quantum):7.1f}% | {100*flips/N_SAMPLES:7.1f}%"
            )

        def op_rand_1vm():
            a, p = a0.copy(), p0.copy()
            i = int(rng.integers(inst.n))
            el = elig_list[i]
            if len(el) > 1:
                j = int(rng.choice(el))
                while j == a[i]:
                    j = int(rng.choice(el))
                a[i] = j
            return a, p

        def op_crit_1vm():
            a, p = a0.copy(), p0.copy()
            i = int(rng.choice(bot_tasks)) if len(bot_tasks) else int(rng.integers(inst.n))
            el = elig_list[i]
            if len(el) > 1:
                # Move off bottleneck VM to a lightly loaded eligible VM
                light = el[np.argsort(vm_C[el])[: max(2, len(el) // 3)]]
                j = int(rng.choice(light))
                a[i] = j
            return a, p

        def op_heavy_1vm():
            a, p = a0.copy(), p0.copy()
            i = int(rng.choice(heavy_tasks))
            el = elig_list[i]
            if len(el) > 1:
                j = int(rng.choice(el))
                while j == a[i]:
                    j = int(rng.choice(el))
                a[i] = j
            return a, p

        def op_rand_prio_swap():
            a, p = a0.copy(), p0.copy()
            j = int(rng.integers(inst.m))
            ts = np.flatnonzero(a == j)
            if len(ts) >= 2:
                u, v = rng.choice(ts, size=2, replace=False)
                p[u], p[v] = p[v], p[u]
            return a, p

        def op_sla_prio_swap():
            a, p = a0.copy(), p0.copy()
            if len(late_tasks) > 0:
                u = int(rng.choice(late_tasks))
                ts = np.flatnonzero(a == a[u])
                earlier = ts[p[ts] < p[u]]
                if len(earlier) > 0:
                    v = int(rng.choice(earlier))
                    p[u], p[v] = p[v], p[u]
            return a, p

        def op_2task_vm_swap():
            a, p = a0.copy(), p0.copy()
            u = int(rng.integers(inst.n))
            v = int(rng.integers(inst.n))
            if a[u] != a[v] and inst.eligible()[u, a[v]] and inst.eligible()[v, a[u]]:
                a[u], a[v] = a[v], a[u]
            return a, p

        def op_block_k(k: int):
            def _fn():
                a, p = a0.copy(), p0.copy()
                idxs = rng.choice(inst.n, size=k, replace=False)
                for i in idxs:
                    el = elig_list[i]
                    if len(el) > 1:
                        j = int(rng.choice(el))
                        while j == a[i]:
                            j = int(rng.choice(el))
                        a[i] = j
                return a, p
            return _fn

        sample_op("1-task random VM move", op_rand_1vm)
        sample_op("1-task bottleneck VM move", op_crit_1vm)
        sample_op("1-task heavy(top10%) VM move", op_heavy_1vm)
        sample_op("1-pair random prio swap", op_rand_prio_swap)
        sample_op("1-pair SLA-targeted swap", op_sla_prio_swap)
        sample_op("2-task cross-VM swap", op_2task_vm_swap)
        sample_op("Block k=4 VM moves", op_block_k(4))
        sample_op("Block k=8 VM moves", op_block_k(8))


def run_part_d(
    instances: list[tuple[Instance, dict]],
    eb_results: dict[str, dict],
    base_schedules: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    print("\n" + "=" * 112)
    print("PART D: ONLINE CALIBRATION / SYSTEM-ID SIGNAL STRENGTH & RECOVERY FEASIBILITY")
    print("=" * 112)

    # D.1: Error Attribution Decomposition across 30 perturbed schedules per instance
    print("\nD.1 Residual Attribution: MAE(F_true - F_surr) across 30 schedules (with & without +-15% VM MIPS noise)")
    hdr = (
        f"{'Inst':6s} | {'RawEst':8s} | {'EB_Lhat':8s} | {'+GlobSc':8s} | "
        f"{'+Top25L':8s} | {'+Top100':8s} | {'+DL_Err':8s} | {'NoisyMIPS_Raw':13s} | {'NoisyMIPS_EB':12s} | {'MIPS_Only':9s}"
    )
    print(hdr)
    print("-" * len(hdr))
    rng = np.random.default_rng(123)

    for inst, _ in instances:
        L_est = inst.est_length.astype(float)
        L_true = inst.true_lengths().astype(float)
        L_eb = eb_results[inst.id]["L_mean"].copy()
        a0, p0 = base_schedules[inst.id]
        elig_list = [np.flatnonzero(inst.eligible()[i]) for i in range(inst.n)]

        # Create 30 diverse schedules around a0 (from near-optimal to moderate perturbation)
        scheds = [(a0.copy(), p0.copy())]
        for k in range(29):
            a = a0.copy()
            n_mut = int(rng.integers(max(2, inst.n // 50), max(5, inst.n // 8)))
            for idx in rng.choice(inst.n, size=n_mut, replace=False):
                a[idx] = int(rng.choice(elig_list[idx]))
            scheds.append((a, p0.copy()))

        # Noisy MIPS copy (+-15%)
        mips_noisy = np.array(perturb_mips(inst.vms, np.random.default_rng(999 + inst.n), 0.15))

        # Construct progressively more accurate models
        alpha_glob = float(L_true.sum() / L_eb.sum())
        L_glob = L_eb * alpha_glob
        top25 = np.argsort(-L_true)[:25]
        L_t25 = L_glob.copy(); L_t25[top25] = L_true[top25]
        top100 = np.argsort(-L_true)[: min(100, inst.n)]
        L_t100 = L_glob.copy(); L_t100[top100] = L_true[top100]
        # Tasks near deadline in base schedule
        ora_true = Oracle(inst, use_true=True)
        r_base = ora_true.evaluate(a0, p0, detail=True)
        fin0 = np.array(r_base.metrics["finish"])
        near_dl = np.flatnonzero(np.abs(fin0 - inst.deadline) < 0.20 * inst.bounds["makespan_norm"]) if inst.deadline is not None else np.array([], dtype=int)
        L_t25_dl = L_t25.copy()
        if len(near_dl) > 0:
            L_t25_dl[near_dl] = L_true[near_dl]

        s_true = FastSurrogate(inst, L=L_true, mips=inst.mips_nominal)
        s_raw = FastSurrogate(inst, L=L_est, mips=inst.mips_nominal)
        s_eb = FastSurrogate(inst, L=L_eb, mips=inst.mips_nominal)
        s_glob = FastSurrogate(inst, L=L_glob, mips=inst.mips_nominal)
        s_t25 = FastSurrogate(inst, L=L_t25, mips=inst.mips_nominal)
        s_t100 = FastSurrogate(inst, L=L_t100, mips=inst.mips_nominal)
        s_dl = FastSurrogate(inst, L=L_t25_dl, mips=inst.mips_nominal)
        s_noisy_true = FastSurrogate(inst, L=L_true, mips=mips_noisy)

        f_true = np.array([s_true.evaluate(a, p) for a, p in scheds])
        f_ntrue = np.array([s_noisy_true.evaluate(a, p) for a, p in scheds])
        mae = lambda mod, ref: float(np.mean(np.abs(np.array([mod.evaluate(a, p) for a, p in scheds]) - ref)))

        print(
            f"{inst.id:6s} | {mae(s_raw, f_true):8.4f} | {mae(s_eb, f_true):8.4f} | {mae(s_glob, f_true):8.4f} | "
            f"{mae(s_t25, f_true):8.4f} | {mae(s_t100, f_true):8.4f} | {mae(s_dl, f_true):8.4f} | "
            f"{mae(s_raw, f_ntrue):13.4f} | {mae(s_eb, f_ntrue):12.4f} | {mae(s_true, f_ntrue):9.4f}"
        )

    # D.2: Active 1-FE-per-VM Bottleneck Probe for Hidden VM MIPS (+-15%) Recovery!
    print("\nD.2 Active 1-FE-per-VM System-ID Probe (uses ONLY round_sig(F, 4) and m+1 FE = 1-4% of budget!):")
    print("    Tests recovery of hidden +-15% VM MIPS noise & resulting TRUE-oracle Zero+m-FE schedule gain.")
    hdr2 = (
        f"{'Inst':6s} | {'m FE':5s} | {'%Bud':5s} | {'MIPS_RMSE_0':11s} | {'MIPS_RMSE_ID':12s} | "
        f"{'MIPS_Corr':9s} | {'F_NoID':7s} | {'F_WithID':8s} | {'dQ_gain':7s}"
    )
    print(hdr2)
    print("-" * len(hdr2))

    for inst, raw in instances:
        anc = raw["anchors"]
        mips_true = np.array(perturb_mips(inst.vms, np.random.default_rng(777 + inst.n), 0.15))
        # Temporarily evaluate with perturbed mips_actual
        inst_noisy = Instance(
            id=inst.id, family=inst.family, vms=inst.vms,
            est_length=inst.est_length, ram_req=inst.ram_req,
            length=inst.true_lengths(), mips_actual=mips_true,
            deadline=inst.deadline, weights=inst.weights,
            constraints=inst.constraints, limits=inst.limits, bounds=inst.bounds,
        )
        ora_n = Oracle(inst_noisy, use_true=True)
        L_eb = eb_results[inst.id]["L_mean"].copy()
        elig = inst.eligible()

        # Construct a clean probe block of ~20-30 tasks eligible for ALL VMs (ram_req <= min_ram)
        # Prefer tasks with low posterior uncertainty (or a diverse CLT-averaged subset)
        # Note: on P-R-N, ram_req=512 is eligible for ALL VMs!
        univ_tasks = np.flatnonzero(np.all(elig, axis=1))
        # Sort by EB length descending, pick a medium-large block so sum(L_eb) has low CLT error
        # and creates a HUGE unique makespan bottleneck on VM j!
        # Target block work W_blk ~ 0.25 * total_work (enough to make any single VM 4-15x Mn bottleneck!)
        univ_sorted = univ_tasks[np.argsort(-L_eb[univ_tasks])]
        k_blk = min(max(16, inst.n // 12), len(univ_sorted) // 2)
        block = univ_sorted[:k_blk]
        # Partition block evenly into 2 halves for 2-PE VMs using greedy LPT
        rest = np.setdiff1d(np.arange(inst.n), block)

        # Base schedule: assign `rest` evenly across all VMs (low load), put `block` on VM j
        base_assign = np.zeros(inst.n, dtype=np.int64)
        for idx_r, tid in enumerate(rest):
            el_t = np.flatnonzero(elig[tid])
            base_assign[tid] = el_t[idx_r % len(el_t)]
        # Priority: put block tasks first with LPT so 2-PE VMs split block cleanly
        prio_probe = np.arange(inst.n, dtype=float)
        for rank_b, tid in enumerate(block):
            prio_probe[tid] = -10000.0 + rank_b  # LPT order inside block!

        # For each VM j, evaluate 1 probe schedule with `block` on VM j -> observe ONLY round_sig(F_true, 4)!
        f_obs = np.zeros(inst.m)
        surr_eb = FastSurrogate(inst, L=L_eb, mips=inst.mips_nominal.copy())
        mips_hat = inst.mips_nominal.copy()

        # First evaluate all m probes (costs m FE!)
        probe_assigns = []
        for j in range(inst.m):
            a_p = base_assign.copy()
            a_p[block] = j
            probe_assigns.append(a_p)
            f_obs[j] = round_sig(ora_n.evaluate(a_p, prio_probe).fitness, 4)

        # Step 1: Global scale / block-work factor alpha:
        # Compare median(f_obs / f_pred) across VMs to separate global W_true/W_eb from per-VM mips ratio!
        # For each VM j, binary-search multiplier s_j = mips_hat[j] / mips_nom[j] in [0.70, 1.35]
        # such that surr(L_eb, mips_j = s_j * mips_nom[j]) == f_obs[j]!
        s_raw = np.ones(inst.m)
        for j in range(inst.m):
            a_p = probe_assigns[j]
            lo, hi = 0.65, 1.45
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                surr_eb.mips[j] = inst.mips_nominal[j] * mid
                f_pred = surr_eb.evaluate(a_p, prio_probe)
                if f_pred > f_obs[j]:
                    lo = mid  # need higher mips to lower F
                else:
                    hi = mid
            s_raw[j] = 0.5 * (lo + hi)
            surr_eb.mips[j] = inst.mips_nominal[j]

        # Normalize out common scale bias (block L_true/L_eb factor) using geometric mean = 1.0
        # (since true VM MIPS perturbations are zero-mean uniform +-pct around nominal!)
        s_norm = s_raw / np.exp(np.mean(np.log(s_raw)))
        # Slight shrinkage toward 1.0 (Empirical-Bayes regularization)
        s_est = np.clip(0.92 * s_norm + 0.08 * 1.0, 0.80, 1.25)
        mips_hat = inst.mips_nominal * s_est

        # Also estimate global workload scale alpha from geometric mean of s_raw:
        # Since F ~ W_blk / mips, s_raw ≈ (W_eb / W_true) * (mips_true / mips_nom), so alpha_blk ≈ 1 / geomean(s_raw)!
        alpha_est = 1.0 / float(np.exp(np.mean(np.log(s_raw))))

        true_ratio = mips_true / inst.mips_nominal
        rmse_0 = float(np.sqrt(np.mean((1.0 - true_ratio) ** 2)))
        rmse_id = float(np.sqrt(np.mean((s_est - true_ratio) ** 2)))
        corr_id = float(np.corrcoef(s_est, true_ratio)[0, 1])

        # Now test offline optimization WITHOUT vs WITH identified mips_hat on the noisy-MIPS true oracle!
        L_risk_dl = L_eb * np.exp(0.35 * eb_results[inst.id]["sd_log"])
        a_no, p_no = zero_fe_optimize(inst, L_eb, mips_model=inst.mips_nominal, L_sla_margin=L_risk_dl, max_ls_passes=7)
        a_id, p_id = zero_fe_optimize(inst, L_eb, mips_model=mips_hat, L_sla_margin=L_risk_dl, max_ls_passes=7)
        f_no = ora_n.evaluate(a_no, p_no).fitness
        f_id = ora_n.evaluate(a_id, p_id).fitness
        dq = quality(f_id, anc) - quality(f_no, anc)
        bud = inst.limits["budget_fe"]
        print(
            f"{inst.id:6s} | {inst.m:5d} | {100*inst.m/bud:4.1f}% | {rmse_0:11.4f} | {rmse_id:12.4f} | "
            f"{corr_id:9.4f} | {f_no:7.4f} | {f_id:8.4f} | {dq:+7.1f}"
        )

    # D.3: Clean Same-Type-VM Active Probing of High-Uncertainty Heavy Tasks (Value of Info = L_eb * sd_log!)
    print("\nD.3 Active High-VOI Task Length Probing (same-VM-type move => dC=0, linear dM+dDI, 1 FE/task):")
    hdr3 = (
        f"{'Inst':6s} | {'FE':3s} | {'%Bud':5s} | {'VOI_RMSE_EB':11s} | {'VOI_RMSE_ID':11s} | "
        f"{'VOI_Corr_EB':11s} | {'VOI_Corr_ID':11s} | {'dF_ProbeMed':11s}"
    )
    print(hdr3)
    print("-" * len(hdr3))
    for inst, _ in instances:
        ora = Oracle(inst, use_true=True)
        L_eb = eb_results[inst.id]["L_mean"].copy()
        sd_eb = eb_results[inst.id]["sd_log"].copy()
        L_true = inst.true_lengths().astype(float)
        K = min(25, inst.n // 10)
        # Value of Information: largest expected absolute MI error = L_eb * sd_log!
        voi_idx = np.argsort(-(L_eb * sd_eb))[:K]
        elig = inst.eligible()
        surr_eb = FastSurrogate(inst, L=L_eb.copy(), mips=inst.mips_nominal)

        # Group probed tasks by a pair of SAME-TYPE eligible VMs (jp=unique bottleneck, j_srcs=same-type non-bottlenecks)!
        # Because jp and j_src have IDENTICAL rate & mips & pes:
        #   - Cost change dC == 0 IDENTICALLY!
        #   - Mean busy time meanB change == 0 IDENTICALLY!
        #   - Put probed tasks across other same-type VMs (or round-robin same-type != jp) so jp is STRICTLY
        #     the unique makespan bottleneck (> max(other VMs) + 2*max(probed task)), and place probed tasks LAST
        #     with prio > max_dl so they don't shift any other task's finish time on either VM!
        L_rec = L_eb.copy()
        dF_probes = []
        groups: dict[int, tuple[list[int], list[int]]] = {}  # jp -> (same_type_others, task_list)
        for tid in voi_idx.tolist():
            el = np.flatnonzero(elig[tid])
            chosen_jp = None
            chosen_others = None
            # Prefer slowest 1-PE (or slowest eligible) VM type with >= 2 VMs so dM/dL = wM/(mips*Mn) is maximized!
            for mips_val in sorted(set(inst.mips_nominal[el].tolist())):
                for pe_val in (1, 2):
                    same = [int(j) for j in el.tolist() if inst.mips_nominal[j] == mips_val and inst.pes[j] == pe_val]
                    if len(same) >= 2:
                        chosen_jp = same[0]
                        chosen_others = same[1:]
                        break
                if chosen_jp is not None:
                    break
            if chosen_jp is not None:
                if chosen_jp not in groups:
                    groups[chosen_jp] = (chosen_others, [])
                groups[chosen_jp][1].append(tid)

        fe_used = 0
        for jp, (same_others, task_grp) in groups.items():
            a_base = np.zeros(inst.n, dtype=np.int64)
            grp_set = set(task_grp)
            # Distribute probed tasks evenly across same_others (so NO source VM becomes bottleneck!)
            for idx_g, tid in enumerate(task_grp):
                a_base[tid] = same_others[idx_g % len(same_others)]
            # Distribute non-probed tasks across VMs != jp evenly
            for pos_t, tid in enumerate(range(inst.n)):
                if tid in grp_set:
                    continue
                el_o = [j for j in np.flatnonzero(elig[tid]).tolist() if j != jp]
                a_base[tid] = el_o[pos_t % len(el_o)] if el_o else jp

            # Compute max load on any non-jp VM, then make jp strictly > 2.2x that max load!
            load_non_jp = np.bincount(a_base, weights=L_eb / inst.mips_nominal[a_base], minlength=inst.m) / inst.pes
            load_non_jp[jp] = 0.0
            max_other_B = float(load_non_jp.max())
            need_jp_B = max(3.0 * inst.bounds["makespan_norm"], 2.0 * max_other_B + 1.5 * float(L_eb[task_grp].max()) / inst.mips_nominal[jp])
            need_jp_W = need_jp_B * inst.mips_nominal[jp] * inst.pes[jp]
            acc_jp = 0.0
            # Move medium/small eligible non-probed tasks onto jp until jp is guaranteed strict unique makespan bottleneck
            for tid in np.argsort(-L_eb).tolist():
                if tid in grp_set:
                    continue
                if acc_jp < need_jp_W and elig[tid, jp]:
                    a_base[tid] = jp
                    acc_jp += L_eb[tid]

            # Probed tasks run LAST on both their source VM and on jp -> zero perturbation to any other task's finish time!
            p_base = np.arange(inst.n, dtype=float)
            for tid in task_grp:
                p_base[tid] = float(inst.n + 1000 + tid)

            f_base_obs = round_sig(ora.evaluate(a_base, p_base).fitness, 4)
            fe_used += 1
            for tid in task_grp:
                a_t = a_base.copy()
                a_t[tid] = jp
                f_t_obs = round_sig(ora.evaluate(a_t, p_base).fitness, 4)
                fe_used += 1
                dF_obs = f_t_obs - f_base_obs
                dF_probes.append(abs(dF_obs))
                q_fl = 10.0 ** (math.floor(math.log10(abs(f_base_obs))) - 3)
                # Only invert when dF_obs is strictly positive and well above quantization floor (>= 3q)
                if dF_obs >= 3.0 * q_fl:
                    # Check monotonicity direction of df_pred w.r.t. L_tid
                    lo, hi = 0.15 * L_eb[tid], 4.50 * L_eb[tid]
                    orig_L = surr_eb.L[tid]
                    surr_eb.L[tid] = lo
                    df_lo = surr_eb.evaluate(a_t, p_base) - surr_eb.evaluate(a_base, p_base)
                    surr_eb.L[tid] = hi
                    df_hi = surr_eb.evaluate(a_t, p_base) - surr_eb.evaluate(a_base, p_base)
                    if df_hi > df_lo + 1e-9:
                        for _ in range(22):
                            mid = 0.5 * (lo + hi)
                            surr_eb.L[tid] = mid
                            df_pred = surr_eb.evaluate(a_t, p_base) - surr_eb.evaluate(a_base, p_base)
                            if df_pred < dF_obs:
                                lo = mid
                            else:
                                hi = mid
                        L_rec[tid] = 0.5 * (lo + hi)
                    surr_eb.L[tid] = orig_L

        rmse_eb = float(np.sqrt(np.mean(np.log(L_eb[voi_idx] / L_true[voi_idx]) ** 2)))
        rmse_id = float(np.sqrt(np.mean(np.log(L_rec[voi_idx] / L_true[voi_idx]) ** 2)))
        corr_eb = float(np.corrcoef(np.log(L_eb[voi_idx]), np.log(L_true[voi_idx]))[0, 1])
        corr_id = float(np.corrcoef(np.log(L_rec[voi_idx]), np.log(L_true[voi_idx]))[0, 1])
        bud = inst.limits["budget_fe"]
        print(
            f"{inst.id:6s} | {fe_used:3d} | {100*fe_used/bud:4.1f}% | {rmse_eb:11.4f} | {rmse_id:11.4f} | "
            f"{corr_eb:11.4f} | {corr_id:11.4f} | {float(np.median(dF_probes)):11.5f}"
        )

    # D.4: 2-Batch Disjoint Active Digital-Twin System-ID (<=18% FE budget) -> Offline Re-Optimization Q & K
    print("\nD.4 2-Batch Disjoint Active Digital-Twin System-ID (<=18% FE budget) -> True-Oracle Q & K Gain:")
    hdr4 = (
        f"{'Inst':6s} | {'Bud':5s} | {'n_4q':4s} | {'FE_p':4s} | {'%Bud':5s} | "
        f"{'RMSE_0':7s} | {'RMSE_ID':7s} | {'Q_0FE':5s} | {'Q_ID':5s} | {'K_0FE':5s} | {'K_ID':5s} | {'F_ID':7s} | {'A3':7s}"
    )
    print(hdr4)
    print("-" * len(hdr4))
    for inst, raw in instances:
        anc, refs = raw["anchors"], raw["compliance_refs"]
        ora = Oracle(inst, use_true=True)
        L_eb = eb_results[inst.id]["L_mean"].copy()
        sd_eb = eb_results[inst.id]["sd_log"].copy()
        L_true = inst.true_lengths().astype(float)
        elig = inst.eligible()
        bud = inst.limits["budget_fe"]
        Mn = inst.bounds["makespan_norm"]

        mips_slow = np.array([inst.mips_nominal[elig[i]].min() for i in range(inst.n)])
        dF_est = (inst.weights["makespan"] / Mn + inst.weights["imbalance"] / (1.5 * Mn)) * (L_eb / mips_slow)
        clear_mask = dF_est >= 4.0 * 0.001
        n_4q = int(clear_mask.sum())
        max_probe = min(n_4q, int(0.18 * bud) - 6, inst.n)
        cand_ids = np.flatnonzero(clear_mask)
        voi_order = cand_ids[np.argsort(-(L_eb[cand_ids] * sd_eb[cand_ids]))][:max_probe]

        surr_eb = FastSurrogate(inst, L=L_eb.copy(), mips=inst.mips_nominal)
        L_rec = L_eb.copy()
        groups: dict[int, tuple[list[int], list[int]]] = {}
        for tid in voi_order.tolist():
            el = np.flatnonzero(elig[tid])
            chosen_jp, chosen_others = None, None
            for mips_val in sorted(set(inst.mips_nominal[el].tolist())):
                for pe_val in (1, 2):
                    same = [int(j) for j in el.tolist() if inst.mips_nominal[j] == mips_val and inst.pes[j] == pe_val]
                    if len(same) >= 2:
                        chosen_jp, chosen_others = same[0], same[1:]
                        break
                if chosen_jp is not None:
                    break
            if chosen_jp is not None:
                groups.setdefault(chosen_jp, (chosen_others, []))[1].append(tid)

        fe_used = 0
        for jp, (same_others, task_grp) in groups.items():
            half = max(1, len(task_grp) // 2)
            batches = [task_grp[:half], task_grp[half:]] if len(task_grp) > 1 else [task_grp]
            for batch in batches:
                if not batch:
                    continue
                b_set = set(batch)
                a_base = np.zeros(inst.n, dtype=np.int64)
                for idx_b, tid in enumerate(batch):
                    a_base[tid] = same_others[idx_b % len(same_others)]
                for pos_t, tid in enumerate(range(inst.n)):
                    if tid in b_set:
                        continue
                    el_o = [j for j in np.flatnonzero(elig[tid]).tolist() if j != jp]
                    a_base[tid] = el_o[pos_t % len(el_o)] if el_o else jp

                load_non_jp = np.bincount(a_base, weights=L_eb / inst.mips_nominal[a_base], minlength=inst.m) / inst.pes
                load_non_jp[jp] = 0.0
                need_jp_B = max(2.2 * Mn, 1.55 * float(load_non_jp.max()))
                need_jp_W = need_jp_B * inst.mips_nominal[jp] * inst.pes[jp]
                acc_jp = 0.0
                for tid in np.argsort(-L_eb).tolist():
                    if tid in b_set:
                        continue
                    if acc_jp < need_jp_W and elig[tid, jp]:
                        a_base[tid] = jp
                        acc_jp += L_eb[tid]

                p_base = np.arange(inst.n, dtype=float)
                for tid in batch:
                    p_base[tid] = float(inst.n + 1000 + tid)

                f_base_obs = round_sig(ora.evaluate(a_base, p_base).fitness, 4)
                fe_used += 1
                q_fl = 10.0 ** (math.floor(math.log10(abs(f_base_obs))) - 3)
                for tid in batch:
                    a_t = a_base.copy()
                    a_t[tid] = jp
                    f_t_obs = round_sig(ora.evaluate(a_t, p_base).fitness, 4)
                    fe_used += 1
                    dF_obs = f_t_obs - f_base_obs
                    if dF_obs >= 2.5 * q_fl:
                        orig_L = surr_eb.L[tid]
                        L1, L2 = 0.5 * orig_L, 2.0 * orig_L
                        surr_eb.L[tid] = L1
                        df1 = surr_eb.evaluate(a_t, p_base) - surr_eb.evaluate(a_base, p_base)
                        surr_eb.L[tid] = L2
                        df2 = surr_eb.evaluate(a_t, p_base) - surr_eb.evaluate(a_base, p_base)
                        surr_eb.L[tid] = orig_L
                        slope = (df2 - df1) / (L2 - L1)
                        if slope > 1e-15:
                            L_hat_t = L1 + (dF_obs - df1) / slope
                            if 0.12 * orig_L <= L_hat_t <= 5.0 * orig_L:
                                L_rec[tid] = L_hat_t

        rmse_0 = float(np.sqrt(np.mean(np.log(L_eb / L_true) ** 2)))
        rmse_id = float(np.sqrt(np.mean(np.log(L_rec / L_true) ** 2)))
        a0, p0 = zero_fe_optimize(inst, L_eb, max_ls_passes=8, seed=1)
        r0 = ora.evaluate(a0, p0, detail=True)
        a1, p1 = zero_fe_optimize(inst, L_rec, max_ls_passes=8, seed=1)
        r1 = ora.evaluate(a1, p1, detail=True)
        lam = inst.weights.get("lambda", 3.0)
        q0, q1 = quality(r0.fitness, anc), quality(r1.fitness, anc)
        k0, k1 = compliance(violation_measure(r0.metrics, lam), refs), compliance(violation_measure(r1.metrics, lam), refs)
        print(
            f"{inst.id:6s} | {bud:5d} | {n_4q:4d} | {fe_used:4d} | {100*fe_used/bud:4.1f}% | "
            f"{rmse_0:7.4f} | {rmse_id:7.4f} | {q0:5.1f} | {q1:5.1f} | {k0:5.1f} | {k1:5.1f} | {r1.fitness:7.4f} | {anc['A3']:7.4f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    model = ConditionalErrorModel()
    instances = load_public_instances()
    eb_results = run_part_a(instances, model)
    base_schedules = run_part_b(instances, eb_results)
    run_part_c(instances, base_schedules)
    run_part_d(instances, eb_results, base_schedules)
    print(f"\nTotal analysis wall time: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
