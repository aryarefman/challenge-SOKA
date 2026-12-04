"""Reusable SOKA Hybrid Task Scheduling 2026 Benchmark & Stress Runner.

Evaluates any single-file Python solver via the official `soka.harness.run_solver`
across:
  - 6 official public instances (P-G-N, P-G-T, P-R-N, P-R-T, P-S-N, P-S-T)
  - 6 deterministic synthetic hidden-like stress instances saved under ./stress_instances/
    covering hidden edge cases (n=1000/m=64, tight cost_max, global deadline_s,
    4-tier RAM constraints, +-10-15% vm_mips_actual noise, very tight per-task
    deadlines, and deadline=None with response-time weight).

Usage:
  python bench.py solver.py                  # Full 3-seed run on 6 public instances
  python bench.py solver.py --quick          # Fast 1-seed run on 6 public instances
  python bench.py solver.py --stress         # 3-seed run on 6 synthetic stress instances
  python bench.py solver.py --stress --quick # 1-seed run on 6 stress instances
  python bench.py solver.py --all            # Both public + stress suites
  python bench.py solver.py --workers 3      # Parallel workers (note: wall_s may vary slightly)
  python bench.py solver.py --json out.json  # Save detailed results to JSON
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent
KIT = ROOT / "soka-kit" / "soka-kit"
PUBLIC_DIR = KIT / "instances"
STRESS_DIR = ROOT / "stress_instances"
SDK_PATH = KIT / "soka_sdk.py"
CAL_PATH = KIT / "calibration.json"

sys.path.insert(0, str(KIT))

from soka.harness import RunResult, local_preexec, run_solver
from soka.instance import DEFAULT_WEIGHTS, Instance, make_limits
from soka.oracle import LATE_TOLERANCE_S, Oracle
from soka.scoring import (
    CHECKPOINT_KEYS,
    compliance,
    final_score,
    letter,
    quality,
    score_instance,
    violation_measure,
)
from soka.vmconfig import make_vms, perturb_mips

PUBLIC_IDS = ("P-G-N", "P-G-T", "P-R-N", "P-R-T", "P-S-N", "P-S-T")
STRESS_IDS = ("S-G3-CAP", "S-R3-RAM", "S-S2-NOISE", "S-S3-BIG", "S-TIGHT-DL", "S-NO-DL")


# ==============================================================================
# Deterministic Synthetic Hidden-Like Stress Instance Generator
# ==============================================================================

def _apply_sdsc_estimate_error(true_len: np.ndarray, ct: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply calibration.json rank-conditional tempered estimate error r = est/true."""
    n = len(true_len)
    n_bins, n_q = ct.shape
    order = np.argsort(true_len, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = (np.arange(n) + 0.5) / n
    bins = np.clip((ranks * n_bins).astype(int), 0, n_bins - 1)
    u = rng.uniform(0.0, n_q - 1.000001, size=n)
    q0 = u.astype(np.int64)
    frac = u - q0
    r = ct[bins, q0] * (1.0 - frac) + ct[bins, q0 + 1] * frac
    return np.maximum(1000, np.round(true_len * r).astype(np.int64))


def _sample_gocj_lengths(n: int, cal: dict, rng: np.random.Generator) -> np.ndarray:
    """Sample GoCJ-like true task lengths from calibration.json class quantile tables."""
    classes = cal["gocj"]["classes"]
    shares = np.array([c["share"] for c in classes], dtype=float)
    shares /= shares.sum()
    cls_idx = rng.choice(len(classes), size=n, p=shares)
    out = np.empty(n, dtype=np.int64)
    for k, c in enumerate(classes):
        mask = cls_idx == k
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        qs = np.array(c["quantiles"], dtype=float)
        u = rng.uniform(0.0, len(qs) - 1.000001, size=cnt)
        i0 = u.astype(np.int64)
        f = u - i0
        vals = qs[i0] * (1.0 - f) + qs[i0 + 1] * f
        out[mask] = np.maximum(15000, np.round(vals).astype(np.int64))
    return out


def _sample_sdsc_lengths(n: int, cal: dict, rng: np.random.Generator) -> np.ndarray:
    """Sample SDSC-like heavy-tail task lengths matching calibration.json lognormal stats."""
    mu = float(cal["sdsc"]["log_length_mu"])
    sd = float(cal["sdsc"]["log_length_sd"])
    # Clipped to observed SDSC realistic range [24k, 65M]
    vals = np.exp(rng.normal(mu, sd, size=n))
    vals = np.clip(vals, 24000.0, 65000000.0)
    return np.round(vals).astype(np.int64)


def _sample_4tier_ram(true_len: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Assign 4-tier RAM (512/1024/2048/4096 MB) with 40/30/20/10% shares, positively correlated with length."""
    n = len(true_len)
    # Noisy rank score so larger tasks more frequently need higher RAM (matches P-R-N)
    z = (np.log(true_len.astype(float)) - np.mean(np.log(true_len.astype(float)))) / (np.std(np.log(true_len.astype(float))) + 1e-9)
    score = 0.65 * z + 0.76 * rng.normal(0.0, 1.0, size=n)
    order = np.argsort(score)
    ram = np.full(n, 512, dtype=np.int64)
    c0 = int(round(0.40 * n))
    c1 = int(round(0.70 * n))
    c2 = int(round(0.90 * n))
    ram[order[c0:c1]] = 1024
    ram[order[c1:c2]] = 2048
    ram[order[c2:]] = 4096
    return ram


def _heuristic_schedules(inst: Instance, use_true: bool = False) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Build standard zero-FE baseline heuristics (EDD-MCT, Max-Min, Min-Min, Cheapest-MCT)."""
    n, m = inst.n, inst.m
    L = (inst.true_lengths() if use_true else inst.est_length).astype(float)
    mips = (inst.true_mips() if use_true else inst.mips_nominal).astype(float)
    pes = inst.pes
    rate = inst.rate
    elig = [np.flatnonzero(inst.eligible()[i]) for i in range(n)]
    dl = inst.deadline
    prio = dl.copy() if dl is not None else np.argsort(np.argsort(L)).astype(float)

    def run_order(order, cost_bias: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        free = [[0.0] * int(pes[j]) for j in range(m)]
        a = np.zeros(n, dtype=np.int64)
        Mn = inst.bounds["makespan_norm"]
        Cn = inst.bounds["cost_norm"]
        for i in order:
            best_j, best_sc = int(elig[i][0]), math.inf
            for j in elig[i]:
                et = float(L[i] / mips[j])
                t = min(free[j]) + et
                sc = t / Mn + cost_bias * (et * float(rate[j]) / Cn)
                if sc < best_sc:
                    best_sc, best_j = sc, int(j)
            k = free[best_j].index(min(free[best_j]))
            free[best_j][k] += float(L[i] / mips[best_j])
            a[i] = best_j
        return a, prio.copy()

    orders = [
        ("EDD-MCT", sorted(range(n), key=lambda i: float(dl[i]) if dl is not None else i), 0.0),
        ("Max-Min", sorted(range(n), key=lambda i: -float(L[i])), 0.0),
        ("Min-Min", sorted(range(n), key=lambda i: float(L[i])), 0.0),
        ("Cost-MCT", sorted(range(n), key=lambda i: (float(dl[i]) if dl is not None else float(L[i]))), 1.5),
    ]
    return [(name, *run_order(ord_i, cb)) for name, ord_i, cb in orders]


def _fast_reference_ls(
    inst: Instance,
    use_true: bool,
    passes: int = 6,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast incremental local search used to calibrate realistic A2/A3/Rbest stress anchors."""
    n, m = inst.n, inst.m
    L = (inst.true_lengths() if use_true else inst.est_length).astype(float)
    mips = (inst.true_mips() if use_true else inst.mips_nominal).astype(float)
    pes = inst.pes.astype(np.int64)
    rate = inst.rate.astype(float)
    elig_list = [np.flatnonzero(inst.eligible()[i]) for i in range(n)]
    dl = None if inst.deadline is None else inst.deadline.astype(float)
    w = inst.weights
    wM, wC, wI = float(w["makespan"]), float(w["cost"]), float(w["imbalance"])
    wS = float(w.get("sla", 0.0)) if dl is not None else 0.0
    wR = float(w.get("response", 0.0))
    lam = float(w.get("lambda", 3.0))
    Mn, Cn = float(inst.bounds["makespan_norm"]), float(inst.bounds["cost_norm"])
    D, Cmax = inst.constraints.get("deadline_s"), inst.constraints.get("cost_max")

    # Initialize from best of heuristic schedules (+ cost-feasible water-filling starter if Cmax active)
    ora = Oracle(inst, use_true=use_true)
    heurs = _heuristic_schedules(inst, use_true=use_true)
    cands = [(a, p) for _, a, p in heurs]
    if Cmax is not None:
        # Cost-aware water-filling starter: assign each task to cheapest eligible VM first,
        # then shift tasks from highest-load VMs to next-cheapest tiers while staying <= Cmax.
        a_wf = np.zeros(n, dtype=np.int64)
        free_wf = [[0.0] * int(pes[j]) for j in range(m)]
        # Sort by RAM desc then L desc (or deadline asc)
        ord_wf = sorted(range(n), key=lambda i: (-int(inst.ram_req[i]), float(dl[i]) if dl is not None else -float(L[i])))
        # Put on cheapest tier (smallest rate/mips) balancing completion time within that tier
        c_per_mi = rate / mips
        for i in ord_wf:
            el = elig_list[i]
            min_c = float(c_per_mi[el].min())
            # Allow cheapest tier + MEDIUM (<= 1.35 * min_c) if budget allows
            tier = el[c_per_mi[el] <= min_c * 1.35]
            if len(tier) == 0:
                tier = el
            best_j, best_t = int(tier[0]), math.inf
            for j in tier.tolist():
                t = min(free_wf[j]) + float(L[i] / mips[j])
                if t < best_t:
                    best_t, best_j = t, j
            a_wf[i] = best_j
            k = free_wf[best_j].index(min(free_wf[best_j]))
            free_wf[best_j][k] = best_t
        cands.append((a_wf, dl.copy() if dl is not None else L.copy()))
        # Pure cheapest-eligible starter (guaranteed C <= Cmax if feasible)
        a_ch = np.zeros(n, dtype=np.int64)
        free_ch = [[0.0] * int(pes[j]) for j in range(m)]
        for i in ord_wf:
            el = elig_list[i]
            min_c = float(c_per_mi[el].min())
            tier = el[c_per_mi[el] <= min_c * 1.08]
            if len(tier) == 0:
                tier = el
            best_j, best_t = int(tier[0]), math.inf
            for j in tier.tolist():
                t = min(free_ch[j]) + float(L[i] / mips[j])
                if t < best_t:
                    best_t, best_j = t, j
            a_ch[i] = best_j
            k = free_ch[best_j].index(min(free_ch[best_j]))
            free_ch[best_j][k] = best_t
        cands.append((a_ch, dl.copy() if dl is not None else L.copy()))

    best_h = min(cands, key=lambda item: ora.evaluate(item[0], item[1]).fitness)
    assign = best_h[0].copy()
    prio = (dl.copy() if dl is not None else (L.copy() if wR > 0 else -L.copy()))

    et_mat = L[:, None] / mips[None, :]
    cost_mat = et_mat * rate[None, :]
    vm_tasks: list[list[int]] = [[] for _ in range(m)]
    for i in range(n):
        vm_tasks[int(assign[i])].append(i)
    for j in range(m):
        vm_tasks[j].sort(key=lambda i: (float(prio[i]), i))

    def calc_vm(j: int, tl: list[int]) -> tuple[float, float, float, int, float]:
        if not tl:
            return 0.0, 0.0, 0.0, 0, 0.0
        k = int(pes[j])
        td, lt, fn = 0.0, 0, 0.0
        if k == 1:
            t = 0.0
            for i in tl:
                t += float(et_mat[i, j])
                fn += t
                if dl is not None:
                    lat = t - float(dl[i])
                    if lat > 0.0:
                        td += lat
                        if lat > LATE_TOLERANCE_S:
                            lt += 1
            return t, t, td, lt, fn
        f = [0.0] * k
        busy = 0.0
        for i in tl:
            e = float(et_mat[i, j])
            busy += e
            x = 0 if f[0] <= f[1] else 1
            f[x] += e
            fn += f[x]
            if dl is not None:
                lat = f[x] - float(dl[i])
                if lat > 0.0:
                    td += lat
                    if lat > LATE_TOLERANCE_S:
                        lt += 1
        return max(f), busy / k, td, lt, fn

    vm_C = np.zeros(m)
    vm_B = np.zeros(m)
    vm_td = np.zeros(m)
    vm_lt = np.zeros(m, dtype=np.int64)
    vm_fn = np.zeros(m)
    tot_cost = 0.0
    for j in range(m):
        vm_C[j], vm_B[j], vm_td[j], vm_lt[j], vm_fn[j] = calc_vm(j, vm_tasks[j])
        tot_cost += sum(float(cost_mat[i, j]) for i in vm_tasks[j])
    tot_td, tot_lt, tot_fn = float(vm_td.sum()), int(vm_lt.sum()), float(vm_fn.sum())

    def score_all(C_a, B_a, td_t, lt_t, fn_t, c_t) -> float:
        M = float(C_a.max())
        mb = float(B_a.mean())
        di = float((B_a.max() - B_a.min()) / mb) if mb > 0 else 0.0
        F = wM * M / Mn + wC * c_t / Cn + wI * di
        if wR > 0:
            F += wR * (fn_t / n) / Mn
        if dl is not None and wS > 0:
            F += wS * ((td_t / n) / Mn + lt_t / n)
        pen = 0.0
        if D and M > D:
            pen += (M - D) / D
        if Cmax and c_t > Cmax:
            pen += (c_t - Cmax) / Cmax
        return F + lam * pen

    cur_F = score_all(vm_C, vm_B, tot_td, tot_lt, tot_fn, tot_cost)
    rng = np.random.default_rng(seed)

    for it in range(passes):
        improved = False
        order = np.argsort(-L) if it % 2 == 0 else rng.permutation(n)
        for i in order.tolist():
            jo = int(assign[i])
            el = elig_list[i]
            if len(el) <= 1:
                continue
            new_old = [x for x in vm_tasks[jo] if x != i]
            co, bo, tdo, lto, fno = calc_vm(jo, new_old)
            best_j = jo
            best_F = cur_F - 1e-10
            best_pack = None
            pi = float(prio[i])
            # Sample up to 24 VMs for speed when m=64 (always include min-B, cheapest, and random)
            if len(el) > 24:
                cheapest_idx = el[np.argsort(rate[el] / mips[el])[:8]]
                light_idx = el[np.argsort(vm_B[el])[:8]]
                rand_idx = rng.choice(el, size=8, replace=False)
                cand_vms = np.unique(np.concatenate([cheapest_idx, light_idx, rand_idx]))
            else:
                cand_vms = el
            for jn in cand_vms.tolist():
                if jn == jo:
                    continue
                dst = vm_tasks[jn]
                ins = 0
                while ins < len(dst) and (float(prio[dst[ins]]), dst[ins]) < (pi, i):
                    ins += 1
                new_dst = dst[:ins] + [i] + dst[ins:]
                cn, bn, tdn, ltn, fnn = calc_vm(jn, new_dst)
                oc1, oc2, ob1, ob2 = vm_C[jo], vm_C[jn], vm_B[jo], vm_B[jn]
                vm_C[jo], vm_C[jn], vm_B[jo], vm_B[jn] = co, cn, bo, bn
                ctd = tot_td - vm_td[jo] - vm_td[jn] + tdo + tdn
                clt = tot_lt - vm_lt[jo] - vm_lt[jn] + lto + ltn
                cfn = tot_fn - vm_fn[jo] - vm_fn[jn] + fno + fnn
                cc = tot_cost - float(cost_mat[i, jo]) + float(cost_mat[i, jn])
                cF = score_all(vm_C, vm_B, ctd, clt, cfn, cc)
                vm_C[jo], vm_C[jn], vm_B[jo], vm_B[jn] = oc1, oc2, ob1, ob2
                if cF < best_F:
                    best_F = cF
                    best_j = jn
                    best_pack = (new_old, new_dst, co, bo, tdo, lto, fno, cn, bn, tdn, ltn, fnn, ctd, clt, cfn, cc)
            if best_pack is not None:
                (new_old, new_dst, co, bo, tdo, lto, fno, cn, bn, tdn, ltn, fnn, ctd, clt, cfn, cc) = best_pack
                vm_tasks[jo], vm_tasks[best_j] = new_old, new_dst
                assign[i] = best_j
                vm_C[jo], vm_C[best_j] = co, cn
                vm_B[jo], vm_B[best_j] = bo, bn
                vm_td[jo], vm_td[best_j] = tdo, tdn
                vm_lt[jo], vm_lt[best_j] = lto, ltn
                vm_fn[jo], vm_fn[best_j] = fno, fnn
                tot_td, tot_lt, tot_fn, tot_cost = ctd, clt, cfn, cc
                cur_F = best_F
                improved = True
        if not improved:
            break
    prio_out = np.zeros(n, dtype=float)
    for j in range(m):
        for rk, tid in enumerate(vm_tasks[j]):
            prio_out[tid] = float(rk)
    return assign, prio_out


def _compute_anchors_and_refs(inst: Instance, rng: np.random.Generator) -> tuple[dict, dict]:
    """Compute realistic (A0, A1, A2, A3) and (R0, R1, Rbest) for a synthetic stress instance."""
    ora = Oracle(inst, use_true=True)
    lam = float(inst.weights.get("lambda", 3.0))
    elig = [np.flatnonzero(inst.eligible()[i]) for i in range(inst.n)]

    # A0, R0: median over 25 random feasible schedules
    rand_fits, rand_viols = [], []
    for _ in range(25):
        a = np.array([int(rng.choice(elig[i])) for i in range(inst.n)], dtype=np.int64)
        p = rng.random(inst.n)
        r = ora.evaluate(a, p)
        rand_fits.append(r.fitness)
        rand_viols.append(violation_measure(r.metrics, lam))
    A0 = float(median(rand_fits))
    R0 = float(median(rand_viols))

    # A1, R1: best of standard zero-FE heuristics on est_length
    heur_res = [ora.evaluate(a, p) for _, a, p in _heuristic_schedules(inst, use_true=False)]
    A1 = float(min(r.fitness for r in heur_res))
    R1 = float(min(violation_measure(r.metrics, lam) for r in heur_res))

    # A2: est-length local search (surrogate-only reference)
    a_est, p_est = _fast_reference_ls(inst, use_true=False, passes=4, seed=11)
    r_est = ora.evaluate(a_est, p_est)
    A2_raw = float(r_est.fitness)
    R2_raw = float(violation_measure(r_est.metrics, lam))

    # A3, Rbest: clairvoyant true-length + true-MIPS local search (strong BKS reference)
    a_bks, p_bks = _fast_reference_ls(inst, use_true=True, passes=6, seed=22)
    r_bks = ora.evaluate(a_bks, p_bks)
    A3 = float(r_bks.fitness)
    Rbest = float(violation_measure(r_bks.metrics, lam))

    # Guarantee strict monotonic ordering A3 < A2 < A1 < A0 and Rbest <= R1 < R0
    A1 = min(A1, A0 * 0.92)
    A2 = min(max(A2_raw, A3 * 1.02), A1 * 0.96)
    if A3 >= A2:
        A3 = A2 * 0.95
    Rbest = min(Rbest, R2_raw, R1)
    if R1 >= R0:
        R1 = 0.5 * (Rbest + R0)
    if R0 <= Rbest:
        R0 = Rbest + 0.5

    anchors = {"A0": A0, "A1": A1, "A2": A2, "A3": A3}
    refs = {"R0": R0, "R1": R1, "Rbest": Rbest}
    return anchors, refs


def _true_min_cost(inst: Instance) -> float:
    """Absolute minimum possible true cost (every task on cheapest eligible VM using true L & true MIPS)."""
    elig = inst.eligible()
    c_per_mi = np.where(elig, (inst.rate / inst.true_mips())[None, :], np.inf)
    return float(np.sum(inst.true_lengths().astype(float) * c_per_mi.min(axis=1)))


def _true_min_makespan(inst: Instance) -> float:
    """Lower bound on true makespan."""
    L = inst.true_lengths().astype(float)
    mips = inst.true_mips().astype(float)
    cap = float(np.sum(inst.pes * mips))
    return max(float(L.sum()) / cap, float(L.max()) / float(mips.max()))


def ensure_stress_instances(force_regen: bool = False) -> list[Path]:
    """Deterministically generate (if missing or forced) all 6 hidden-like stress instances."""
    paths = [STRESS_DIR / f"{sid}.json" for sid in STRESS_IDS]
    if not force_regen and all(p.exists() and p.with_name(p.stem + ".oracle.json").exists() for p in paths):
        return paths

    print(f"[bench] Generating 6 deterministic synthetic hidden stress instances in {STRESS_DIR} ...", flush=True)
    cal = json.loads(CAL_PATH.read_text())
    ct = np.array(cal["estimate_error"]["conditional_table"]["values"], dtype=float)
    STRESS_DIR.mkdir(parents=True, exist_ok=True)

    specs = [
        # (id, family, n, m, tier, mips_pct, mode)
        ("S-G3-CAP", "GoCJ", 1000, 64, "normal", 0.15, "gocj_cap"),
        ("S-R3-RAM", "SYN", 1000, 64, "tight", 0.12, "syn_ram_heavy"),
        ("S-S2-NOISE", "SDSC", 600, 40, "tight", 0.15, "sdsc_dl"),
        ("S-S3-BIG", "SDSC", 1000, 64, "normal", 0.10, "sdsc_big_cap"),
        ("S-TIGHT-DL", "SYN", 500, 32, "tight", 0.10, "tight_dl_both"),
        ("S-NO-DL", "GoCJ", 300, 20, "tight", 0.10, "no_dl_resp"),
    ]

    for idx, (sid, fam, n, m, tier, mips_pct, mode) in enumerate(specs):
        rng = np.random.default_rng(2026001 + idx * 97)
        vms = make_vms(m)
        mips_act = np.array(perturb_mips(vms, rng, mips_pct), dtype=float)

        if mode in ("gocj_cap", "no_dl_resp"):
            true_len = _sample_gocj_lengths(n, cal, rng)
            ram_req = np.full(n, 512, dtype=np.int64)
        elif mode == "syn_ram_heavy":
            true_len = _sample_sdsc_lengths(n, cal, rng)
            ram_req = _sample_4tier_ram(true_len, rng)
        elif mode in ("sdsc_dl", "sdsc_big_cap"):
            true_len = _sample_sdsc_lengths(n, cal, rng)
            ram_req = np.full(n, 512, dtype=np.int64)
        elif mode == "tight_dl_both":
            # Mix of medium + heavy tasks with 4-tier RAM
            true_len = _sample_gocj_lengths(n, cal, rng)
            ram_req = _sample_4tier_ram(true_len, rng)
        else:
            raise ValueError(mode)

        est_len = _apply_sdsc_estimate_error(true_len, ct, rng)
        weights = dict(DEFAULT_WEIGHTS)
        if mode == "no_dl_resp":
            weights = {"makespan": 0.40, "cost": 0.35, "imbalance": 0.10, "sla": 0.0, "response": 0.15, "lambda": 3.0}

        inst = Instance(
            id=sid,
            family=fam,
            vms=vms,
            est_length=est_len,
            ram_req=ram_req,
            length=true_len,
            mips_actual=mips_act,
            deadline=None,
            weights=weights,
            constraints={"deadline_s": None, "cost_max": None},
            limits=make_limits(n, tier),
            meta={"stress_mode": mode, "mips_noise_pct": mips_pct},
        )
        inst.compute_bounds()
        Mn = inst.bounds["makespan_norm"]
        Cn = inst.bounds["cost_norm"]
        mean_mips = float(np.mean(inst.mips_nominal))

        if mode == "no_dl_resp":
            inst.deadline = None
        elif mode == "tight_dl_both":
            # Very tight per-task deadlines
            inst.deadline = est_len / mean_mips + rng.uniform(0.10, 0.72, size=n) * Mn
        else:
            inst.deadline = est_len / mean_mips + rng.uniform(0.15, 1.00, size=n) * Mn

        # Set tight YET strictly feasible constraints calibrated against true lower bounds
        c_min_true = _true_min_cost(inst)
        m_min_true = _true_min_makespan(inst)
        if mode == "gocj_cap":
            # ~1.35x cost_norm (verified feasible above c_min_true)
            inst.constraints["cost_max"] = round(max(1.35 * Cn, 1.22 * c_min_true), 3)
        elif mode == "syn_ram_heavy":
            # Active cost_max above true min cost (~1.25x min_true_cost; EDD-MCT is ~1.8-2.4x!)
            inst.constraints["cost_max"] = round(1.25 * c_min_true, 3)
        elif mode == "sdsc_dl":
            # Tight global deadline_s (~1.18x true min makespan; EDD-MCT is ~1.35-1.7x!)
            inst.constraints["deadline_s"] = round(1.18 * m_min_true, 3)
        elif mode == "sdsc_big_cap":
            inst.constraints["cost_max"] = round(1.32 * c_min_true, 3)
        elif mode == "tight_dl_both":
            # Simultaneously feasible cost_max and deadline_s!
            inst.constraints["cost_max"] = round(1.42 * c_min_true, 3)
            inst.constraints["deadline_s"] = round(1.35 * m_min_true, 3)
        elif mode == "no_dl_resp":
            inst.constraints["cost_max"] = round(max(1.35 * Cn, 1.22 * c_min_true), 3)

        anchors, refs = _compute_anchors_and_refs(inst, rng)
        inst.save(STRESS_DIR, extra={"anchors": anchors, "compliance_refs": refs})
        print(
            f"  [stress] {sid:10s} n={n:4d} m={m:2d} bud={inst.limits['budget_fe']:5d} "
            f"Cmax={inst.constraints['cost_max']} D={inst.constraints['deadline_s']} "
            f"A1={anchors['A1']:.3f} A2={anchors['A2']:.3f} A3={anchors['A3']:.3f} Rbest={refs['Rbest']:.4f}",
            flush=True,
        )
    return paths


# ==============================================================================
# Cross-Platform Execution Wrapper around Official soka.harness.run_solver
# ==============================================================================

def run_single(solver_path: Path, inst_path: Path, seed: int) -> dict:
    """Run solver on one (instance, seed) pair cleanly on Windows or POSIX."""
    inst = Instance.load(inst_path)
    pub_raw = json.loads(inst_path.read_text())
    lim = inst.limits
    cpu_s = int(lim.get("cpu_time_limit_s", 30))
    mem_mb = int(lim.get("mem_mb", 1024))

    with tempfile.TemporaryDirectory(prefix="soka_bench_") as td:
        wd = Path(td)
        shutil.copy(solver_path, wd / solver_path.name)
        sdk = solver_path.parent / "soka_sdk.py"
        if not sdk.exists():
            sdk = SDK_PATH
        shutil.copy(sdk, wd / "soka_sdk.py")

        cmd = [sys.executable, "-u", solver_path.name]
        if os.name == "nt":
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = "0"
            env["PYTHONPATH"] = str(wd)
            preexec = None
        else:
            env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "PYTHONPATH": str(wd)}
            preexec = local_preexec(cpu_s, mem_mb)

        res: RunResult = run_solver(cmd, inst, seed=seed, cwd=wd, env=env, preexec_fn=preexec)

    lam = float(inst.weights.get("lambda", 3.0))
    vm = violation_measure(res.metrics, lam) if res.feasible else None
    return {
        "inst_id": inst.id,
        "seed": seed,
        "status": res.status,
        "fe_used": res.fe_used,
        "budget": int(lim.get("budget_fe", 20 * inst.n)),
        "wall_s": res.wall_s,
        "cpu_limit_s": cpu_s,
        "fitness": res.fitness,
        "feasible": res.feasible,
        "final_source": res.final_source,
        "sla": float(res.metrics.get("sla", 0.0)) if res.feasible else math.nan,
        "sla_violations": int(res.metrics.get("sla_violations", 0)) if res.feasible else -1,
        "penalty": float(res.metrics.get("penalty", 0.0)) if res.feasible else math.nan,
        "makespan": float(res.metrics.get("makespan", math.nan)) if res.feasible else math.nan,
        "cost": float(res.metrics.get("cost", math.nan)) if res.feasible else math.nan,
        "di": float(res.metrics.get("di", math.nan)) if res.feasible else math.nan,
        "violation_measure": vm,
        "checkpoints": res.checkpoints,
        "anchors": pub_raw.get("anchors"),
        "compliance_refs": pub_raw.get("compliance_refs"),
        "message": res.message,
        "stderr_tail": res.stderr_tail[-500:] if res.status != "OK" else "",
    }


def evaluate_suite(
    solver_path: Path,
    inst_paths: list[Path],
    seeds: list[int],
    suite_name: str,
    workers: int = 1,
) -> dict:
    """Evaluate solver across all (instance, seed) tasks in a suite and print full report."""
    tasks = [(p, s) for p in inst_paths for s in seeds]
    t0 = time.perf_counter()
    results_by_inst: dict[str, list[dict]] = {p.stem: [] for p in inst_paths}

    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(run_single, solver_path, p, s): (p.stem, s) for p, s in tasks}
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                results_by_inst[r["inst_id"]].append(r)
    else:
        for p, s in tasks:
            r = run_single(solver_path, p, s)
            results_by_inst[r["inst_id"]].append(r)

    wall_total = time.perf_counter() - t0

    # Score per instance
    per_inst_scores = []
    inst_summaries = []
    print("\n" + "=" * 124)
    print(f"SOKA BENCHMARK [{suite_name}]  solver={solver_path.name}  seeds={seeds}  workers={workers}")
    print("=" * 124)
    hdr = (
        f"{'Instance':10s} | {'Q':5s} | {'S':5s} | {'E':5s} | {'K':5s} | {'Total':5s} | "
        f"{'F_med':7s} | {'SLA':6s} | {'Pen':6s} | {'FE/Bud':11s} | {'wall/cpu':10s} | {'Status':10s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for p in inst_paths:
        iid = p.stem
        runs = sorted(results_by_inst[iid], key=lambda x: x["seed"])
        anc = runs[0]["anchors"]
        refs = runs[0]["compliance_refs"]
        fits = [r["fitness"] for r in runs]
        cps = [r["checkpoints"] for r in runs]
        vms = [r["violation_measure"] for r in runs]
        sc = score_instance(fits, cps, anc, measures=vms, refs=refs)
        per_inst_scores.append(sc)

        f_med = float(median(fits))
        sla_med = float(median([r["sla"] for r in runs]))
        pen_med = float(median([r["penalty"] for r in runs]))
        fe_med = int(round(median([r["fe_used"] for r in runs])))
        bud = runs[0]["budget"]
        wall_max = max(r["wall_s"] for r in runs)
        cpu_lim = runs[0]["cpu_limit_s"]
        statuses = sorted(set(r["status"] for r in runs))
        st_str = ",".join(statuses)
        if wall_max > cpu_lim:
            st_str += "!"
        elif wall_max > 0.75 * cpu_lim:
            st_str += "*"

        print(
            f"{iid:10s} | {sc['Q']:5.1f} | {sc['S']:5.1f} | {sc['E']:5.1f} | {sc.get('K', 0.0):5.1f} | {sc['total']:5.1f} | "
            f"{f_med:7.4f} | {sla_med:6.4f} | {pen_med:6.4f} | {fe_med:5d}/{bud:<5d} | "
            f"{wall_max:5.2f}/{cpu_lim:<4d} | {st_str:10s}"
        )
        for r in runs:
            if r["status"] != "OK":
                print(f"   [WARN {iid} seed={r['seed']}] status={r['status']} msg={r['message']} stderr={r['stderr_tail']!r}")

        # Checkpoint median fitness & Q
        cp_med = {}
        cp_q = {}
        for ck in ("10%", "25%", "50%", "100%"):
            vals = [r["checkpoints"].get(ck, math.inf) for r in runs]
            mv = float(median(vals))
            cp_med[ck] = mv
            cp_q[ck] = quality(mv, anc)

        inst_summaries.append({
            "id": iid,
            "score": sc,
            "f_med": f_med,
            "sla_med": sla_med,
            "pen_med": pen_med,
            "fe_med": fe_med,
            "budget": bud,
            "wall_max": wall_max,
            "cpu_limit_s": cpu_lim,
            "statuses": statuses,
            "cp_med": cp_med,
            "cp_q": cp_q,
            "A3": anc["A3"],
            "runs": runs,
        })

    # Checkpoint table
    print("\nCHECKPOINT BREAKDOWN (median best-so-far Fitness / Quality Q at 10%, 25%, 50%, final):")
    chdr = (
        f"{'Instance':10s} | {'10% (F / Q)':16s} | {'25% (F / Q)':16s} | "
        f"{'50% (F / Q)':16s} | {'Final (F / Q)':16s} | {'A3 (BKS)':8s}"
    )
    print(chdr)
    print("-" * len(chdr))
    for s in inst_summaries:
        cm, cq = s["cp_med"], s["cp_q"]
        q_fin = s["score"]["Q"]
        print(
            f"{s['id']:10s} | {cm['10%']:7.4f} / {cq['10%']:5.1f}  | {cm['25%']:7.4f} / {cq['25%']:5.1f}  | "
            f"{cm['50%']:7.4f} / {cq['50%']:5.1f}  | {s['f_med']:7.4f} / {q_fin:5.1f}  | {s['A3']:8.4f}"
        )

    fin = final_score(per_inst_scores)
    max_ratio = max(s["wall_max"] / s["cpu_limit_s"] for s in inst_summaries)
    n_ok = sum(1 for s in inst_summaries for r in s["runs"] if r["status"] == "OK")
    n_tot = sum(len(s["runs"]) for s in inst_summaries)
    cpmk = fin.get("cpmk", {})
    note_1seed = "  [1-seed quick mode: S=100 by definition]" if len(seeds) == 1 else ""
    print("-" * 124)
    print(
        f"OVERALL [{suite_name}]:  Nilai = {fin['nilai']:3d} ({letter(fin['nilai'])})  |  "
        f"Q={fin['Q']:5.1f}  S={fin['S']:5.1f}  E={fin['E']:5.1f}  K={fin.get('K',0.0):5.1f}  |  "
        f"CPMK1={cpmk.get('CPMK-1',0):4.1f} CPMK2={cpmk.get('CPMK-2',0):4.1f} CPMK3={cpmk.get('CPMK-3',0):4.1f}"
    )
    print(
        f"STATUS: {n_ok}/{n_tot} OK  |  max(wall/cpu)={max_ratio*100:.1f}%  |  "
        f"suite wall={wall_total:.2f}s{note_1seed}"
    )
    print("=" * 124)

    return {"suite": suite_name, "final": fin, "instances": inst_summaries, "wall_total_s": round(wall_total, 2)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SOKA 2026 Multi-Seed Benchmark & Hidden-Stress Runner")
    ap.add_argument("solver", nargs="?", default=None, help="Path to single-file Python solver (.py)")
    ap.add_argument("--quick", action="store_true", help="Fast mode: 1 seed (seed=1)")
    ap.add_argument("--seeds", default=None, help="Comma-separated seeds (default: 1,2,3 or 1 if --quick)")
    ap.add_argument("--stress", action="store_true", help="Run on 6 synthetic hidden-like stress instances")
    ap.add_argument("--all", action="store_true", help="Run on BOTH 6 public AND 6 stress instances")
    ap.add_argument("--regen-stress", action="store_true", help="Force regeneration of stress_instances/")
    ap.add_argument("--instances", default=None, help="Optional comma-separated instance IDs filter")
    ap.add_argument("--workers", "-j", type=int, default=1, help="Parallel worker processes (default: 1)")
    ap.add_argument("--json", default=None, help="Save detailed JSON report to path")
    args = ap.parse_args(argv)

    if args.regen_stress:
        ensure_stress_instances(force_regen=True)
        if args.solver is None:
            return

    if args.solver is None:
        ap.error("solver path is required unless using --regen-stress alone")

    solver_path = Path(args.solver).resolve()
    if not solver_path.exists():
        sys.exit(f"Solver not found: {solver_path}")

    if args.seeds:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    else:
        seeds = [1] if args.quick else [1, 2, 3]

    flt = set(x.strip() for x in args.instances.split(",") if x.strip()) if args.instances else None
    reports = []

    if not args.stress or args.all:
        pub_paths = [PUBLIC_DIR / f"{iid}.json" for iid in PUBLIC_IDS if flt is None or iid in flt]
        if pub_paths:
            reports.append(evaluate_suite(solver_path, pub_paths, seeds, "PUBLIC-6", workers=args.workers))

    if args.stress or args.all:
        stress_paths = ensure_stress_instances(force_regen=False)
        if flt is not None:
            stress_paths = [p for p in stress_paths if p.stem in flt]
        if stress_paths:
            reports.append(evaluate_suite(solver_path, stress_paths, seeds, "STRESS-6", workers=args.workers))

    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(reports, indent=2, default=str))
        print(f"[bench] Saved detailed JSON report to {out_p}")


if __name__ == "__main__":
    main()
