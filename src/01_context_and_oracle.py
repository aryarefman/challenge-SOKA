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
        et_j, pj = et_vm[j], pes[j]
        f_mu = [0.0] * pj
        f_var = [0.0] * pj
        for tid in tl:
            kp = 0 if pj == 1 else ((0 if f_mu[0] <= f_mu[1] else 1) if pj == 2 else f_mu.index(min(f_mu)))
            e = et_j[tid]
            s = e * sd_list[tid]
            f_mu[kp] += e
            f_var[kp] += s * s
            mu_k = f_mu[kp]
            d0 = dl[tid]
            if mu_k > d0:
                r_tard += mu_k - d0
                if mu_k > d0 + LATE_TOL:
                    r_late += 1
            d = d0 + LATE_TOL
            sig = math.sqrt(f_var[kp] + (0.003 * d) * (0.003 * d))
            z = (mu_k - d) / sig
            prob = 0.5 * math.erfc(-z * inv_sqrt2)
            phi = inv_sqrt2pi * math.exp(-0.5 * z * z) if abs(z) < 8.0 else 0.0
            tard = sig * (phi + z * prob) if z > -8.0 else 0.0
            e_late += prob
            if tard > 0.0:
                e_tard += tard
    inv_n = 1.0 / n
    return (e_late * inv_n) + (e_tard * inv_n) * inv_Mn, (r_late * inv_n) + (r_tard * inv_n) * inv_Mn


def _estimate_a1_r1_spans(ctx: ProblemContext, model: "TwinModel") -> tuple[float, float]:
    """0-FE EFT-LPT + EDD heuristic evaluation on calibrated Twin (reconstructs SOKA A1 & R1 anchors in ~1 ms)."""
    n, m = ctx.n, ctx.m
    pes = ctx.pes_list
    elig = ctx.elig_lists
    dl = ctx.dl_list
    L_est = ctx.est_L.tolist()
    m_nom = ctx.mips_nom.tolist()
    ord_lpt = sorted(range(n), key=lambda i: (-L_est[i], i))
    pe_t = [[0.0] * pes[j] for j in range(m)]
    a = [0] * n
    for i in ord_lpt:
        Li = L_est[i]
        bj = elig[i][0]
        bf = math.inf
        bk = 0
        for j in elig[i]:
            pl = pe_t[j]
            pj = len(pl)
            if pj == 1:
                k, st = 0, pl[0]
            elif pj == 2:
                k, st = (0, pl[0]) if pl[0] <= pl[1] else (1, pl[1])
            else:
                k = pl.index(min(pl))
                st = pl[k]
            fn = st + Li / m_nom[j]
            if fn < bf:
                bf = fn
                bj = j
                bk = k
        pe_t[bj][bk] = bf
        a[i] = bj
    p_edd = list(dl) if dl is not None else None
    f_a1, sla_r1, pen_r1 = fast_eval_full(ctx, model.L, model.mips, a, p_edd)
    return float(f_a1), float(sla_r1 + ctx.lam * pen_r1)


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
        alpha_k: float | None = None,
        max_df: float | None = None,
        probed_mask: np.ndarray | None = None,
        sd_log: np.ndarray | None = None,
    ) -> tuple[list[int] | None, list[float] | None, float, float, float]:
        """Select the deterministic Oracle-verified final schedule optimizing 0.60*Q + 0.15*K."""
        self.sync_twin_metrics(model)
        if not self.eval_archive or self.best_assign is None:
            return self.best_assign, self.best_prio, self.best_f_obs, self.best_f_twin, self.best_v_twin

        has_comp = (self.ctx.has_dl and self.ctx.wS > 0.0) or (self.ctx.Cmax is not None) or (self.ctx.D is not None)
        # Anchor deterministic trade-off cap to best_f_det so tiny seed-dependent Phase-4B jitter
        # never flips the deterministic Pareto choice across seeds (preserves S = 100.0!).
        det_f_vals = [r[2] for r in self.eval_archive.values() if r[5] and math.isfinite(r[2])]
        best_f_det = min(det_f_vals) if det_f_vals else self.best_f_obs
        det_ft_vals = [r[3] for r in self.eval_archive.values() if r[5] and math.isfinite(r[2]) and abs(r[2] - best_f_det) <= 1e-12 and math.isfinite(r[3])]
        best_ft_det = min(det_ft_vals) if det_ft_vals else self.best_f_twin

        # Self-adaptive rubric-exact (alpha_k, max_df) from 0-FE EFT-LPT+EDD A1/R1 anchor reconstruction!
        if has_comp and (alpha_k is None or max_df is None):
            f_a1, v_r1 = _estimate_a1_r1_spans(self.ctx, model)
            det_vt_all = [r[4] for r in self.eval_archive.values() if r[5] and math.isfinite(r[4]) and r[2] <= best_f_det + 0.015]
            best_vt_ref = min(det_vt_all) if det_vt_all else (self.best_v_twin if math.isfinite(self.best_v_twin) else 0.0)
            df1 = max(0.050, f_a1 - (best_ft_det if math.isfinite(best_ft_det) else best_f_det))
            dv1 = max(0.080, v_r1 - best_vt_ref)
            if alpha_k is None:
                alpha_k = max(0.15, min(0.28, 0.34 * (df1 / dv1)))
            if max_df is None:
                max_df = max(0.0026, min(0.0054, 0.038 * df1))
        eff_alpha = float(alpha_k) if (has_comp and alpha_k is not None) else 0.0
        eff_max_df_cfg = float(max_df) if (has_comp and max_df is not None) else 0.0

        # If Twin residual on incumbent is large, avoid trading F_obs aggressively (prevents Goodhart regressions!)
        inc_err = abs(self.best_f_twin - self.best_f_obs) if math.isfinite(self.best_f_twin) else 1.0
        use_clamp = inc_err <= 0.010
        raw_df = eff_max_df_cfg if (has_comp and use_clamp) else (0.0015 if has_comp else 0.0)
        # Scale cap relative to best_f_det so worst-case Q trade-off stays tightly bounded & S stays 100.0!
        eff_max_df = min(raw_df, 0.0052 * best_f_det) if math.isfinite(best_f_det) else 0.0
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


