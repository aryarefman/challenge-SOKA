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
        self.mu_log_prior = mu_log.copy()
        self.sd_log_prior = sd_log.copy()
        self.mu_log = mu_log.copy()
        self.sd_log = sd_log.copy()
        self.probed = np.zeros(ctx.n, dtype=bool)
        self.probed_count = 0
        self.wave_records: list[tuple[int, list[list[int]], list[int], dict[int, int], float, list[tuple[float | None, bool]]]] = []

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
        min_snr: float = 0.65,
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
        is_reinv: bool = False,
        L_out: np.ndarray | None = None,
        mu_out: np.ndarray | None = None,
        sd_out: np.ndarray | None = None,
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

        def _eval_side(cs: float, bs: float, cp: float, bp: float, cost_add: float, fin_i: float) -> float:
            M = max(max_C_oth, cs, cp)
            bmax = max(max_B_oth, bs, bp)
            bmin = min(min_B_oth, bs, bp)
            meanB = (sum_B_oth + bs + bp) * inv_m
            di = (bmax - bmin) / meanB if meanB > 1e-12 else 0.0
            cost = cost_pre_all + cost_add
            F = wM * M * inv_Mn + wC * cost * inv_Cn + wI * di
            if wR > 0.0:
                F += wR * (fin_pre_all + fin_i) * inv_n_Mn
            if has_dl:
                d = fin_i - dl_i
                t_tot = tard_pre_all + (d if d > 0.0 else 0.0)
                l_tot = late_pre_all + (1 if d > LATE_TOL else 0)
                F += wS * (t_tot * inv_n_Mn + l_tot * inv_n)
            if D and M > D:
                F += lam * (M - D) * inv_D
            if Cmax and cost > Cmax:
                F += lam * (cost - Cmax) * inv_Cmax
            return F

        def _delta_F(L_val: float) -> float:
            ets = L_val * inv_ms
            fin_s = f_lo_s + ets
            F0 = _eval_side(
                fin_s if fin_s > f_hi_s else f_hi_s, B_pre_s + ets * inv_pes_s,
                f_hi_p, B_pre_p, ets * rate_s, fin_s,
            )
            etp = L_val * inv_mp
            fin_p = f_lo_p + etp
            F1 = _eval_side(
                f_hi_s, B_pre_s,
                fin_p if fin_p > f_hi_p else f_hi_p, B_pre_p + etp * inv_pes_p, etp * rate_p, fin_p,
            )
            return F1 - F0

        L_eb_i = float(self.L_eb[i])
        est_i = float(ctx.est_L[i])
        # Wide physical bracket covering both tempered & untempered heavy-tail error ratios [0.06, 5.0]
        lo = max(1.0, min(0.06 * est_i, 0.08 * L_eb_i))
        hi = max(5.0 * est_i, 4.5 * L_eb_i)

        df_eb = _delta_F(L_eb_i)
        df_lo = _delta_F(lo)
        df_hi = _delta_F(hi)

        L_dst = self.L_twin if L_out is None else L_out
        mu_dst = self.mu_log if mu_out is None else mu_out
        sd_dst = self.sd_log if sd_out is None else sd_out

        if not is_reinv and not self.probed[i]:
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
                    L_dst[i] = max(0.20 * est_i, 0.65 * L_cap + 0.35 * L_eb_i)
                    mu_dst[i] = math.log(L_dst[i])
                    sd_dst[i] = min(float(self.sd_log_prior[i]), 0.25)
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
        sigma_mips = (0.005 if is_reinv else 0.014) if mips_noisy else 0.002
        var_meas = (var_q + var_dl) / (slope_log * slope_log) + sigma_mips * sigma_mips

        sd_prior = max(float(self.sd_log_prior[i]), 0.06)
        tau_prior = 1.0 / (sd_prior * sd_prior)
        tau_meas = 1.0 / max(var_meas, 1e-6)
        tau_post = tau_prior + tau_meas
        mu_post = (tau_prior * float(self.mu_log_prior[i]) + tau_meas * math.log(L_inv)) / tau_post
        var_post = 1.0 / tau_post

        # Clamp strictly within wide physical sanity envelope [0.08*est, 4.50*est]
        L_post = math.exp(mu_post + 0.5 * var_post)
        L_post = max(0.08 * est_i, min(4.50 * est_i, L_post))
        L_dst[i] = L_post
        mu_dst[i] = math.log(L_post)
        sd_dst[i] = math.sqrt(var_post)

    def _invert_wave_record(
        self, jp: int, vm_tasks: list[list[int]], batch_tasks: list[int], src_of_task: dict[int, int],
        f_base_obs: float, res_batch: list[tuple[float | None, bool]], L_bg: np.ndarray,
        m_arr: np.ndarray, mips_noisy: bool, is_reinv: bool = False,
        L_out: np.ndarray | None = None, mu_out: np.ndarray | None = None, sd_out: np.ndarray | None = None,
    ) -> None:
        """Invert all differential probes in one wave sub-batch against background (L_bg, m_arr)."""
        ctx = self.ctx
        q_obs = quantum_of(f_base_obs)
        vm_C_b = [0.0] * ctx.m
        vm_B_b = [0.0] * ctx.m
        vm_cost_b = [0.0] * ctx.m
        vm_tard_b = [0.0] * ctx.m
        vm_late_b = [0] * ctx.m
        vm_fin_b = [0.0] * ctx.m
        pre_stats_vm: dict[int, tuple[float, float, float, float, float, int, float]] = {}
        for j in range(ctx.m):
            st_full = _vm_sim_raw(ctx, L_bg, 1.0 / float(m_arr[j]), j, vm_tasks[j])
            vm_C_b[j], vm_B_b[j], vm_cost_b[j], vm_tard_b[j], vm_late_b[j], vm_fin_b[j] = st_full[1:]
            if j == jp:
                pre_stats_vm[j] = st_full
        for t in batch_tasks:
            js = src_of_task[t]
            pre_stats_vm[js] = _vm_sim_raw(ctx, L_bg, 1.0 / float(m_arr[js]), js, vm_tasks[js][:-1])
        tot_B_b = sum(vm_B_b)
        tot_cost_b = sum(vm_cost_b)
        tot_tard_b = sum(vm_tard_b)
        tot_late_b = sum(vm_late_b)
        tot_fin_b = sum(vm_fin_b)
        pre_p = pre_stats_vm[jp]
        for idx, t in enumerate(batch_tasks):
            if 1 + idx >= len(res_batch):
                break
            f_p_obs, ok_p = res_batch[1 + idx]
            if not ok_p or f_p_obs is None or not math.isfinite(f_p_obs):
                continue
            js = src_of_task[t]
            max_C_oth = max_B_oth = 0.0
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
                max_C_oth, max_B_oth, min_B_oth,
                tot_B_b - vm_B_b[js] - vm_B_b[jp], tot_cost_b - vm_cost_b[js] - vm_cost_b[jp],
                tot_tard_b - vm_tard_b[js] - vm_tard_b[jp], tot_late_b - vm_late_b[js] - vm_late_b[jp],
                tot_fin_b - vm_fin_b[js] - vm_fin_b[jp],
            )
            q_eff = max(q_obs, quantum_of(f_p_obs))
            self._invert_task_o1(
                t, js, jp, m_arr, pre_stats_vm[js], pre_p, oth, f_p_obs - f_base_obs, q_eff, mips_noisy,
                is_reinv=is_reinv, L_out=L_out, mu_out=mu_out, sd_out=sd_out,
            )

    def run_wave(
        self, tracker: OracleTracker, tg: TimeGuard, mips_hat: np.ndarray, B_target: np.ndarray,
        mips_noisy: bool, max_fe: int, cap_frac: float = 0.30, focus_tasks: set[int] | None = None,
        anchor_sol: tuple[list[int], list[float], float] | None = None, high_ram_first: bool = False,
        min_snr: float | None = None,
    ) -> int:
        """Run one wave of interference-free differential task-length probing."""
        ctx = self.ctx
        if max_fe < 3 or tracker.remaining < 3 or not tg.has_budget(cap_frac):
            return 0

        q_floor = 0.001
        eff_snr = (1.5 if mips_noisy else 3.2) if min_snr is None else float(min_snr)
        queue = self.plan_voi_tasks(mips_hat, q_floor=q_floor, min_snr=eff_snr, focus_tasks=focus_tasks)
        if not queue:
            return 0

        max_tasks = max(1, int(max_fe * 0.92))
        selected = queue[:max_tasks]
        by_group: dict[tuple, list[int]] = {}
        grp_voi: dict[tuple, float] = {}
        for i, gk, _ in selected:
            by_group.setdefault(gk, []).append(i)
            grp_voi[gk] = grp_voi.get(gk, 0.0) + float(self.L_twin[i]) * max(float(self.sd_log[i]), 0.08)
        if high_ram_first:
            ordered_groups = sorted(by_group.keys(), key=lambda gk: (-gk[3], -grp_voi[gk], -gk[0], -gk[1]))
        else:
            ordered_groups = sorted(by_group.keys(), key=lambda gk: (gk[3], gk[0], gk[1]))

        fe_start = tracker.used
        fe_limit = min(tracker.used + max_fe, tracker.budget)
        dl_all = ctx.dl_list

        def _pack_vmt(vmt: list[list[int]]) -> tuple[list[int], list[float]]:
            aa, pp = [0] * ctx.n, [0.0] * ctx.n
            for jj, tl in enumerate(vmt):
                for rr, tt in enumerate(tl):
                    aa[tt], pp[tt] = jj, float(rr)
            return aa, pp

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

            # Interference-free 1-task-per-src parallel probing (1 sub-batch per IPC so every
            # completed sub-batch immediately sharpens L_twin ballast for the next sub-batch!).
            pos = 0
            while pos < len(tasks_g) and tracker.used < fe_limit - 1 and tg.has_budget(cap_frac):
                rem_wave = fe_limit - tracker.used
                b = min(len(srcs), len(tasks_g) - pos, rem_wave - 1, 60)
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

                if ctx.has_dl and dl_all is not None:
                    for j in range(ctx.m):
                        if ctx.pes_list[j] == 1 and len(vm_tasks[j]) > 1:
                            vm_tasks[j].sort(key=lambda t: (dl_all[t], t))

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

                sols_batch: list[tuple[list[int], list[float]]] = [(a_base, p_base)]
                max_p_jp = float(len(vm_tasks[jp]))
                for t in batch_tasks:
                    a_p = list(a_base)
                    p_p = list(p_base)
                    a_p[t] = jp
                    p_p[t] = max_p_jp
                    sols_batch.append((a_p, p_p))

                res_batch = tracker.eval_batch(sols_batch, update_best=False)
                if not res_batch:
                    continue
                f_base_obs, ok_base = res_batch[0]
                if not ok_base or f_base_obs is None or not math.isfinite(f_base_obs):
                    continue
                self.wave_records.append((jp, vm_tasks, batch_tasks, src_of_task, float(f_base_obs), res_batch))
                self._invert_wave_record(
                    jp, vm_tasks, batch_tasks, src_of_task, float(f_base_obs), res_batch,
                    self.L_twin, mips_hat, mips_noisy,
                )

        # Physics-based zero-FE unprobed scale calibration (ZERO out-of-domain extrapolation!):
        # 1) If probed tasks show near-exact est_length, blend unprobed toward est_length.
        # 2) Otherwise, when an Oracle-evaluated Phase-0 anchor schedule is available and unprobed
        #    tasks carry >= 14% of total work, bisect a single scalar alpha_u on L_eb[U] with
        #    sign-consistency guard against the probed empirical ratio!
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
                        if abs(f_cur_a - f_anc_obs) >= 0.030:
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
                                # Sign-consistency guard: avoid corrupting L_eb[U] from single-schedule bottleneck variance!
                                w_p_eb = float(np.sum(self.L_eb[P]))
                                p_rat = (float(np.sum(self.L_twin[P])) / w_p_eb) if w_p_eb > 0.0 else 1.0
                                sign_clash = (alp_star > 1.02 and p_rat < 0.985) or (alp_star < 0.98 and p_rat > 1.015)
                                if not sign_clash:
                                    w_damp = 0.75 * min(1.0, u_share / 0.25)
                                    alp_eff = max(0.80, min(1.32, w_damp * alp_star + (1.0 - w_damp)))
                                    L_new_u = np.clip(self.L_eb[U] * alp_eff, 0.25 * ctx.est_L[U], 2.2 * ctx.est_L[U])
                                    self.L_twin[U] = L_new_u
                                    self.mu_log[U] = np.log(np.maximum(L_new_u, 1.0))

        return tracker.used - fe_start

    def joint_gauss_seidel_refine(
        self, mips_hat: np.ndarray, mips_noisy: bool,
        mips_recs: list[tuple[int, list[list[int]], float]], n_passes: int = 2,
    ) -> np.ndarray:
        """0-FE Gauge-Pinned Joint Gauss-Seidel fixed-point refinement (L_twin <-> mips_hat)."""
        ctx = self.ctx
        mips_cur = mips_hat.copy()
        if mips_noisy and mips_recs and self.probed_count >= max(20, int(0.35 * ctx.n)):
            for _ in range(max(1, n_passes)):
                s_acc: dict[int, list[float]] = {}
                for jp_m, vmt, fo in mips_recs:
                    cs_chk = [_exact_vm_C(ctx, self.L_twin, mips_cur, j, vmt[j]) for j in range(ctx.m)]
                    oth_c = max((cs_chk[j] for j in range(ctx.m) if j != jp_m), default=0.0)
                    if cs_chk[jp_m] <= 1.12 * oth_c:
                        continue
                    sv, sp = _invert_vm_mips_bisect(ctx, self.L_twin, vmt, jp_m, fo, mips_other=mips_cur)
                    if sp >= 15.0 * quantum_of(fo) and 0.65 < sv < 1.50:
                        s_acc.setdefault(jp_m, []).append(sv)
                if len(s_acc) >= max(2, ctx.m // 2):
                    s_vec = mips_cur / ctx.mips_nom
                    for j, vs in s_acc.items():
                        s_vec[j] = float(np.median(vs))
                    gm = float(np.exp(np.mean(np.log(np.clip(s_vec, 0.5, 2.0)))))
                    s_norm = np.clip(s_vec / max(gm, 1e-6), 0.78, 1.25)
                    mips_cur = ctx.mips_nom * (0.78 * s_norm + 0.22 * (mips_cur / ctx.mips_nom))
                if self.wave_records:
                    L_bg = self.L_twin.copy()
                    L_next, mu_next, sd_next = self.L_twin.copy(), self.mu_log.copy(), self.sd_log.copy()
                    for jp, vm_tasks, batch_tasks, src_of_task, f_base_obs, res_batch in self.wave_records:
                        self._invert_wave_record(
                            jp, vm_tasks, batch_tasks, src_of_task, f_base_obs, res_batch,
                            L_bg, mips_cur, mips_noisy, is_reinv=True,
                            L_out=L_next, mu_out=mu_next, sd_out=sd_next,
                        )
                    self.L_twin, self.mu_log, self.sd_log = L_next, mu_next, sd_next
        return mips_cur


