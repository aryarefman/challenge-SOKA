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


