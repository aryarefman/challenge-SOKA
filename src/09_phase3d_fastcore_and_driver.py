# ==============================================================================
# SECTION 7B: Core-Decomposed Virtual 1-PE FastCoreState Engine (v8.0)
# ==============================================================================

def _eval_core_edd_fast(
    edd_list: list[int], et_c: list[float], dl_list: list[float], inv_Mn: float, beta: float = 2.0
) -> tuple[float, float, int]:
    """O(k) 1-PE Tardiness-Aware Moore-Hodgson on pre-sorted EDD list -> (C, tard, late)."""
    if not edd_list:
        return 0.0, 0.0, 0
    t = 0.0
    first_late = -1
    for idx, i in enumerate(edd_list):
        t += et_c[i]
        if t > dl_list[i] + LATE_TOL:
            first_late = idx
            break
    if first_late < 0:
        return t, 0.0, 0
    C_tot = t
    for i in edd_list[first_late + 1 :]:
        C_tot += et_c[i]
    heap: list[tuple[float, float, float]] = []
    cur_t = 0.0
    rej: list[tuple[float, float]] = []
    heappush = heapq.heappush
    heappop = heapq.heappop
    for i in edd_list:
        e = et_c[i]
        d = dl_list[i]
        cur_t += e
        tt = (C_tot - d) * inv_Mn
        sc = e / (1.0 + beta * tt) if tt > 0.0 else e
        heappush(heap, (-sc, e, d))
        if cur_t > d + LATE_TOL:
            _, ed, dd = heappop(heap)
            cur_t -= ed
            rej.append((ed, dd))
    if len(rej) > 1:
        rej.sort()
    tard = 0.0
    late = 0
    tt = cur_t
    for e, d in rej:
        tt += e
        ov = tt - d
        if ov > 0.0:
            tard += ov
            if ov > LATE_TOL:
                late += 1
    return C_tot, tard, late


def _build_core_order_exact(
    edd_list: list[int], et_c: list[float], dl_list: list[float] | None, inv_Mn: float, wR: float = 0.0
) -> list[int]:
    """Exact 1-PE core ordering: beta-sweep Moore-Hodgson + exact 1-drop / 2-drop (or SPT if wR>0)."""
    if len(edd_list) <= 1:
        return list(edd_list)
    if dl_list is None:
        if wR > 0.0:
            return sorted(edd_list, key=lambda i: (et_c[i], i))
        return sorted(edd_list, key=lambda i: (-et_c[i], i))
    C_tot = sum(et_c[i] for i in edd_list)

    def _eval_o(o: list[int]) -> tuple[int, float]:
        t = 0.0
        td = 0.0
        lt = 0
        for x in o:
            t += et_c[x]
            ov = t - dl_list[x]
            if ov > 0.0:
                td += ov
                if ov > LATE_TOL:
                    lt += 1
        return lt, td

    best_o = list(edd_list)
    best_lt, best_td = _eval_o(best_o)
    if best_lt == 0:
        return best_o
    best_sc = best_lt + best_td * inv_Mn
    for beta in (0.0, 0.8, 2.0, 4.5, 9.0):
        heap: list[tuple[float, float, int]] = []
        ct = 0.0
        rej: list[int] = []
        for i in edd_list:
            e = et_c[i]
            d = dl_list[i]
            ct += e
            tt = max(0.0, (C_tot - d) * inv_Mn)
            heapq.heappush(heap, (-(e / (1.0 + beta * tt)), e, i))
            if ct > d + LATE_TOL:
                _, ed, di = heapq.heappop(heap)
                ct -= ed
                rej.append(di)
        rs = set(rej)
        o2 = [i for i in edd_list if i not in rs] + sorted(rej, key=lambda i: (et_c[i], -dl_list[i], i))
        lt2, td2 = _eval_o(o2)
        sc2 = lt2 + td2 * inv_Mn
        if sc2 < best_sc - 1e-12:
            best_sc = sc2
            best_o = o2
            best_lt, best_td = lt2, td2
    if best_lt <= 2 and len(edd_list) <= 48:
        o1 = _exact_1drop_tard_1pe(edd_list, et_c, dl_list)
        if o1 is not None:
            lt1, td1 = _eval_o(o1)
            sc1 = lt1 + td1 * inv_Mn
            if sc1 < best_sc - 1e-12:
                best_sc = sc1
                best_o = o1
                best_lt, best_td = lt1, td1
        if best_lt == 2 and len(edd_list) <= 36:
            o2 = _exact_2drop_tard_1pe(edd_list, et_c, dl_list, C_tot)
            if o2 is not None:
                lt2, td2 = _eval_o(o2)
                sc2 = lt2 + td2 * inv_Mn
                if sc2 < best_sc - 1e-12:
                    best_sc = sc2
                    best_o = o2
                    best_lt, best_td = lt2, td2
    return best_o


class FastCoreState:
    """Core-Decomposed Virtual 1-PE State for high-speed (~50k moves/s) SA & Pareto search."""

    def __init__(
        self,
        ctx: ProblemContext,
        L: np.ndarray,
        mips: np.ndarray,
        dl_eff: list[float] | None = None,
    ):
        self.ctx = ctx
        self.n = ctx.n
        self.m = ctx.m
        self.L = np.asarray(L, dtype=np.float64)
        self.L_list = self.L.tolist()
        self.mips = np.asarray(mips, dtype=np.float64)
        self.has_dl = ctx.has_dl and ctx.wS > 0.0
        self.has_wR = (not self.has_dl) and ctx.wR > 0.0
        self.dl_list: list[float] | None = (
            list(dl_eff) if dl_eff is not None else (list(ctx.dl_list) if ctx.has_dl and ctx.dl_list is not None else None)
        )
        self.inv_Mn = 1.0 / ctx.Mn
        self.inv_Cn = 1.0 / ctx.Cn
        self.inv_n = 1.0 / ctx.n
        self.inv_n_Mn = 1.0 / (ctx.n * ctx.Mn)
        self.inv_D = (1.0 / ctx.D) if ctx.D else 0.0
        self.inv_Cmax = (1.0 / ctx.Cmax) if ctx.Cmax else 0.0

        self.core_vm: list[int] = []
        self.vm_cores: list[tuple[int, ...]] = []
        self.et_core: list[list[float]] = []
        for j in range(ctx.m):
            p_j = ctx.pes_list[j]
            cs: list[int] = []
            inv_mj = 1.0 / float(self.mips[j])
            et_j = [x * inv_mj for x in self.L_list]
            for _ in range(p_j):
                c = len(self.core_vm)
                cs.append(c)
                self.core_vm.append(j)
                self.et_core.append(et_j)
            self.vm_cores.append(tuple(cs))
        self.K = len(self.core_vm)
        self.multi_core_vms = [j for j in range(ctx.m) if len(self.vm_cores[j]) >= 2]
        self.vm_is_2pe = [len(cs) == 2 for cs in self.vm_cores]
        self.vm_c0 = [cs[0] for cs in self.vm_cores]
        self.vm_c1 = [cs[1] if len(cs) >= 2 else -1 for cs in self.vm_cores]

        if self.has_dl and self.dl_list is not None:
            order_edd = sorted(range(ctx.n), key=lambda i: (self.dl_list[i], i))
        elif self.has_wR:
            order_edd = sorted(range(ctx.n), key=lambda i: (self.L_list[i], i))
        else:
            order_edd = list(range(ctx.n))
        self.edd_rank = [0] * ctx.n
        for rk, i in enumerate(order_edd):
            self.edd_rank[i] = rk

        self.elig_cores: list[tuple[int, ...]] = []
        self.elig_core_mat = [[False] * self.K for _ in range(ctx.n)]
        for i in range(ctx.n):
            ec: list[int] = []
            for j in ctx.elig_lists[i]:
                for c in self.vm_cores[j]:
                    ec.append(c)
                    self.elig_core_mat[i][c] = True
            self.elig_cores.append(tuple(ec))

        self.core_tasks: list[list[int]] = [[] for _ in range(self.K)]
        self.core_C = [0.0] * self.K
        self.core_tard = [0.0] * self.K
        self.core_late = [0] * self.K
        self.core_fin = [0.0] * self.K
        self.task_core = [0] * ctx.n
        self.vm_C = [0.0] * ctx.m
        self.vm_B = [0.0] * ctx.m
        self.vm_cost = [0.0] * ctx.m
        self.tot_B = 0.0
        self.tot_cost = 0.0
        self.tot_tard = 0.0
        self.tot_late = 0
        self.tot_fin = 0.0

    def load_from_solution(self, assign: Sequence[int], prio: Sequence[float] | None = None) -> None:
        self.core_tasks = [[] for _ in range(self.K)]
        by_vm: list[list[int]] = [[] for _ in range(self.m)]
        for i in range(self.n):
            by_vm[int(assign[i])].append(i)
        for j in range(self.m):
            tl = by_vm[j]
            if not tl:
                continue
            if prio is not None and len(tl) > 1:
                tl.sort(key=lambda i: (prio[i], i))
            cs = self.vm_cores[j]
            if len(cs) == 1:
                self.core_tasks[cs[0]] = sorted(tl, key=lambda i: self.edd_rank[i])
            else:
                f = [0.0] * len(cs)
                inv_m = 1.0 / float(self.mips[j])
                for i in tl:
                    r = f.index(min(f))
                    f[r] += self.L_list[i] * inv_m
                    self.core_tasks[cs[r]].append(i)
                for c in cs:
                    self.core_tasks[c].sort(key=lambda i: self.edd_rank[i])
        self._recompute_all()

    def _recompute_all(self) -> None:
        self.tot_B = 0.0
        self.tot_cost = 0.0
        self.tot_tard = 0.0
        self.tot_late = 0
        self.tot_fin = 0.0
        for c in range(self.K):
            tl = self.core_tasks[c]
            for i in tl:
                self.task_core[i] = c
            et_c = self.et_core[c]
            if self.has_dl and self.dl_list is not None:
                C, td, lt = _eval_core_edd_fast(tl, et_c, self.dl_list, self.inv_Mn)
                fi = 0.0
            elif self.has_wR:
                C = 0.0
                fi = 0.0
                td = 0.0
                lt = 0
                for i in tl:
                    C += et_c[i]
                    fi += C
            else:
                C = sum(et_c[i] for i in tl)
                td = 0.0
                lt = 0
                fi = 0.0
            self.core_C[c] = C
            self.core_tard[c] = td
            self.core_late[c] = lt
            self.core_fin[c] = fi
            self.tot_tard += td
            self.tot_late += lt
            self.tot_fin += fi
        for j in range(self.m):
            cs = self.vm_cores[j]
            if len(cs) == 1:
                cc = self.core_C[cs[0]]
                self.vm_C[j] = cc
                self.vm_B[j] = cc
                self.vm_cost[j] = cc * self.ctx.rate_list[j]
            elif len(cs) == 2:
                a0 = self.core_C[cs[0]]
                a1 = self.core_C[cs[1]]
                self.vm_C[j] = a0 if a0 >= a1 else a1
                self.vm_B[j] = 0.5 * (a0 + a1)
                self.vm_cost[j] = (a0 + a1) * self.ctx.rate_list[j]
            else:
                mx = 0.0
                sm = 0.0
                for c in cs:
                    cc = self.core_C[c]
                    if cc > mx:
                        mx = cc
                    sm += cc
                self.vm_C[j] = mx
                self.vm_B[j] = sm / len(cs)
                self.vm_cost[j] = sm * self.ctx.rate_list[j]
            self.tot_B += self.vm_B[j]
            self.tot_cost += self.vm_cost[j]

    def clone(self) -> "FastCoreState":
        st = FastCoreState.__new__(FastCoreState)
        st.__dict__.update(self.__dict__)
        st.core_tasks = [list(tl) for tl in self.core_tasks]
        st.core_C = list(self.core_C)
        st.core_tard = list(self.core_tard)
        st.core_late = list(self.core_late)
        st.core_fin = list(self.core_fin)
        st.task_core = list(self.task_core)
        st.vm_C = list(self.vm_C)
        st.vm_B = list(self.vm_B)
        st.vm_cost = list(self.vm_cost)
        return st

    def exact_F(self) -> float:
        M = max(self.vm_C)
        bmax = max(self.vm_B)
        bmin = min(self.vm_B)
        di = (bmax - bmin) / (self.tot_B / self.m) if self.tot_B > 1e-12 else 0.0
        ctx = self.ctx
        F = ctx.wM * M * self.inv_Mn + ctx.wC * self.tot_cost * self.inv_Cn + ctx.wI * di
        if self.has_dl:
            F += ctx.wS * (self.tot_tard * self.inv_n_Mn + self.tot_late * self.inv_n)
        elif self.has_wR:
            F += ctx.wR * self.tot_fin * self.inv_n_Mn
        if ctx.D and M > ctx.D:
            F += ctx.lam * (M - ctx.D) * self.inv_D
        if ctx.Cmax and self.tot_cost > ctx.Cmax:
            F += ctx.lam * (self.tot_cost - ctx.Cmax) * self.inv_Cmax
        return F

    def to_solution(self) -> tuple[list[int], list[float]]:
        """Export to (assign, prio) using exact 1-PE ordering + multi-PE start-time interleaving."""
        assign = [0] * self.n
        prio = [0.0] * self.n
        wR = self.ctx.wR
        for j in range(self.m):
            cs = self.vm_cores[j]
            if len(cs) == 1:
                c0 = cs[0]
                ord0 = _build_core_order_exact(self.core_tasks[c0], self.et_core[c0], self.dl_list, self.inv_Mn, wR=wR)
                for r, i in enumerate(ord0):
                    assign[i] = j
                    prio[i] = float(r)
            else:
                events: list[tuple[float, int, int, int]] = []
                for loc_r, c in enumerate(cs):
                    et_c = self.et_core[c]
                    ord_c = _build_core_order_exact(self.core_tasks[c], et_c, self.dl_list, self.inv_Mn, wR=wR)
                    t = 0.0
                    for pos, i in enumerate(ord_c):
                        events.append((t, loc_r, pos, i))
                        t += et_c[i]
                events.sort()
                for r, (_, _, _, i) in enumerate(events):
                    assign[i] = j
                    prio[i] = float(r)
        return assign, prio


def _run_fast_core_sa(
    state: FastCoreState,
    tg: TimeGuard,
    cap_frac: float,
    max_iters: int,
    seed: int = 2026,
    wS_start: float = 1.0,
    wS_end: float = 1.0,
    wI_start: float = 1.0,
    wI_end: float = 1.0,
    wC_start: float = 1.0,
    wC_end: float = 1.0,
    t_start: float = 0.0020,
    t_end: float = 0.000008,
    late_cap: int | None = None,
    di_target_bias: bool = False,
    out_pareto: list[FastCoreState] | None = None,
) -> tuple[FastCoreState, FastCoreState]:
    """Deterministic Core-Decomposed Virtual 1-PE SA supporting Homotopy & DI-Targeted eps-Constraint."""
    st = state.clone()
    rng = random.Random(seed)
    rint = rng.randrange
    rfloat = rng.random
    ctx = st.ctx
    m = st.m
    K = st.K
    core_vm = st.core_vm
    vm_cores = st.vm_cores
    vm_is_2pe = st.vm_is_2pe
    vm_c0 = st.vm_c0
    vm_c1 = st.vm_c1
    core_tasks = st.core_tasks
    core_C = st.core_C
    core_tard = st.core_tard
    core_late = st.core_late
    core_fin = st.core_fin
    task_core = st.task_core
    vm_C = st.vm_C
    vm_B = st.vm_B
    vm_cost = st.vm_cost
    et_core = st.et_core
    dl_list = st.dl_list
    edd_rank = st.edd_rank
    elig_cores = st.elig_cores
    elig_mat = st.elig_core_mat
    L_list = st.L_list
    has_dl = st.has_dl and dl_list is not None
    has_wR = st.has_wR
    rate_list = ctx.rate_list
    wM_n = ctx.wM * st.inv_Mn
    wC_n = ctx.wC * st.inv_Cn
    wI = ctx.wI
    wS = ctx.wS
    wR_n = ctx.wR * st.inv_n_Mn
    inv_Mn = st.inv_Mn
    inv_n = st.inv_n
    inv_n_Mn = st.inv_n_Mn
    D = ctx.D
    Cmax = ctx.Cmax
    inv_D = st.inv_D
    inv_Cmax = st.inv_Cmax
    lam = ctx.lam
    multi_vms = st.multi_core_vms
    inv_m = 1.0 / m
    eval_c = _eval_core_edd_fast

    tot_B = st.tot_B
    tot_cost = st.tot_cost
    tot_tard = st.tot_tard
    tot_late = st.tot_late
    tot_fin = st.tot_fin
    best_F_true = st.exact_F()
    init_F_true = best_F_true
    best_st = st.clone()
    best_low = (tot_late, best_F_true)
    best_low_st = st.clone()
    track_par = out_pareto is not None and has_dl and wS > 0.0
    par_024_sc = math.inf
    par_034_sc = math.inf
    par_024_st: FastCoreState | None = None
    par_034_st: FastCoreState | None = None

    log_ratio = math.log(max(t_end, 1e-9) / max(t_start, 1e-9))
    inv_it = 1.0 / max(max_iters, 1)
    late_cores = [c for c in range(K) if core_late[c] > 0]
    hot_vm = max(range(m), key=vm_C.__getitem__)
    bmax_vm = max(range(m), key=vm_B.__getitem__)
    bmin_vms = sorted(range(m), key=vm_B.__getitem__)[: max(2, m // 4)]
    wSm = wS_start
    wIm = wI_start
    wCm = wC_start
    temp = t_start
    wC_eff = wC_n * wCm
    wI_eff = wI * wIm
    wS_eff = wS * wSm

    M_cur = max(vm_C)
    bmax_cur = max(vm_B)
    bmin_cur = min(vm_B)
    cur_obj = wM_n * M_cur + wC_eff * tot_cost + wI_eff * ((bmax_cur - bmin_cur) / (tot_B * inv_m) if tot_B > 1e-12 else 0.0)
    if has_dl:
        cur_obj += wS_eff * (tot_tard * inv_n_Mn + tot_late * inv_n)
    elif has_wR:
        cur_obj += wR_n * tot_fin
    if D and M_cur > D:
        cur_obj += lam * (M_cur - D) * inv_D
    if Cmax and tot_cost > Cmax:
        cur_obj += lam * (tot_cost - Cmax) * inv_Cmax

    def _ins(tl: list[int], u: int) -> list[int]:
        rk = edd_rank[u]
        out = tl + [u]
        k = len(tl) - 1
        while k >= 0 and edd_rank[out[k]] > rk:
            out[k + 1] = out[k]
            k -= 1
        out[k + 1] = u
        return out

    def _upd_vm(j: int) -> None:
        if vm_is_2pe[j]:
            a0 = core_C[vm_c0[j]]
            a1 = core_C[vm_c1[j]]
            vm_C[j] = a0 if a0 >= a1 else a1
            vm_B[j] = 0.5 * (a0 + a1)
            vm_cost[j] = (a0 + a1) * rate_list[j]
        else:
            cs = vm_cores[j]
            if len(cs) == 1:
                cc = core_C[cs[0]]
                vm_C[j] = cc
                vm_B[j] = cc
                vm_cost[j] = cc * rate_list[j]
            else:
                mx = 0.0
                sm = 0.0
                for c in cs:
                    cc = core_C[c]
                    if cc > mx:
                        mx = cc
                    sm += cc
                vm_C[j] = mx
                vm_B[j] = sm / len(cs)
                vm_cost[j] = sm * rate_list[j]

    for it in range(max_iters):
        if (it & 255) == 0:
            if (it & 2047) == 0 and it > 0 and not tg.has_budget(cap_frac):
                break
            prog = it * inv_it
            temp = t_start * math.exp(log_ratio * prog)
            wSm = wS_start + (wS_end - wS_start) * prog
            wIm = wI_start + (wI_end - wI_start) * prog
            wCm = wC_start + (wC_end - wC_start) * prog
            wC_eff = wC_n * wCm
            wI_eff = wI * wIm
            wS_eff = wS * wSm
            M_cur = max(vm_C)
            bmax_cur = max(vm_B)
            bmin_cur = min(vm_B)
            cur_obj = wM_n * M_cur + wC_eff * tot_cost + wI_eff * ((bmax_cur - bmin_cur) / (tot_B * inv_m) if tot_B > 1e-12 else 0.0)
            if has_dl:
                cur_obj += wS_eff * (tot_tard * inv_n_Mn + tot_late * inv_n)
            elif has_wR:
                cur_obj += wR_n * tot_fin
            if D and M_cur > D:
                cur_obj += lam * (M_cur - D) * inv_D
            if Cmax and tot_cost > Cmax:
                cur_obj += lam * (tot_cost - Cmax) * inv_Cmax
            late_cores = [c for c in range(K) if core_late[c] > 0]
            hot_vm = max(range(m), key=vm_C.__getitem__)
            bmax_vm = max(range(m), key=vm_B.__getitem__)
            bmin_vms = sorted(range(m), key=vm_B.__getitem__)[: max(2, m // 4)]

        mv = rint(100)
        if mv < 44:
            if di_target_bias and mv < 20:
                cs_h = vm_cores[bmax_vm if mv < 14 else hot_vm]
                c1 = cs_h[rint(len(cs_h))]
                tl1 = core_tasks[c1]
                if not tl1:
                    continue
                u = tl1[rint(len(tl1))]
                jm_d = bmin_vms[rint(len(bmin_vms))]
                if vm_is_2pe[jm_d] and rint(4) < 3:
                    a0_d, a1_d = vm_c0[jm_d], vm_c1[jm_d]
                    c2 = a0_d if core_C[a0_d] <= core_C[a1_d] else a1_d
                else:
                    cs_d = vm_cores[jm_d]
                    c2 = cs_d[rint(len(cs_d))]
                if not elig_mat[u][c2]:
                    ec = elig_cores[u]
                    c2 = ec[rint(len(ec))]
            else:
                if has_dl and late_cores and rint(10) < 5:
                    c1 = late_cores[rint(len(late_cores))]
                elif rint(10) < 4:
                    cs_h = vm_cores[hot_vm]
                    c1 = cs_h[rint(len(cs_h))]
                else:
                    c1 = rint(K)
                tl1 = core_tasks[c1]
                if not tl1:
                    continue
                u = tl1[rint(len(tl1))]
                ec = elig_cores[u]
                if len(ec) <= 1:
                    continue
                c2 = ec[rint(len(ec))]
                j2_t = core_vm[c2]
                if vm_is_2pe[j2_t] and rint(4) < 3:
                    a0_t, a1_t = vm_c0[j2_t], vm_c1[j2_t]
                    c2 = a0_t if core_C[a0_t] <= core_C[a1_t] else a1_t
            if c2 == c1:
                continue
            j1, j2 = core_vm[c1], core_vm[c2]
            nl1 = [x for x in tl1 if x != u]
            nl2 = _ins(core_tasks[c2], u)
            mv_kind = 0

        elif mv < 86:
            if di_target_bias and mv < 54:
                cs_h = vm_cores[bmax_vm]
                c1 = cs_h[rint(len(cs_h))]
            elif has_dl and late_cores and rint(10) < 5:
                c1 = late_cores[rint(len(late_cores))]
            else:
                c1 = rint(K)
            tl1 = core_tasks[c1]
            if not tl1:
                continue
            u = tl1[rint(len(tl1))]
            if di_target_bias and mv < 54:
                jm_d = bmin_vms[rint(len(bmin_vms))]
                cs_d = vm_cores[jm_d]
                c2 = cs_d[rint(len(cs_d))]
                if not elig_mat[u][c2]:
                    ec = elig_cores[u]
                    c2 = ec[rint(len(ec))]
            else:
                ec = elig_cores[u]
                if len(ec) <= 1:
                    continue
                c2 = ec[rint(len(ec))]
            if c2 == c1:
                continue
            tl2 = core_tasks[c2]
            if not tl2:
                continue
            v = tl2[rint(len(tl2))]
            if not elig_mat[v][c1]:
                continue
            if mv >= 68:
                Lu, Lv = L_list[u], L_list[v]
                if Lv < 0.60 * Lu or Lv > 1.65 * Lu:
                    continue
            j1, j2 = core_vm[c1], core_vm[c2]
            nl1 = _ins([x for x in tl1 if x != u], v)
            nl2 = _ins([x for x in tl2 if x != v], u)
            mv_kind = 1

        elif mv < 93 and multi_vms:
            jm = multi_vms[rint(len(multi_vms))]
            cs = vm_cores[jm]
            if len(cs) == 2:
                c1, c2 = cs[0], cs[1]
                if core_C[c2] > core_C[c1]:
                    c1, c2 = c2, c1
            else:
                c1 = max(cs, key=core_C.__getitem__)
                c2 = min(cs, key=core_C.__getitem__)
                if c1 == c2:
                    continue
            tl1 = core_tasks[c1]
            if not tl1:
                continue
            u = tl1[rint(len(tl1))]
            j1 = j2 = jm
            nl1 = [x for x in tl1 if x != u]
            nl2 = _ins(core_tasks[c2], u)
            mv_kind = 2

        else:
            c1 = late_cores[rint(len(late_cores))] if (has_dl and late_cores and rint(2) == 0) else rint(K)
            tl1 = core_tasks[c1]
            if not tl1:
                continue
            u = tl1[rint(len(tl1))]
            ec = elig_cores[u]
            if len(ec) <= 1:
                continue
            c2 = ec[rint(len(ec))]
            if c2 == c1:
                continue
            tl2 = core_tasks[c2]
            if len(tl2) < 2:
                continue
            i1 = rint(len(tl2))
            i2 = rint(len(tl2) - 1)
            if i2 >= i1:
                i2 += 1
            v1, v2 = tl2[i1], tl2[i2]
            if not (elig_mat[v1][c1] and elig_mat[v2][c1]):
                continue
            j1, j2 = core_vm[c1], core_vm[c2]
            nl1 = _ins(_ins([x for x in tl1 if x != u], v1), v2)
            nl2 = _ins([x for x in tl2 if x != v1 and x != v2], u)
            mv_kind = 3

        # Shared inline 2-core evaluation + late_cap filter + VM update + Metropolis accept/rollback
        if has_dl:
            C1, td1, lt1 = eval_c(nl1, et_core[c1], dl_list, inv_Mn)
            C2, td2, lt2 = eval_c(nl2, et_core[c2], dl_list, inv_Mn)
            fi1 = fi2 = 0.0
        elif has_wR:
            et1 = et_core[c1]
            C1 = fi1 = 0.0
            for x in nl1:
                C1 += et1[x]
                fi1 += C1
            et2 = et_core[c2]
            C2 = fi2 = 0.0
            for x in nl2:
                C2 += et2[x]
                fi2 += C2
            td1 = td2 = 0.0
            lt1 = lt2 = 0
        else:
            if mv_kind == 0 or mv_kind == 2:
                C1 = core_C[c1] - et_core[c1][u]
                C2 = core_C[c2] + et_core[c2][u]
            elif mv_kind == 1:
                C1 = core_C[c1] - et_core[c1][u] + et_core[c1][v]
                C2 = core_C[c2] - et_core[c2][v] + et_core[c2][u]
            else:
                C1 = core_C[c1] - et_core[c1][u] + et_core[c1][v1] + et_core[c1][v2]
                C2 = core_C[c2] - et_core[c2][v1] - et_core[c2][v2] + et_core[c2][u]
            td1 = td2 = fi1 = fi2 = 0.0
            lt1 = lt2 = 0
        new_tL = tot_late + (lt1 - core_late[c1]) + (lt2 - core_late[c2])
        if late_cap is not None and new_tL > late_cap and new_tL > tot_late:
            continue
        old_C1_v, old_B1_v, old_co1 = vm_C[j1], vm_B[j1], vm_cost[j1]
        old_C2_v, old_B2_v, old_co2 = vm_C[j2], vm_B[j2], vm_cost[j2]
        old_cC1, old_cC2 = core_C[c1], core_C[c2]
        core_C[c1], core_C[c2] = C1, C2
        if mv_kind == 2:
            vm_C[j1] = (C1 if C1 >= C2 else C2) if len(cs) == 2 else max(core_C[c] for c in cs)
            new_tB, new_tC = tot_B, tot_cost
        elif j1 == j2:
            _upd_vm(j1)
            new_tB, new_tC = tot_B, tot_cost
        else:
            _upd_vm(j1)
            _upd_vm(j2)
            new_tB = tot_B + (vm_B[j1] - old_B1_v) + (vm_B[j2] - old_B2_v)
            new_tC = tot_cost + (vm_cost[j1] - old_co1) + (vm_cost[j2] - old_co2)
        new_tT = tot_tard + (td1 - core_tard[c1]) + (td2 - core_tard[c2])
        new_tF = tot_fin + (fi1 - core_fin[c1]) + (fi2 - core_fin[c2])
        M_n = max(vm_C)
        bmax_n = max(vm_B)
        bmin_n = min(vm_B)
        new_obj = wM_n * M_n + wC_eff * new_tC + wI_eff * ((bmax_n - bmin_n) / (new_tB * inv_m) if new_tB > 1e-12 else 0.0)
        if has_dl:
            new_obj += wS_eff * (new_tT * inv_n_Mn + new_tL * inv_n)
        elif has_wR:
            new_obj += wR_n * new_tF
        if D and M_n > D:
            new_obj += lam * (M_n - D) * inv_D
        if Cmax and new_tC > Cmax:
            new_obj += lam * (new_tC - Cmax) * inv_Cmax
        diff = new_obj - cur_obj
        if diff <= 0.0 or (temp > 1e-12 and rfloat() < math.exp(-diff / temp)):
            core_tasks[c1], core_tasks[c2] = nl1, nl2
            core_tard[c1], core_tard[c2] = td1, td2
            core_late[c1], core_late[c2] = lt1, lt2
            core_fin[c1], core_fin[c2] = fi1, fi2
            task_core[u] = c2
            if mv_kind == 1:
                task_core[v] = c1
            elif mv_kind == 3:
                task_core[v1] = c1
                task_core[v2] = c1
            tot_B, tot_cost, tot_tard, tot_late, tot_fin, cur_obj = new_tB, new_tC, new_tT, new_tL, new_tF, new_obj
        else:
            core_C[c1], core_C[c2] = old_cC1, old_cC2
            vm_C[j1] = old_C1_v
            if mv_kind != 2:
                vm_B[j1], vm_cost[j1] = old_B1_v, old_co1
                if j2 != j1:
                    vm_C[j2], vm_B[j2], vm_cost[j2] = old_C2_v, old_B2_v, old_co2

        if (it & 127) == 127 or it == max_iters - 1:
            st.tot_B = tot_B
            st.tot_cost = tot_cost
            st.tot_tard = tot_tard
            st.tot_late = tot_late
            st.tot_fin = tot_fin
            M_t = max(vm_C)
            bmax_t = max(vm_B)
            bmin_t = min(vm_B)
            ft = wM_n * M_t + wC_n * tot_cost + wI * ((bmax_t - bmin_t) / (tot_B * inv_m) if tot_B > 1e-12 else 0.0)
            sla_t = 0.0
            if has_dl:
                sla_t = tot_tard * inv_n_Mn + tot_late * inv_n
                ft += wS * sla_t
            elif has_wR:
                ft += wR_n * tot_fin
            pen_t = 0.0
            if D and M_t > D:
                pen_t += (M_t - D) * inv_D
            if Cmax and tot_cost > Cmax:
                pen_t += (tot_cost - Cmax) * inv_Cmax
            ft += lam * pen_t
            if (late_cap is None or tot_late <= late_cap) and ft < best_F_true - 1e-8:
                best_F_true = ft
                best_st = st.clone()
            if tot_late < best_low[0] or (tot_late == best_low[0] and ft < best_low[1] - 1e-8):
                best_low = (tot_late, ft)
                best_low_st = st.clone()
            if track_par and ft <= min(init_F_true, best_F_true) + 0.015:
                vt_p = sla_t + lam * pen_t
                sc24 = ft + 0.24 * vt_p
                if sc24 < par_024_sc - 1e-8:
                    par_024_sc = sc24
                    par_024_st = st.clone()
                sc34 = ft + 0.34 * vt_p
                if sc34 < par_034_sc - 1e-8:
                    par_034_sc = sc34
                    par_034_st = st.clone()

    st.tot_B = tot_B
    st.tot_cost = tot_cost
    st.tot_tard = tot_tard
    st.tot_late = tot_late
    st.tot_fin = tot_fin
    if out_pareto is not None:
        if par_024_st is not None:
            out_pareto.append(par_024_st)
        if par_034_st is not None:
            out_pareto.append(par_034_st)
    return best_st, best_low_st


def _eval_elites(
    tracker: OracleTracker, recs: list[tuple[list[int], list[float], float, float]],
    allow_k_tiebreak: bool = False, is_det: bool = True,
) -> None:
    """Evaluate a list of (assign, prio, F_twin, V_twin) elite records in one Oracle batch."""
    if recs and tracker.remaining > 0:
        tracker.eval_batch(
            [(a, p) for a, p, _, _ in recs],
            [(ft, vt) for _, _, ft, vt in recs],
            allow_k_tiebreak=allow_k_tiebreak,
            is_det=is_det,
        )


def _pareto_ladder(
    items: list[tuple[list[int], list[float], float, float]], ref_f: float, df_lims: tuple[float, ...]
) -> list[tuple[list[int], list[float], float, float]]:
    """Stratified Pareto-knee ladder picking top-2 lowest-V solutions inside each dF bucket."""
    ladder: list[tuple[list[int], list[float], float, float]] = []
    for df_lim in df_lims:
        buck = [t for t in items if t[2] <= ref_f + df_lim]
        if buck:
            buck.sort(key=lambda t: (t[3], t[2]))
            ladder.extend(buck[:2])
    return ladder


def _take_unique_recs(
    groups: Sequence[Sequence[tuple[list[int], list[float], float, float]]],
    seen: set[bytes], limit: int,
) -> list[tuple[list[int], list[float], float, float]]:
    """Take up to `limit` unique elite records in group priority order, updating `seen`."""
    out: list[tuple[list[int], list[float], float, float]] = []
    for grp in groups:
        for t in grp:
            if len(out) >= limit:
                return out
            k = sol_key(t[0], t[1])
            if k not in seen:
                seen.add(k)
                out.append(t)
    return out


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
    skip_k_pareto: bool = False,
) -> tuple[list[tuple[list[int], list[float], float, float]], list[tuple[list[int], list[float], float, float]], TwinState]:
    """Full offline Digital-Twin optimization: WF multi-start + VND + MI-Conserving 1-for-k Pack Swap + IG + Active DI-Compression Pull.
    Returns (pure_elites, pareto_elites, best_st).
    """
    # Build all 6 deterministic WF seeds (restores Mode 4 Zero-Skew & Mode 3 Pure-LPT -> locks optimal cp10!)
    seeds = build_wf_seeds(model)
    bal_seed = seeds[0]
    sla_seed = seeds[2] if len(seeds) > 2 else seeds[-1]
    other_seeds = [s for idx_s, s in enumerate(seeds) if idx_s not in (0, 2)]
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

    # Detect partially-probed Wave 1 for lightweight post-pure risk shield (0 CPU stolen from pure_cap!)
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
        and u_share_l >= 0.14
    )

    # Reserve 28% of Phase 3 slice for Active DI-Compression Pull ONLY if Step 4A-bis FastCoreState is not handling K-Pareto
    do_k_p3 = has_k and full_k_sweep and (not skip_k_pareto)
    k_reserve = 0.28 if do_k_p3 else 0.0
    t0 = tg.frac_used()
    rem_slice = max(0.0, cap_frac - t0)
    pure_cap = min(cap_frac - (0.02 if do_k_p3 else 0.0), t0 + (1.0 - k_reserve) * rem_slice)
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

    def _run_ig_track(
        start_st: TwinState, track_cap: float, n_rounds: int, pool: list,
        use_obj: bool, stall_lim: int, do_pack: bool, do_pin: bool, early_stop: bool = False,
    ) -> TwinState:
        nonlocal best_f, best_v, best_st
        cur = start_st
        best_tr = cur.clone()
        best_tr_f, best_tr_v = best_tr.exact_metrics()
        best_tr_obj = best_tr.objective(0.0)
        stalls = total_st = 0
        for r in range(n_rounds):
            if not tg.has_budget(track_cap) or (early_stop and r >= 10 and total_st >= 10):
                break
            ruin_k = min(ctx.m // 2, 3 + (r % 4) + (1 if stalls >= 3 else 0))
            cand = _ig_ruin_recreate(cur, r % 4, ruin_k, rng_det, tg, track_cap)
            vnd_polish(cand, tg, track_cap, max_passes=2, use_l2_decay=False, allow_n3=True, run_sla_swap=(r % 2 == 0), allow_anchor_pin=do_pin)
            if do_pack and (r % 3 == 0) and cand.tot_late > 0 and tg.has_budget(track_cap):
                if exact_pack_swap_sla(cand, tg, track_cap, max_rounds=2, allow_relief=False, l2_w=0.0) > 0:
                    vnd_polish(cand, tg, track_cap, max_passes=1, use_l2_decay=False, allow_n3=True, run_sla_swap=False, allow_anchor_pin=do_pin)
            cand_t = cand.clone(model) if use_obj else cand
            cf, cv = cand_t.exact_metrics()
            if use_obj:
                co = cand.objective(0.0)
                if cf < best_f - 1e-7 or (abs(cf - best_f) <= 1e-7 and cv < best_v - 1e-6):
                    best_f, best_v, best_st = cf, cv, cand_t.clone()
                improved_tr = co < best_tr_obj - 1e-7
                if improved_tr:
                    best_tr_obj = co
            else:
                improved_tr = cf < best_tr_f - 1e-7 or (abs(cf - best_tr_f) <= 1e-7 and cv < best_tr_v - 1e-6)
                if improved_tr:
                    best_tr_f, best_tr_v = cf, cv
            if improved_tr:
                best_tr, cur, stalls, total_st = cand.clone(), cand, 0, 0
                _add_archive(cand_t if use_obj else best_tr, pool)
                if not use_obj and (cf < best_f - 1e-7 or (abs(cf - best_f) <= 1e-7 and cv < best_v - 1e-6)):
                    best_f, best_v, best_st = cf, cv, cand.clone()
            else:
                if cf < (best_f if use_obj else best_tr_f) + 0.008:
                    _add_archive(cand_t, pool)
                stalls += 1
                total_st += 1
                if stalls >= stall_lim:
                    cur = best_tr.clone()
                    stalls = 0
        return best_tr

    # Dual-Track Pure 1.0x (Track A: raw 0.0% twin; Track B: robust 0.70%-margin twin) -> Oracle verifies BOTH before cp10!
    rng_det = np.random.default_rng(202608 + 101 * wave_id)
    ig_cap = pure_cap
    best_rob_st = pre_pack_st.clone()
    if can_pack and dl_m_rob is not None:
        t_ig0 = tg.frac_used()
        track_a_cap = min(ig_cap, t_ig0 + 0.48 * max(0.0, ig_cap - t_ig0))
        ig_half = max(3, max_ig_rounds // 2)

        cur_a = pre_pack_st.clone()
        if cur_a.tot_late > 0 and tg.has_budget(track_a_cap):
            if exact_pack_swap_sla(cur_a, tg, track_a_cap, max_rounds=2, allow_relief=False, l2_w=0.0) > 0 and tg.has_budget(track_a_cap):
                vnd_polish(cur_a, tg, track_a_cap, max_passes=2, use_l2_decay=True, allow_n3=True, run_sla_swap=True)
            _add_archive(cur_a, raw_pure_pool)
            fa, va = cur_a.exact_metrics()
            if fa < best_f - 1e-7 or (abs(fa - best_f) <= 1e-7 and va < best_v - 1e-6):
                best_f, best_v, best_st = fa, va, cur_a.clone()
        _run_ig_track(cur_a, track_a_cap, ig_half, raw_pure_pool, use_obj=False, stall_lim=3, do_pack=True, do_pin=True)

        m_rob_1 = model.with_weights(1.0, 1.0, L_dl_margin=dl_m_rob)
        cur_b = pre_pack_st.clone(m_rob_1)
        if cur_b.tot_late > 0 and tg.has_budget(ig_cap):
            _generalized_speed_tard_swap(cur_b, tg, ig_cap, max_rounds=2)
            if exact_pack_swap_sla(cur_b, tg, ig_cap, max_rounds=3, allow_relief=False, l2_w=0.0) > 0 and tg.has_budget(ig_cap):
                vnd_polish(cur_b, tg, ig_cap, max_passes=3, use_l2_decay=True, allow_n3=True, run_sla_swap=True)
        st_b_true = cur_b.clone(model)
        _add_archive(st_b_true, rob_pure_pool)
        fb, vb = st_b_true.exact_metrics()
        if fb < best_f - 1e-7 or (abs(fb - best_f) <= 1e-7 and vb < best_v - 1e-6):
            best_f, best_v, best_st = fb, vb, st_b_true.clone()
        best_rob_st = _run_ig_track(cur_b, ig_cap, ig_half, rob_pure_pool, use_obj=True, stall_lim=3, do_pack=True, do_pin=True).clone(model)
    else:
        cur_st = best_st.clone()
        if can_pack and cur_st.tot_late > 0 and tg.has_budget(pure_cap):
            if exact_pack_swap_sla(cur_st, tg, pure_cap, max_rounds=3, allow_relief=False, l2_w=0.0) > 0 and tg.has_budget(pure_cap):
                vnd_polish(cur_st, tg, pure_cap, max_passes=3, use_l2_decay=True, allow_n3=True, run_sla_swap=True, allow_anchor_pin=allow_pin)
            _add_archive(cur_st, raw_pure_pool)
            fp, vp = cur_st.exact_metrics()
            if fp < best_f - 1e-7 or (abs(fp - best_f) <= 1e-7 and vp < best_v - 1e-6):
                best_f, best_v, best_st = fp, vp, cur_st.clone()
        _run_ig_track(cur_st, ig_cap, max_ig_rounds, raw_pure_pool, use_obj=False, stall_lim=4, do_pack=can_pack, do_pin=allow_pin, early_stop=True)
        best_rob_st = best_st.clone()

    # Lightweight Wave-1 Risk-Shield Ensemble (proven risk_w=0.85 shields + mild L_cons buffer; zero CPU theft!)
    shield_sols: list[tuple[list[int], list[float], float, float]] = []
    if need_w1_shield and probed_mask is not None and sd_log is not None and tg.has_budget(cap_frac + 0.015):
        sh_cap = min(0.90, cap_frac + 0.015)
        if u_share_l >= 0.18 and int(np.sum(probed_mask)) >= 20:
            sh_specs = [(best_st, 0.85), (pre_pack_st, 0.85)]
            if u_share_l >= 0.28:
                sh_specs.extend([(best_st, 1.60), (pre_pack_st, 1.60)])
            for base_sh, rw_sh in sh_specs:
                if not tg.has_budget(sh_cap):
                    break
                _add_archive(_variance_shield_swap(base_sh, probed_mask, sd_log, tg, sh_cap, risk_w=rw_sh), shield_sols)
            if tg.has_budget(sh_cap):
                unp_m = ~probed_mask
                L_cons = model.L.copy()
                L_cons[unp_m] = model.L[unp_m] * np.exp(0.07 * np.minimum(sd_log[unp_m], 0.40))
                Bt_c, muC_c, muD_c = solve_waterfilling_lp(ctx, L_cons, model.mips, cost_safety=0.992)
                m_cons = TwinModel(ctx, L_cons, model.mips, Bt_c, muC_c, muD_c, L_dl_margin=dl_m_rob)
                sc_cons = build_wf_seeds(m_cons, modes=(0,))[0]
                vnd_polish(sc_cons, tg, sh_cap, max_passes=3, use_l2_decay=True, allow_n3=False, run_sla_swap=True, allow_anchor_pin=False)
                _add_archive(sc_cons.clone(model), shield_sols)
            if ctx.D is not None and tg.has_budget(sh_cap):
                Bt_d, muC_d, muD_d = solve_waterfilling_lp(ctx, model.L, model.mips, cost_safety=0.985, deadline_safety=0.93)
                m_d = TwinModel(ctx, model.L, model.mips, Bt_d, muC_d, muD_d, L_dl_margin=dl_m_rob)
                sc_d = build_wf_seeds(m_d, modes=(0,))[0]
                sc_d = _variance_shield_swap(sc_d.clone(model), probed_mask, sd_log, tg, sh_cap, risk_w=1.20)
                _add_archive(sc_d, shield_sols)

    # Exact 2-PE partition polish on finished pure incumbents (<20 ms -> eliminates residual 2-PE skew!)
    if full_k_sweep and tg.has_budget(cap_frac):
        for s_p2, pool_p2 in ((best_st, raw_pure_pool), (best_rob_st, rob_pure_pool)):
            s2 = s_p2.clone(model)
            if _polish_2pe_partitions(s2, tg, cap_frac, smooth_c_w=0.0) > 0:
                _add_archive(s2, pool_p2)
                f2, v2 = s2.exact_metrics()
                if f2 < best_f - 1e-7 or (abs(f2 - best_f) <= 1e-7 and v2 < best_v - 1e-6):
                    best_f, best_v = f2, v2
                    best_st = s2.clone()

    # 3-Phase Active DI-Compression Pull Pareto K-Optimizer (skipped when v8.0 FastCoreState handles K-Pareto in Step 4A-bis!)
    if do_k_p3 and tg.has_budget(cap_frac):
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

        # Stage 1 (65% of rem_k): Unlock(2.55, 7.8) -> Active DI-Compression Pull(2.2, 2.5) -> Knees(1.0, 1.55)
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
        # Stage 2 (35% of rem_k): Fresh 3.20x SLA-Slack Escape Seed -> L2-Restore(1.0) + Fast-Restore(1.40)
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
    by_pareto = sorted([t for t in items if t[2] <= best_f + 0.022], key=lambda t: (t[2] + 0.28 * t[3], t[3]))
    ladder = _pareto_ladder(items, best_f, (0.0008, 0.0018, 0.0030, 0.0045, 0.0062, 0.0085, 0.0120))

    pure_elites: list[tuple[list[int], list[float], float, float]] = []
    seen_p: set[bytes] = set()
    if need_w1_shield and probed_mask is not None and sd_log is not None and items:
        pure_elites.extend(_take_unique_recs((by_f[:6], shield_sols), seen_p, 100))
        mc_pool = list(by_f[:16]) + [s for s in shield_sols if s not in by_f[:16]]
        mc_vals = _mc_expected_fitness(ctx, model, mc_pool, probed_mask, sd_log, n_pairs=4)
        by_mc = [t for _, t in sorted(zip(mc_vals, mc_pool), key=lambda pair: pair[0])]
        pure_elites.extend(_take_unique_recs((by_mc,), seen_p, 4))
    elif rob_pure_pool and raw_pure_pool:
        for grp_s in (sorted(rob_pure_pool, key=lambda t: (t[2], t[3])), sorted(raw_pure_pool, key=lambda t: (t[2], t[3]))):
            pure_elites.extend(_take_unique_recs((grp_s,), seen_p, 4))
    lim_pure = 14 if need_w1_shield else 10
    if len(pure_elites) < lim_pure:
        pure_elites.extend(_take_unique_recs((by_f[:12],), seen_p, lim_pure - len(pure_elites)))

    pareto_elites = _take_unique_recs((by_pareto[:8], ladder, by_f[8:14]), seen_p, 22)
    return pure_elites, pareto_elites, best_st


