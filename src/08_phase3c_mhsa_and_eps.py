def _run_homotopy_mhsa(
    base_st: TwinState,
    tg: TimeGuard,
    cap_frac: float,
    wS_target: float,
    dl_m: np.ndarray | None,
    max_iters: int,
    seed: int,
    t_start: float = 0.0020,
    t_end: float = 0.000010,
    wI_warm: float = 0.45,
    wC_warm: float = 1.0,
    warm_frac: float = 0.40,
    reheat: bool = True,
) -> list[TwinState]:
    """Deterministic fixed-iteration Homotopy Moore-Hodgson Simulated Annealing.

    Uses iteration-indexed cooling (frac = it / max_iters) and stdlib random.Random(seed)
    so trajectories are bit-identical across seeds (S = 100.0), with tg.has_budget(cap_frac)
    strictly as a hard safety guard against server CPU limits.

    Move mix: 55% length-matched 1-1 swap, 27% guided hot/late->cold relocate,
              12% 3-way cyclic rotation (a->b->c->a), 6% 1-2 micro-swap.
    Includes exact O(1) lower-bound rejection pre-filter, parallel EDD ordering cache,
    and exact O(k) 1-drop minimum-tardiness evaluation on 1-PE VMs.

    Returns [best_f_st, best_cold_st, par_022_st, par_030_st, par_042_st, best_warm_st]
    cloned onto base_st.model.
    """
    orig_mod = base_st.model
    ctx = base_st.ctx
    m = ctx.m
    n = ctx.n
    if m < 2 or n < 2 or max_iters <= 0 or not tg.has_budget(cap_frac):
        c0 = base_st.clone(orig_mod)
        return [c0, c0, c0, c0, c0, c0]

    has_dl = ctx.has_dl and ctx.wS > 0.0 and orig_mod.dl_eff_list is not None
    wS_eff_m = wS_target if has_dl else 1.0
    lam_m = max(wS_eff_m, 3.0) if (ctx.D or ctx.Cmax) else 1.0
    m_cold = orig_mod.with_weights(wS_eff_m, lam_m, L_dl_margin=dl_m)
    use_warm = warm_frac > 0.0 and ((wI_warm < 0.999 and ctx.wI > 0.0) or abs(wC_warm - 1.0) > 1e-6)
    m_warm = (
        orig_mod.with_custom_weights(
            wM_mult=1.0, wC_mult=wC_warm, wI_mult=wI_warm, wS_mult=wS_eff_m, lam_mult=lam_m, L_dl_margin=dl_m
        )
        if use_warm
        else m_cold
    )
    st = base_st.clone(m_warm if use_warm else m_cold)
    dl_e = m_cold.dl_eff_list
    key_ins = dl_e if ctx.has_dl else (orig_mod.L_list if ctx.wR > 0.0 else None)
    elig_lists = ctx.elig_lists
    elig_rows: list[list[bool]] = ctx.elig_mat.tolist()
    et_vm = orig_mod.et_vm
    cost_vm = orig_mod.cost_vm
    pes_list = ctx.pes_list
    inv_pes = [1.0 / p for p in pes_list]
    inv_Mn = orig_mod.inv_Mn
    inv_Cn = orig_mod.inv_Cn
    inv_n = orig_mod.inv_n
    inv_n_Mn = orig_mod.inv_n_Mn
    wM_s = ctx.wM * inv_Mn
    wC_s = ctx.wC * inv_Cn
    wS_cold = m_cold.wS_eff
    lam_cold = m_cold.lam_eff
    wI_orig = ctx.wI
    wR_orig = ctx.wR
    Cmax = ctx.Cmax
    D_lim = ctx.D
    use_prefilter = wR_orig <= 0.0

    def _build_edd(state_in: TwinState) -> list[list[int]]:
        if key_ins is not None:
            return [sorted(state_in.vm_tasks[j], key=lambda i: (key_ins[i], et_vm[j][i], i)) for j in range(m)]
        return [list(state_in.vm_tasks[j]) for j in range(m)]

    vm_edd = _build_edd(st)

    def _ins_edd_mut(out: list[int], u: int, j: int) -> list[int]:
        if key_ins is None:
            out.append(u)
            return out
        ku = key_ins[u]
        et_j = et_vm[j]
        eu = et_j[u]
        lo, hi = 0, len(out)
        while lo < hi:
            mid = (lo + hi) >> 1
            x = out[mid]
            kx = key_ins[x]
            if kx < ku or (kx == ku and (et_j[x] < eu or (et_j[x] == eu and x < u))):
                lo = mid + 1
            else:
                hi = mid
        out.insert(lo, u)
        return out

    def _ins_edd(edd_j: list[int], u: int, j: int) -> list[int]:
        return _ins_edd_mut(edd_j.copy(), u, j)

    def _del_ins_edd(edd_j: list[int], rem: int, add: int, j: int) -> list[int]:
        return _ins_edd_mut([x for x in edd_j if x != rem], add, j)

    def _eval_vm_mh(j: int, edd: list[int], et_j: list[float], pes_j: int):
        s = st.eval_vm(j, edd)
        if dl_e is not None and s[4] > 0 and pes_j <= 2 and len(edd) > 1:
            if pes_j == 1:
                l2 = _moore_hodgson_1pe(edd, et_j, dl_e, edd_sorted=edd)
            else:
                l2 = _moore_hodgson_2pe(edd, et_j, dl_e, edd_sorted=edd)
            s2 = st.eval_vm(j, l2)
            if s2[4] < s[4] or (s2[4] == s[4] and s2[3] < s[3]):
                return l2, s2
        return edd, s

    late_set = [j for j in range(m) if st.vm_late[j] > 0]

    def _upd_late(j: int, old_l: int, new_l: int) -> None:
        if old_l == 0 and new_l > 0:
            late_set.append(j)
        elif old_l > 0 and new_l == 0:
            try:
                late_set.remove(j)
            except ValueError:
                pass

    def _cur_fsp() -> tuple[float, float, float]:
        M = st.max_C
        cost = st.tot_cost
        meanB = st.tot_B / m
        di = (st.max_B - st.min_B) / meanB if meanB > 1e-12 else 0.0
        F = wM_s * M + wC_s * cost + wI_orig * di
        if wR_orig > 0.0:
            F += wR_orig * st.tot_fin * inv_n_Mn
        sla = 0.0
        if has_dl:
            sla = st.tot_tard * inv_n_Mn + st.tot_late * inv_n
            F += ctx.wS * sla
        pen = 0.0
        if D_lim and M > D_lim:
            pen += (M - D_lim) * orig_mod.inv_D
        if Cmax and cost > Cmax:
            pen += (cost - Cmax) * orig_mod.inv_Cmax
        F += ctx.lam * pen
        return F, sla, pen

    in_warm = use_warm
    cur_obj = st.objective(0.0)
    f0, s0, p0 = _cur_fsp()
    v0 = s0 + ctx.lam * p0
    init_snap = [list(t) for t in st.vm_tasks]
    best_f = f0
    best_f_snap = init_snap
    best_cold_o = f0 + (wS_cold - ctx.wS) * s0 + (lam_cold - ctx.lam) * p0
    best_cold_snap = init_snap
    best_warm_v = v0
    best_warm_snap = init_snap
    p_slopes = (0.22, 0.30, 0.42)
    p_best = [f0 + a * v0 for a in p_slopes]
    p_snaps = [init_snap, init_snap, init_snap]

    def _maybe_record() -> None:
        nonlocal best_f, best_f_snap, best_cold_o, best_cold_snap, best_warm_v, best_warm_snap
        fn, sn, pn = _cur_fsp()
        vn = sn + ctx.lam * pn
        co = fn + (wS_cold - ctx.wS) * sn + (lam_cold - ctx.lam) * pn
        snap: list[list[int]] | None = None
        if co < best_cold_o - 1e-8:
            best_cold_o = co
            snap = [list(t) for t in st.vm_tasks]
            best_cold_snap = snap
        if fn < best_f - 1e-8:
            best_f = fn
            if snap is None:
                snap = [list(t) for t in st.vm_tasks]
            best_f_snap = snap
        if vn < best_warm_v - 1e-7 and fn <= f0 + 0.025 and pn <= p0 + 1e-9:
            best_warm_v = vn
            if snap is None:
                snap = [list(t) for t in st.vm_tasks]
            best_warm_snap = snap
        if fn <= best_f + 0.012:
            for idx_a, alp in enumerate(p_slopes):
                sc = fn + alp * vn
                if sc < p_best[idx_a] - 1e-8:
                    p_best[idx_a] = sc
                    if snap is None:
                        snap = [list(t) for t in st.vm_tasks]
                    p_snaps[idx_a] = snap

    prng = random.Random(seed)
    rrand = prng.random
    rint = prng.randrange
    t_s = max(t_start, 1e-6)
    t_e = max(min(t_end, t_s), 1e-8)
    log_ratio = math.log(t_e / t_s)
    inv_max_it = 1.0 / float(max(1, max_iters))
    t_rh = max(0.16 * t_s, t_e)
    log_rh = math.log(t_e / t_rh)
    T = t_s
    reheated = False

    for it in range(max_iters):
        if (it & 255) == 0:
            if not tg.has_budget(cap_frac):
                break
            frac = it * inv_max_it
            if in_warm and frac >= warm_frac:
                in_warm = False
                st.model = m_cold
                st.ctx = m_cold.ctx
                st.refresh_caches()
                cur_obj = st.objective(0.0)
                late_set = [j for j in range(m) if st.vm_late[j] > 0]
            if reheat and not reheated and frac >= 0.72:
                reheated = True
                st = TwinState(m_cold, best_cold_snap)
                vm_edd = _build_edd(st)
                cur_obj = st.objective(0.0)
                late_set = [j for j in range(m) if st.vm_late[j] > 0]
            if reheated:
                sub_f = min(1.0, (frac - 0.72) / 0.28)
                T = t_rh * math.exp(log_rh * sub_f)
            else:
                T = t_s * math.exp(log_ratio * min(1.0, frac / 0.72 if reheat else frac))
            if (it & 4095) == 0 and it > 0:
                st.refresh_caches()
                cur_obj = st.objective(0.0)
                late_set = [j for j in range(m) if st.vm_late[j] > 0]

        mv = rint(100)
        wI_cur = m_warm.ctx.wI if in_warm else wI_orig
        wC_cur_s = (m_warm.ctx.wC * inv_Cn) if in_warm else wC_s
        inv_meanB = m / max(st.tot_B, 1e-9)
        in_pen = (D_lim is not None and st.max_C > D_lim) or (Cmax is not None and st.tot_cost > Cmax)
        pf_ok = use_prefilter and (not in_pen)

        if mv < 55:
            # 1) Guided length-matched 1-for-1 swap
            r = rint(10)
            if r < 4 and late_set:
                a = late_set[rint(len(late_set))]
            elif r < 6:
                a = st.max_C_idx
            elif r < 8:
                a = st.min_B_idx
            else:
                a = rint(m)
            ta = st.vm_tasks[a]
            na = len(ta)
            if na == 0:
                continue
            u = ta[rint(na)]
            el = elig_lists[u]
            nel = len(el)
            if nel <= 1:
                continue
            b = el[rint(nel)]
            if b == a:
                b = el[(el.index(a) + 1) % nel]
            tb = st.vm_tasks[b]
            nb = len(tb)
            if nb == 0:
                continue
            et_a, et_b = et_vm[a], et_vm[b]
            eu_a = et_a[u]
            tgt = eu_a + 0.45 * ((st.tot_B / m) - st.vm_B[a]) * pes_list[a]
            if tgt < 0.0:
                tgt = 0.0
            best_v = -1
            best_gap = 1e18
            for _ in range(4 if nb >= 4 else nb):
                v = tb[rint(nb)]
                if elig_rows[v][a]:
                    g = abs(et_a[v] - tgt)
                    if g < best_gap:
                        best_gap = g
                        best_v = v
            if best_v < 0:
                continue
            v = best_v
            kind2 = 1

        elif mv < 82:
            # 2) Guided 1-task relocate (hot/late -> coldest of 4 eligible VMs)
            r = rint(10)
            if r < 4 and late_set:
                a = late_set[rint(len(late_set))]
            elif r < 8:
                a = st.max_C_idx if (r & 1) else st.max_B_idx
            else:
                a = rint(m)
            ta = st.vm_tasks[a]
            na = len(ta)
            if na <= 1:
                continue
            u = ta[rint(na)]
            el = elig_lists[u]
            nel = len(el)
            if nel <= 1:
                continue
            b = -1
            bv = 1e18
            for _ in range(4 if nel >= 4 else nel):
                cb = el[rint(nel)]
                if cb != a and st.vm_B[cb] < bv:
                    bv = st.vm_B[cb]
                    b = cb
            if b < 0:
                continue
            et_a, et_b = et_vm[a], et_vm[b]
            kind2 = 2

        elif mv < 89 and m >= 3:
            # 3) 3-way cyclic rotation (a -> b -> c -> a) breaking zero-DI & speed-tier deadlocks
            a = late_set[rint(len(late_set))] if (late_set and rint(2) == 0) else st.max_C_idx
            ta = st.vm_tasks[a]
            if not ta:
                continue
            u = ta[rint(len(ta))]
            elu = elig_lists[u]
            if len(elu) < 2:
                continue
            b = elu[rint(len(elu))]
            if b == a:
                continue
            tb = st.vm_tasks[b]
            if not tb:
                continue
            v = tb[rint(len(tb))]
            elv = elig_lists[v]
            if len(elv) < 3:
                continue
            c = elv[rint(len(elv))]
            if c == a or c == b:
                continue
            tc = st.vm_tasks[c]
            nc = len(tc)
            if nc == 0:
                continue
            et_a = et_vm[a]
            eu_a = et_a[u]
            best_w = -1
            best_g = 1e18
            for _ in range(3 if nc >= 3 else nc):
                w = tc[rint(nc)]
                if elig_rows[w][a]:
                    g = abs(et_a[w] - eu_a)
                    if g < best_g:
                        best_g = g
                        best_w = w
            if best_w < 0:
                continue
            w = best_w
            et_b, et_c = et_vm[b], et_vm[c]
            if pf_ok:
                new_Ba = st.vm_B[a] + (et_a[w] - eu_a) * inv_pes[a]
                new_Bb = st.vm_B[b] + (et_b[u] - et_b[v]) * inv_pes[b]
                new_Bc = st.vm_B[c] + (et_c[v] - et_c[w]) * inv_pes[c]
                hi3 = max(new_Ba, new_Bb, new_Bc)
                lo3 = min(new_Ba, new_Bb, new_Bc)
                d_cost = (
                    (cost_vm[a][w] - cost_vm[a][u])
                    + (cost_vm[b][u] - cost_vm[b][v])
                    + (cost_vm[c][v] - cost_vm[c][w])
                )
                lb_dF = wC_cur_s * d_cost
                if hi3 > st.max_C:
                    lb_dF += wM_s * (hi3 - st.max_C)
                    if D_lim and hi3 > D_lim:
                        lb_dF += lam_cold * (hi3 - D_lim) * orig_mod.inv_D
                if hi3 > st.max_B:
                    lb_dF += wI_cur * (hi3 - st.max_B) * inv_meanB
                if lo3 < st.min_B:
                    lb_dF += wI_cur * (st.min_B - lo3) * inv_meanB
                if Cmax and (st.tot_cost + d_cost) > Cmax:
                    lb_dF += lam_cold * ((st.tot_cost + d_cost) - Cmax) * orig_mod.inv_Cmax
                max_sg = (
                    wS_cold * (
                        (st.vm_late[a] + st.vm_late[b] + st.vm_late[c]) * inv_n
                        + (st.vm_tard[a] + st.vm_tard[b] + st.vm_tard[c]) * inv_n_Mn
                    )
                    if has_dl else 0.0
                )
                if lb_dF - max_sg - 0.004 > 8.5 * T:
                    continue
            ea_new = _del_ins_edd(vm_edd[a], u, w, a)
            eb_new = _del_ins_edd(vm_edd[b], v, u, b)
            ec_new = _del_ins_edd(vm_edd[c], w, v, c)
            la, sa = _eval_vm_mh(a, ea_new, et_a, pes_list[a])
            lb, sb = _eval_vm_mh(b, eb_new, et_b, pes_list[b])
            lc, sc_ = _eval_vm_mh(c, ec_new, et_c, pes_list[c])
            old_ta, old_tb, old_tc = st.vm_tasks[a], st.vm_tasks[b], st.vm_tasks[c]
            old_sa = (st.vm_C[a], st.vm_B[a], st.vm_cost[a], st.vm_tard[a], st.vm_late[a], st.vm_fin[a])
            old_sb = (st.vm_C[b], st.vm_B[b], st.vm_cost[b], st.vm_tard[b], st.vm_late[b], st.vm_fin[b])
            old_sc = (st.vm_C[c], st.vm_B[c], st.vm_cost[c], st.vm_tard[c], st.vm_late[c], st.vm_fin[c])
            old_cache = (
                st.tot_B, st.tot_cost, st.tot_tard, st.tot_late, st.tot_fin,
                st.max_C, st.max_C_idx, st.sec_C, st.sec_C_idx, st.thd_C,
                st.max_B, st.max_B_idx, st.sec_B, st.sec_B_idx, st.thd_B,
                st.min_B, st.min_B_idx, st.sec_min_B, st.sec_min_B_idx, st.thd_min_B,
            )
            st.vm_tasks[a], st.vm_tasks[b], st.vm_tasks[c] = la, lb, lc
            st.vm_C[a], st.vm_B[a], st.vm_cost[a], st.vm_tard[a], st.vm_late[a], st.vm_fin[a] = sa
            st.vm_C[b], st.vm_B[b], st.vm_cost[b], st.vm_tard[b], st.vm_late[b], st.vm_fin[b] = sb
            st.vm_C[c], st.vm_B[c], st.vm_cost[c], st.vm_tard[c], st.vm_late[c], st.vm_fin[c] = sc_
            st.refresh_caches()
            new_o = st.objective(0.0)
            diff = new_o - cur_obj
            if diff <= 0.0 or (diff < 12.0 * T and rrand() < math.exp(-diff / max(T, 1e-10))):
                st.assign[u], st.assign[v], st.assign[w] = b, c, a
                st.dirty_vms.update((a, b, c))
                vm_edd[a], vm_edd[b], vm_edd[c] = ea_new, eb_new, ec_new
                _upd_late(a, old_sa[4], sa[4])
                _upd_late(b, old_sb[4], sb[4])
                _upd_late(c, old_sc[4], sc_[4])
                cur_obj = new_o
                if diff <= 1e-10:
                    _maybe_record()
            else:
                st.vm_tasks[a], st.vm_tasks[b], st.vm_tasks[c] = old_ta, old_tb, old_tc
                st.vm_C[a], st.vm_B[a], st.vm_cost[a], st.vm_tard[a], st.vm_late[a], st.vm_fin[a] = old_sa
                st.vm_C[b], st.vm_B[b], st.vm_cost[b], st.vm_tard[b], st.vm_late[b], st.vm_fin[b] = old_sb
                st.vm_C[c], st.vm_B[c], st.vm_cost[c], st.vm_tard[c], st.vm_late[c], st.vm_fin[c] = old_sc
                (
                    st.tot_B, st.tot_cost, st.tot_tard, st.tot_late, st.tot_fin,
                    st.max_C, st.max_C_idx, st.sec_C, st.sec_C_idx, st.thd_C,
                    st.max_B, st.max_B_idx, st.sec_B, st.sec_B_idx, st.thd_B,
                    st.min_B, st.min_B_idx, st.sec_min_B, st.sec_min_B_idx, st.thd_min_B,
                ) = old_cache
            continue

        else:
            # 4) 1-for-2 micro-swap breaking heavy-tail bin-packing plateaus
            a = st.max_C_idx if rint(2) == 0 else (late_set[rint(len(late_set))] if late_set else rint(m))
            ta = st.vm_tasks[a]
            if not ta:
                continue
            u = ta[rint(len(ta))]
            el = elig_lists[u]
            if len(el) <= 1:
                continue
            b = el[rint(len(el))]
            if b == a:
                continue
            tb = st.vm_tasks[b]
            nb = len(tb)
            if nb < 2:
                continue
            i1 = rint(nb)
            i2 = rint(nb - 1)
            if i2 >= i1:
                i2 += 1
            v1, v2 = tb[i1], tb[i2]
            if not (elig_rows[v1][a] and elig_rows[v2][a]):
                continue
            et_a, et_b = et_vm[a], et_vm[b]
            kind2 = 4

        # Shared inline 2-VM O(1) lower-bound pre-filter + MH eval + Metropolis accept/commit
        if pf_ok:
            if kind2 == 1:
                new_Ba = st.vm_B[a] + (et_a[v] - eu_a) * inv_pes[a]
                new_Bb = st.vm_B[b] + (et_b[u] - et_b[v]) * inv_pes[b]
                d_cost = (cost_vm[a][v] - cost_vm[a][u]) + (cost_vm[b][u] - cost_vm[b][v])
            elif kind2 == 2:
                new_Ba = st.vm_B[a] - et_a[u] * inv_pes[a]
                new_Bb = st.vm_B[b] + et_b[u] * inv_pes[b]
                d_cost = cost_vm[b][u] - cost_vm[a][u]
            else:
                new_Ba = st.vm_B[a] + (et_a[v1] + et_a[v2] - et_a[u]) * inv_pes[a]
                new_Bb = st.vm_B[b] + (et_b[u] - et_b[v1] - et_b[v2]) * inv_pes[b]
                d_cost = (
                    (cost_vm[a][v1] + cost_vm[a][v2] - cost_vm[a][u])
                    + (cost_vm[b][u] - cost_vm[b][v1] - cost_vm[b][v2])
                )
            hi2 = new_Bb if kind2 == 2 else (new_Ba if new_Ba > new_Bb else new_Bb)
            lo2 = new_Ba if kind2 == 2 else (new_Ba if new_Ba < new_Bb else new_Bb)
            lb_dF = wC_cur_s * d_cost
            if hi2 > st.max_C:
                lb_dF += wM_s * (hi2 - st.max_C)
                if D_lim and hi2 > D_lim:
                    lb_dF += lam_cold * (hi2 - D_lim) * orig_mod.inv_D
            if hi2 > st.max_B:
                lb_dF += wI_cur * (hi2 - st.max_B) * inv_meanB
            if lo2 < st.min_B:
                lb_dF += wI_cur * (st.min_B - lo2) * inv_meanB
            if Cmax and (st.tot_cost + d_cost) > Cmax:
                lb_dF += lam_cold * ((st.tot_cost + d_cost) - Cmax) * orig_mod.inv_Cmax
            max_g = 0.0
            if kind2 == 2:
                if a == st.max_C_idx:
                    max_g += wM_s * (st.max_C - st.sec_C)
                if a == st.max_B_idx:
                    max_g += wI_cur * (st.max_B - st.sec_B) * inv_meanB
                if b == st.min_B_idx:
                    max_g += wI_cur * (st.sec_min_B - st.min_B) * inv_meanB
                if has_dl and st.vm_late[a]:
                    max_g += wS_cold * (st.vm_late[a] * inv_n + st.vm_tard[a] * inv_n_Mn)
            else:
                if a == st.max_C_idx or b == st.max_C_idx:
                    max_g += wM_s * (st.max_C - st.thd_C)
                if a == st.max_B_idx or b == st.max_B_idx:
                    max_g += wI_cur * (st.max_B - st.thd_B) * inv_meanB
                if a == st.min_B_idx or b == st.min_B_idx:
                    max_g += wI_cur * (st.thd_min_B - st.min_B) * inv_meanB
                if has_dl and (st.vm_late[a] or st.vm_late[b]):
                    max_g += wS_cold * ((st.vm_late[a] + st.vm_late[b]) * inv_n + (st.vm_tard[a] + st.vm_tard[b]) * inv_n_Mn)
            if lb_dF - max_g - 5e-4 > 9.0 * T:
                continue
        if kind2 == 1:
            ea_new = _del_ins_edd(vm_edd[a], u, v, a)
            eb_new = _del_ins_edd(vm_edd[b], v, u, b)
        elif kind2 == 2:
            ea_new = [x for x in vm_edd[a] if x != u]
            eb_new = _ins_edd(vm_edd[b], u, b)
        else:
            ea_new = _ins_edd_mut(_ins_edd_mut([x for x in vm_edd[a] if x != u], v1, a), v2, a)
            eb_new = _ins_edd_mut([x for x in vm_edd[b] if x != v1 and x != v2], u, b)
        la, sa = _eval_vm_mh(a, ea_new, et_a, pes_list[a])
        lb, sb = _eval_vm_mh(b, eb_new, et_b, pes_list[b])
        new_o = st.eval_2vm_obj(a, b, sa, sb, l2_w=0.0)
        diff = new_o - cur_obj
        if diff <= 0.0 or (diff < 12.0 * T and rrand() < math.exp(-diff / max(T, 1e-10))):
            oa, ob = st.vm_late[a], st.vm_late[b]
            st.commit_2vm(a, b, la, sa, lb, sb)
            vm_edd[a], vm_edd[b] = ea_new, eb_new
            _upd_late(a, oa, sa[4])
            _upd_late(b, ob, sb[4])
            cur_obj = new_o
            if diff <= 1e-10:
                _maybe_record()

    # Materialize distinct snapshots once at end (eliminates hundreds of O(n) clones during SA!)
    snap_cache: dict[int, TwinState] = {}

    def _mat(sn: list[list[int]]) -> TwinState:
        sid = id(sn)
        res = snap_cache.get(sid)
        if res is None:
            res = TwinState(orig_mod, sn)
            snap_cache[sid] = res
            return res
        return res.clone()

    return [
        _mat(best_f_snap),
        _mat(best_cold_snap),
        _mat(p_snaps[0]),
        _mat(p_snaps[1]),
        _mat(p_snaps[2]),
        _mat(best_warm_snap),
    ]


def _run_eps_compress_mhsa(
    deep_st: TwinState,
    orig_mod: TwinModel,
    tg: TimeGuard,
    cap_frac: float,
    dl_m: np.ndarray | None,
    late_cap: int,
    max_iters: int,
    seed: int,
    t_start: float = 0.0019,
    t_end: float = 0.000010,
) -> TwinState:
    """Deterministic epsilon-constraint Iso-SLA MHSA: min exact 1.0x F s.t. tot_late <= late_cap.

    Compresses Makespan, DI, tardiness, and Cost (with explicit expensive->cheap VM move bias)
    straight left onto the low-F wall without surrendering rescued deadlines.
    """
    ctx = orig_mod.ctx
    m = ctx.m
    if m < 2 or ctx.n < 2 or max_iters <= 0 or not tg.has_budget(cap_frac) or not ctx.has_dl or orig_mod.dl_eff_list is None:
        return deep_st.clone(orig_mod)

    lam_m = 3.0 if (ctx.D or ctx.Cmax) else 1.0
    m_rob = orig_mod.with_weights(1.0, lam_m, L_dl_margin=dl_m)
    st = deep_st.clone(m_rob)
    eff_cap = max(int(late_cap), st.tot_late)
    dl_e = m_rob.dl_eff_list
    if dl_e is None:
        return deep_st.clone(orig_mod)
    et_vm = orig_mod.et_vm
    cost_vm = orig_mod.cost_vm
    pes_list = ctx.pes_list
    inv_pes = [1.0 / p for p in pes_list]
    elig_lists = ctx.elig_lists
    elig_rows: list[list[bool]] = ctx.elig_mat.tolist()
    inv_Mn = orig_mod.inv_Mn
    inv_Cn = orig_mod.inv_Cn
    wM_s = ctx.wM * inv_Mn
    wC_s = ctx.wC * inv_Cn
    wI_o = ctx.wI
    Cmax = ctx.Cmax
    D_lim = ctx.D
    lam_c = m_rob.lam_eff
    use_pf = ctx.wR <= 0.0

    # Identify top-third expensive $/MI VMs so 25% of moves actively drain excess cost back to cheap VMs!
    cheap_ord = orig_mod.cheapest_vms
    exp_k = max(1, m // 3)
    exp_vms = cheap_ord[m - exp_k :]
    cmi = [ctx.rate_list[j] / max(orig_mod.mips_list[j], 1e-9) for j in range(m)]
    has_cost_spread = (max(cmi) / max(min(cmi), 1e-12)) > 1.15 and ctx.wC > 0.0

    vm_edd = [sorted(st.vm_tasks[j], key=lambda i: (dl_e[i], et_vm[j][i], i)) for j in range(m)]

    def _ins_mut(out: list[int], u: int, j: int) -> list[int]:
        ku = dl_e[u]
        et_j = et_vm[j]
        eu = et_j[u]
        lo, hi = 0, len(out)
        while lo < hi:
            mid = (lo + hi) >> 1
            x = out[mid]
            kx = dl_e[x]
            if kx < ku or (kx == ku and (et_j[x] < eu or (et_j[x] == eu and x < u))):
                lo = mid + 1
            else:
                hi = mid
        out.insert(lo, u)
        return out

    def _ev(j: int, edd: list[int], et_j: list[float], pj: int):
        s = st.eval_vm(j, edd)
        if s[4] > 0 and pj <= 2 and len(edd) > 1:
            l2 = (
                _moore_hodgson_1pe(edd, et_j, dl_e, edd_sorted=edd)
                if pj == 1
                else _moore_hodgson_2pe(edd, et_j, dl_e, edd_sorted=edd)
            )
            s2 = st.eval_vm(j, l2)
            if s2[4] < s[4] or (s2[4] == s[4] and s2[3] < s[3]):
                return l2, s2
        return edd, s

    cur_obj = st.objective(0.0)
    best_obj = cur_obj
    best_snap = [list(t) for t in st.vm_tasks]
    prng = random.Random(seed)
    rrand = prng.random
    rint = prng.randrange
    t_s = max(t_start, 1e-6)
    t_e = max(min(t_end, t_s), 1e-8)
    log_r = math.log(t_e / t_s)
    inv_it = 1.0 / float(max(1, max_iters))
    T = t_s

    for it in range(max_iters):
        if (it & 255) == 0:
            if not tg.has_budget(cap_frac):
                break
            T = t_s * math.exp(log_r * (it * inv_it))
            if (it & 4095) == 0 and it > 0:
                st.refresh_caches()
                cur_obj = st.objective(0.0)
        mv = rint(100)
        inv_meanB = m / max(st.tot_B, 1e-9)
        pf_ok = use_pf and not ((D_lim is not None and st.max_C > D_lim) or (Cmax is not None and st.tot_cost > Cmax))

        is_reloc = mv < 46
        if is_reloc:
            r = rint(10)
            cost_move = False
            if r < 3:
                a = st.max_C_idx
            elif r < 6:
                a = st.max_B_idx
            elif r < 8 and has_cost_spread:
                a = exp_vms[rint(exp_k)]
                cost_move = True
            else:
                a = rint(m)
            ta = st.vm_tasks[a]
            na = len(ta)
            if na <= 1:
                continue
            u = ta[rint(na)]
            el = elig_lists[u]
            nel = len(el)
            if nel <= 1:
                continue
            if not cost_move and rint(3) == 0 and elig_rows[u][st.min_B_idx] and st.min_B_idx != a:
                b = st.min_B_idx
            else:
                b = -1
                bv = 1e18
                for _ in range(4 if nel >= 4 else nel):
                    cb = el[rint(nel)]
                    if cb != a:
                        sc_b = (cmi[cb] * 1e6 + st.vm_B[cb] * inv_Mn) if cost_move else st.vm_B[cb]
                        if sc_b < bv:
                            bv = sc_b
                            b = cb
                if b < 0:
                    continue
            et_a, et_b = et_vm[a], et_vm[b]
        else:
            r = rint(10)
            if r < 3:
                a = st.max_C_idx
            elif r < 5:
                a = st.min_B_idx
            elif r < 7:
                a = st.max_B_idx
            elif r < 9 and has_cost_spread:
                a = exp_vms[rint(exp_k)]
            else:
                a = rint(m)
            ta = st.vm_tasks[a]
            na = len(ta)
            if na == 0:
                continue
            u = ta[rint(na)]
            el = elig_lists[u]
            nel = len(el)
            if nel <= 1:
                continue
            b = el[rint(nel)]
            if b == a:
                b = el[(el.index(a) + 1) % nel]
            tb = st.vm_tasks[b]
            nb = len(tb)
            if nb == 0:
                continue
            et_a, et_b = et_vm[a], et_vm[b]
            eu_a = et_a[u]
            tgt = eu_a + 0.52 * ((st.tot_B / m) - st.vm_B[a]) * pes_list[a]
            if cmi[a] > cmi[b] * 1.15:
                tgt *= 0.85
            if tgt < 0.0:
                tgt = 0.0
            bv_i = -1
            bg = 1e18
            for _ in range(4 if nb >= 4 else nb):
                v = tb[rint(nb)]
                if elig_rows[v][a]:
                    g = abs(et_a[v] - tgt)
                    if g < bg:
                        bg = g
                        bv_i = v
            if bv_i < 0:
                continue
            v = bv_i

        # Shared inline pre-filter + hard late_cap check + Metropolis accept/commit
        if pf_ok:
            if is_reloc:
                nBa = st.vm_B[a] - et_a[u] * inv_pes[a]
                nBb = st.vm_B[b] + et_b[u] * inv_pes[b]
                hi2, lo2 = nBb, nBa
                dc = cost_vm[b][u] - cost_vm[a][u]
            else:
                nBa = st.vm_B[a] + (et_a[v] - eu_a) * inv_pes[a]
                nBb = st.vm_B[b] + (et_b[u] - et_b[v]) * inv_pes[b]
                hi2 = nBa if nBa > nBb else nBb
                lo2 = nBa if nBa < nBb else nBb
                dc = (cost_vm[a][v] - cost_vm[a][u]) + (cost_vm[b][u] - cost_vm[b][v])
            lb = wC_s * dc
            if hi2 > st.max_C:
                lb += wM_s * (hi2 - st.max_C)
                if D_lim and hi2 > D_lim:
                    lb += lam_c * (hi2 - D_lim) * orig_mod.inv_D
            if hi2 > st.max_B:
                lb += wI_o * (hi2 - st.max_B) * inv_meanB
            if lo2 < st.min_B:
                lb += wI_o * (st.min_B - lo2) * inv_meanB
            if Cmax and (st.tot_cost + dc) > Cmax:
                lb += lam_c * ((st.tot_cost + dc) - Cmax) * orig_mod.inv_Cmax
            mg = 0.0
            if is_reloc:
                if a == st.max_C_idx:
                    mg += wM_s * (st.max_C - st.sec_C)
                if a == st.max_B_idx:
                    mg += wI_o * (st.max_B - st.sec_B) * inv_meanB
                if b == st.min_B_idx:
                    mg += wI_o * (st.sec_min_B - st.min_B) * inv_meanB
                if st.vm_late[a]:
                    mg += m_rob.wS_eff * (st.vm_late[a] * orig_mod.inv_n + st.vm_tard[a] * orig_mod.inv_n_Mn)
            else:
                if a == st.max_C_idx or b == st.max_C_idx:
                    mg += wM_s * (st.max_C - st.thd_C)
                if a == st.max_B_idx or b == st.max_B_idx:
                    mg += wI_o * (st.max_B - st.thd_B) * inv_meanB
                if a == st.min_B_idx or b == st.min_B_idx:
                    mg += wI_o * (st.thd_min_B - st.min_B) * inv_meanB
                if st.vm_late[a] or st.vm_late[b]:
                    mg += m_rob.wS_eff * ((st.vm_late[a] + st.vm_late[b]) * orig_mod.inv_n + (st.vm_tard[a] + st.vm_tard[b]) * orig_mod.inv_n_Mn)
            if lb - mg - 6e-4 > 9.0 * T:
                continue
        if is_reloc:
            ea = [x for x in vm_edd[a] if x != u]
            eb = _ins_mut(vm_edd[b].copy(), u, b)
        else:
            ea = _ins_mut([x for x in vm_edd[a] if x != u], v, a)
            eb = _ins_mut([x for x in vm_edd[b] if x != v], u, b)
        la, sa = _ev(a, ea, et_a, pes_list[a])
        lb_, sb = _ev(b, eb, et_b, pes_list[b])
        if (st.tot_late - st.vm_late[a] - st.vm_late[b] + sa[4] + sb[4]) > eff_cap:
            continue
        new_o = st.eval_2vm_obj(a, b, sa, sb, l2_w=0.0)
        diff = new_o - cur_obj
        if diff <= 0.0 or (diff < 12.0 * T and rrand() < math.exp(-diff / max(T, 1e-10))):
            st.commit_2vm(a, b, la, sa, lb_, sb)
            vm_edd[a], vm_edd[b] = ea, eb
            cur_obj = new_o
            if cur_obj < best_obj - 1e-8:
                best_obj = cur_obj
                best_snap = [list(t) for t in st.vm_tasks]

    out = TwinState(m_rob, best_snap)
    for j in range(m):
        if out.vm_late[j] > 0 or ctx.pes_list[j] >= 2:
            optimize_vm_order(out, j, full_polish=True)
    _polish_exact_drops(out)
    return out.clone(orig_mod)


