# ==============================================================================
# SECTION 7: Phase 3 — Within-VM Priority, Water-Filling Multi-Start,
#            Incremental VND (N1+N2+N3[1-2]+N4), Iterated Greedy & K-Pareto
# ==============================================================================

def _scan_vm_late(tlist: list[int], et_j: list[float], dl: list[float], pes_j: int) -> list[tuple[float, int]]:
    """Return list of (lateness, tid) for all late tasks (> LATE_TOL) on a VM."""
    out: list[tuple[float, int]] = []
    if pes_j == 1:
        t = 0.0
        for u in tlist:
            t += et_j[u]
            lat = t - dl[u]
            if lat > LATE_TOL:
                out.append((lat, u))
    elif pes_j == 2:
        f0 = f1 = 0.0
        for u in tlist:
            e = et_j[u]
            if f0 <= f1:
                f0 += e
                fn = f0
            else:
                f1 += e
                fn = f1
            lat = fn - dl[u]
            if lat > LATE_TOL:
                out.append((lat, u))
    else:
        fp = [0.0] * pes_j
        for u in tlist:
            kp = fp.index(min(fp))
            fp[kp] += et_j[u]
            lat = fp[kp] - dl[u]
            if lat > LATE_TOL:
                out.append((lat, u))
    return out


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


def _exact_1drop_tard_1pe(
    edd: list[int],
    et_j: list[float],
    dl: list[float],
) -> list[int] | None:
    """Exact O(k) minimum-tardiness 1-PE single-drop order when min late count == 1.

    A task at index d <= first_late is a feasible single drop iff et[edd[d]] >= max_{r>d} lat[r].
    Re-inserting edd[d] right after last_late (rather than the full tail B_j) keeps all trailing
    already-on-time tasks (r > last_late) intact while strictly minimizing tardiness of edd[d].
    """
    k = len(edd)
    if k <= 1:
        return None
    lat = [0.0] * k
    pref = [0.0] * k
    t = 0.0
    first_late = -1
    last_late = -1
    for r in range(k):
        i = edd[r]
        t += et_j[i]
        pref[r] = t
        lv = t - (dl[i] + LATE_TOL)
        lat[r] = lv
        if lv > 0.0:
            if first_late < 0:
                first_late = r
            last_late = r
    if first_late < 0:
        return None
    suf_max = [0.0] * (k + 1)
    mx = 0.0
    for r in range(k - 1, -1, -1):
        if lat[r] > mx:
            mx = lat[r]
        suf_max[r] = mx
    p_ins = pref[last_late]
    best_d = -1
    best_tr = 1e18
    for d in range(first_late + 1):
        i = edd[d]
        if et_j[i] >= suf_max[d + 1] - 1e-12:
            # If d == last_late (unique late task in EDD), it stays at pref[d] (no unnecessary shift!)
            fin_d = pref[d] if d == last_late else p_ins
            tr_d = fin_d - dl[i]
            if tr_d < 0.0:
                tr_d = 0.0
            if tr_d < best_tr - 1e-12:
                best_tr = tr_d
                best_d = d
    if best_d < 0:
        return None
    if best_d == last_late:
        return list(edd)
    return edd[:best_d] + edd[best_d + 1 : last_late + 1] + [edd[best_d]] + edd[last_late + 1 :]


def _exact_2drop_tard_1pe(
    edd: list[int],
    et_j: list[float],
    dl: list[float],
    B_j: float,
) -> list[int] | None:
    """Exact O(k^2) minimum-tardiness 1-PE 2-drop order (both tail permutations) when min late == 2 (k <= 40).

    Places the dropped pair immediately after last_late (preserving any loose trailing anchors)
    and checks both (i1, i2) and (i2, i1) orders to handle clamped max(0, fin - dl) tardiness exactly.
    """
    k = len(edd)
    if k <= 2 or k > 40:
        return None
    t = 0.0
    first_late = -1
    second_late = -1
    last_late = -1
    late0 = 0
    tard0 = 0.0
    p_end = B_j
    for r, i in enumerate(edd):
        t += et_j[i]
        rd = t - dl[i]
        if rd > 0.0:
            tard0 += rd
            if rd > LATE_TOL:
                late0 += 1
                if first_late < 0:
                    first_late = r
                elif second_late < 0:
                    second_late = r
                last_late = r
                p_end = t
    if first_late < 0:
        return None
    if second_late < 0:
        second_late = first_late
    head = edd[: last_late + 1]
    tail_ok = edd[last_late + 1 :]
    kh = len(head)
    if kh == 2:
        h0, h1 = head[0], head[1]
        t01 = max(0.0, et_j[h0] - dl[h0]) + max(0.0, p_end - dl[h1])
        t10 = max(0.0, et_j[h1] - dl[h1]) + max(0.0, p_end - dl[h0])
        return ([h0, h1] if t01 <= t10 else [h1, h0]) + tail_ok
    if kh < 2:
        return None
    best_tard = tard0 if late0 <= 2 else 1e18
    best_pair: tuple[int, int] | None = None
    best_seq: list[int] | None = list(edd) if late0 <= 2 else None
    ks = kh - 1
    for d1 in range(second_late + 1):
        i1 = head[d1]
        sub = head[:d1] + head[d1 + 1 :]
        lat = [0.0] * ks
        ts = 0.0
        fl2 = -1
        sub_late = 0
        sub_tard = 0.0
        for r in range(ks):
            ii = sub[r]
            ts += et_j[ii]
            rd = ts - dl[ii]
            if rd > 0.0:
                sub_tard += rd
            lv = rd - LATE_TOL
            lat[r] = lv
            if lv > 0.0:
                sub_late += 1
                if fl2 < 0:
                    fl2 = r
        if sub_late <= 1:
            # Keeping sub intact (1 early late task or 0 late) + i1 right after head!
            tr_keep = sub_tard + max(0.0, p_end - dl[i1])
            if tr_keep < best_tard - 1e-12:
                best_tard = tr_keep
                best_pair = None
                best_seq = sub + [i1] + tail_ok
        if d1 > first_late or fl2 < 0:
            continue
        suf = [0.0] * (ks + 1)
        mx = 0.0
        for r in range(ks - 1, -1, -1):
            if lat[r] > mx:
                mx = lat[r]
            suf[r] = mx
        e1 = et_j[i1]
        dl1 = dl[i1]
        for d2 in range(fl2 + 1):
            i2 = sub[d2]
            if et_j[i2] >= suf[d2 + 1] - 1e-12:
                e2 = et_j[i2]
                dl2 = dl[i2]
                t12 = max(0.0, (p_end - e2) - dl1) + max(0.0, p_end - dl2)
                t21 = max(0.0, (p_end - e1) - dl2) + max(0.0, p_end - dl1)
                if t12 <= t21:
                    tr, pair_c = t12, (i1, i2)
                else:
                    tr, pair_c = t21, (i2, i1)
                if tr < best_tard - 1e-12:
                    best_tard = tr
                    best_pair = pair_c
                    best_seq = None
    if best_seq is not None:
        return best_seq
    if best_pair is None:
        return None
    a, b = best_pair
    if b < 0:
        return [x for x in head if x != a] + [a] + tail_ok
    return [x for x in head if x != a and x != b] + [a, b] + tail_ok


def _polish_exact_drops(state: TwinState) -> int:
    """Apply exact O(k) 1-drop, O(k^2) 2-drop (1-PE), and top-12 descending-dl 1-drop (2-PE) polish once on elites."""
    ctx = state.ctx
    mod = state.model
    dl = mod.dl_eff_list
    if dl is None:
        return 0
    gains = 0
    for j in range(ctx.m):
        if state.vm_late[j] == 0:
            continue
        tl = state.vm_tasks[j]
        k = len(tl)
        if k <= 1:
            continue
        et_j = mod.et_vm[j]
        pj = ctx.pes_list[j]
        edd = sorted(tl, key=lambda i: (dl[i], et_j[i], i))
        cur_s = (state.vm_C[j], state.vm_B[j], state.vm_cost[j], state.vm_tard[j], state.vm_late[j], state.vm_fin[j])
        best_o = state.eval_1vm_obj(j, cur_s)
        best_ord: list[int] | None = None
        best_s = cur_s
        if pj == 1:
            c1 = _exact_1drop_tard_1pe(edd, et_j, dl)
            if c1 is not None:
                s1 = state.eval_vm(j, c1)
                o1 = state.eval_1vm_obj(j, s1)
                if o1 < best_o - 1e-11:
                    best_o, best_ord, best_s = o1, c1, s1
            elif state.vm_late[j] == 2 and k <= 40:
                c2 = _exact_2drop_tard_1pe(edd, et_j, dl, state.vm_B[j])
                if c2 is not None:
                    s2 = state.eval_vm(j, c2)
                    o2 = state.eval_1vm_obj(j, s2)
                    if o2 < best_o - 1e-11:
                        best_o, best_ord, best_s = o2, c2, s2
        elif pj == 2 and k <= 44:
            drop_idxs = sorted(range(k), key=lambda r: (-dl[edd[r]], -et_j[edd[r]], edd[r]))[: min(k, 12)]
            for dr in drop_idxs:
                cand = edd[:dr] + edd[dr + 1 :] + [edd[dr]]
                sc = state.eval_vm(j, cand)
                oc = state.eval_1vm_obj(j, sc)
                if oc < best_o - 1e-11:
                    best_o, best_ord, best_s = oc, cand, sc
        if best_ord is not None:
            state.commit_1vm(j, best_ord, best_s)
            gains += 1
    return gains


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
    """Direct 2-PE partition optimizer: eliminates 2-PE makespan skew & optimizes 1-PE SLA per core,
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
    """Run direct 2-PE partition-to-priority polish once on bottleneck/skewed/late 2-PE VMs (<25 ms)."""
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

    if full_polish and k <= 64:
        ord_cur = list(best_ord)

        def _check_ord() -> bool:
            nonlocal best_obj, best_ord, best_st, improved
            st = state.eval_vm(j, ord_cur)
            o = _score_1vm(st)
            if o < best_obj - 1e-11:
                best_obj, best_ord, best_st, improved = o, list(ord_cur), st, True
                return True
            return False

        if dl is not None and best_st[4] > 0:
            late_pairs = [(lat, tid) for lat, tid in _scan_vm_late(ord_cur, et_j, dl, pes_j) if et_j[tid] <= dl[tid] + LATE_TOL]
            late_pairs.sort(key=lambda x: -x[0])
            for tid_l in [tid for _, tid in late_pairs[:6]]:
                p_i = ord_cur.index(tid_l)
                if p_i <= 0:
                    continue
                item = ord_cur.pop(p_i)
                best_q = p_i
                qs: tuple[int, ...] | range = (
                    range(p_i) if k <= 40
                    else tuple(sorted({q for q in (0, 1, p_i // 4, p_i // 2, (3 * p_i) // 4) if 0 <= q < p_i}))
                )
                for target_q in qs:
                    if target_q >= len(ord_cur):
                        continue
                    ord_cur.insert(target_q, item)
                    if _check_ord():
                        best_q = target_q
                    ord_cur.pop(target_q)
                ord_cur.insert(best_q, item)
            for _ in range(2):
                changed = False
                for p in range(k - 1):
                    ord_cur[p], ord_cur[p + 1] = ord_cur[p + 1], ord_cur[p]
                    if _check_ord():
                        changed = True
                    else:
                        ord_cur[p], ord_cur[p + 1] = ord_cur[p + 1], ord_cur[p]
                if not changed:
                    break
            for tid in sorted(ord_cur, key=lambda tid: -et_j[tid])[:4]:
                p = ord_cur.index(tid)
                if p >= k - 1:
                    continue
                ord_cur.pop(p)
                ord_cur.append(tid)
                if not _check_ord():
                    ord_cur.pop()
                    ord_cur.insert(p, tid)
        elif pes_j >= 2 and (j == state.max_C_idx or best_st[0] > 0.94 * state.max_C or best_st[0] > 1.01 * bt_j):
            for p in range(max(1, k - 4), k):
                item = ord_cur.pop(p)
                for q in (0, 1, min(2, len(ord_cur))):
                    ord_cur.insert(q, item)
                    if _check_ord():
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
    state: TwinState, i: int, cur_vm: int, vms_by_B: list[int] | None = None, vms_by_C: list[int] | None = None,
) -> list[int]:
    """Smart-filtered <=20 eligible candidate destination VMs for task i (O(m) cached scan)."""
    elig = state.ctx.elig_lists[i]
    if len(elig) <= 20:
        return [j for j in elig if j != cur_vm]
    mod = state.model
    elig_set = state.ctx.elig_sets[i]
    cands: list[int] = []
    seen = {cur_vm}
    src_b = vms_by_B if vms_by_B is not None else sorted(elig, key=state.vm_B.__getitem__)
    src_c = vms_by_C if vms_by_C is not None else sorted(elig, key=state.vm_C.__getitem__)
    for src, lim in ((src_b, 6), (src_c, 5), (mod.cheapest_vms, 5), (mod.fastest_vms, 4)):
        cnt = 0
        for j in src:
            if j in elig_set and j not in seen:
                seen.add(j)
                cands.append(j)
                cnt += 1
                if cnt >= lim:
                    break
    return cands


