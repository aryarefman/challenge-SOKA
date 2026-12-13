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
            late_tasks: list[tuple[float, int, int]] = []
            for j in range(m):
                if state.vm_late[j] > 0:
                    for lat, u in _scan_vm_late(state.vm_tasks[j], et_vm[j], dl_arr, pes_list[j]):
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
            pair_groups = [(hot_vms, cold_vms), (sla_vms, mod.fastest_vms[:4])]
            if ctx.Cmax and state.tot_cost > 0.96 * ctx.Cmax:
                pair_groups.append(([j for j in reversed(mod.cheapest_vms) if state.vm_tasks[j]][:4], mod.cheapest_vms[:5]))
            for xs, ys in pair_groups:
                for a in xs:
                    for b in ys:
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
    max_late_vms = 12 if is_huge else m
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
        if is_huge and len(late_vms) > max_late_vms:
            # Mix top-8 worst-late VMs with 4 easiest 1-late VMs (captures cheap rescues at 25% less CPU!)
            worst_8 = late_vms[:8]
            w_set = set(worst_8)
            easy_4 = sorted(
                (j for j in late_vms if j not in w_set),
                key=lambda j: (state.vm_late[j], state.vm_tard[j], j),
            )[: (max_late_vms - len(worst_8))]
            scan_vms = worst_8 + easy_4
        else:
            scan_vms = late_vms[:max_late_vms]

        for a in scan_vms:
            if not tg.has_budget(cap_frac) or state.vm_late[a] == 0:
                continue
            ta = state.vm_tasks[a]
            if not ta:
                continue
            et_a = et_vm[a]
            pes_a = pes[a]
            Ba = state.vm_B[a]

            late_u = _scan_vm_late(ta, et_a, dl, pes_a)
            if not late_u:
                continue
            late_set_tmp = {tid for _, tid in late_u}
            ontime_heavy = [(L[tid], tid) for tid in ta if tid not in late_set_tmp and dl[tid] < 0.95 * Ba]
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
            late_u = [
                (0 if et_a[tid] > dl[tid] + LATE_TOL else 1, -lat, tid)
                for lat, tid in _scan_vm_late(ta, et_a, dl, pj)
            ]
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
            if idx_k == 0 and tg.has_budget(k_cap_i):
                _polish_2pe_partitions(sk, tg, k_cap_i, smooth_c_w=0.0)
            record_fn(sk, promote_k1_pure and (idx_k == 0))


