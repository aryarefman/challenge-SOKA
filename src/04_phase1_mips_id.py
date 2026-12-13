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


def _vm_sim_raw(
    ctx: ProblemContext, L: np.ndarray, inv_mj: float, j: int, tlist: list[int]
) -> tuple[float, float, float, float, float, int, float]:
    """Exact single-VM simulation -> (f_lo, f_hi, B_j, cost_j, tard_j, late_j, fin_sum_j)."""
    if not tlist:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0
    pes_j = ctx.pes_list[j]
    rate_j = ctx.rate_list[j]
    dl = ctx.dl_list
    wR = ctx.wR
    ta = 0.0
    la = 0
    fi = 0.0
    if pes_j == 1:
        t = 0.0
        for i in tlist:
            t += float(L[i]) * inv_mj
            if wR > 0.0:
                fi += t
            if dl is not None:
                d = t - dl[i]
                if d > 0.0:
                    ta += d
                    if d > LATE_TOL:
                        la += 1
        return t, t, t, t * rate_j, ta, la, fi
    if pes_j == 2:
        f0 = f1 = 0.0
        for i in tlist:
            e = float(L[i]) * inv_mj
            if f0 <= f1:
                f0 += e
                fn = f0
            else:
                f1 += e
                fn = f1
            if wR > 0.0:
                fi += fn
            if dl is not None:
                d = fn - dl[i]
                if d > 0.0:
                    ta += d
                    if d > LATE_TOL:
                        la += 1
        tot = f0 + f1
        return (f0 if f0 <= f1 else f1), (f1 if f0 <= f1 else f0), 0.5 * tot, tot * rate_j, ta, la, fi
    f = [0.0] * pes_j
    tot = 0.0
    for i in tlist:
        e = float(L[i]) * inv_mj
        tot += e
        k = f.index(min(f))
        f[k] += e
        fn = f[k]
        if wR > 0.0:
            fi += fn
        if dl is not None:
            d = fn - dl[i]
            if d > 0.0:
                ta += d
                if d > LATE_TOL:
                    la += 1
    return min(f), max(f), tot / pes_j, tot * rate_j, ta, la, fi


def _eval_single_vm_scaled(
    ctx: ProblemContext, L: np.ndarray, j: int, tlist_j: list[int], s: float,
    oth: tuple[float, float, float, float, float, float, int, float],
) -> float:
    """Exact O(|tlist_j|) full fitness when VM j has mips = mips_nom[j] * s."""
    max_C_oth, max_B_oth, min_B_oth, sum_B_oth, cost_oth, tard_oth, late_oth, fin_oth = oth
    _, cj, bj, cost_j, tard, late, fin_sum = _vm_sim_raw(ctx, L, 1.0 / (ctx.mips_nom_list[j] * s), j, tlist_j)
    M = cj if cj > max_C_oth else max_C_oth
    bmax = bj if bj > max_B_oth else max_B_oth
    bmin = bj if bj < min_B_oth else min_B_oth
    meanB = (sum_B_oth + bj) / ctx.m
    di = (bmax - bmin) / meanB if meanB > 1e-12 else 0.0
    cost = cost_oth + cost_j
    F = ctx.wM * M / ctx.Mn + ctx.wC * cost / ctx.Cn + ctx.wI * di
    if ctx.wR > 0.0:
        F += ctx.wR * ((fin_oth + fin_sum) / ctx.n) / ctx.Mn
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
    max_C = max_B = sum_B = cost = tard = fin_sum = 0.0
    min_B = math.inf
    late = 0
    for j in range(ctx.m):
        if j == exclude_j:
            continue
        tlist = vm_tasks[j]
        if not tlist:
            if 0.0 < min_B:
                min_B = 0.0
            continue
        _, cj, bj, coj, tdj, ltj, fij = _vm_sim_raw(ctx, L, 1.0 / float(mips[j]), j, tlist)
        cost += coj
        tard += tdj
        late += ltj
        fin_sum += fij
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
    mips_other: np.ndarray | None = None,
) -> tuple[float, float]:
    """Invert s = mips_actual[j] / mips_nom[j] via 22-step monotone bisection.
    Returns (s_hat, sensitivity_span = f(0.85) - f(1.15)).
    """
    m_ref = ctx.mips_nom if mips_other is None else mips_other
    oth = _precompute_other_vms(ctx, L, m_ref, vm_tasks, j)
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
    out_recs: list[tuple[int, list[list[int]], float]] | None = None,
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
            if out_recs is not None:
                out_recs.append((j, vmt, float(f_obs)))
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
                if out_recs is not None:
                    out_recs.append((j, rem_vmt[idx], float(f_obs)))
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
        band_shift[bi + 1] = band_shift[bi]
        br_item = bridge_map.get(bi)
        if br_item is None:
            continue
        _, j_lo, j_hi, vmt_l, vmt_h, idx0 = br_item
        if idx0 + 1 < len(res_rem) and j_lo in s_raw and j_hi in s_raw:
            f_ml, ok_ml = res_rem[idx0]
            f_mh, ok_mh = res_rem[idx0 + 1]
            if ok_ml and ok_mh and f_ml is not None and f_mh is not None and math.isfinite(f_ml) and math.isfinite(f_mh):
                if out_recs is not None:
                    out_recs.append((j_lo, vmt_l, float(f_ml)))
                    out_recs.append((j_hi, vmt_h, float(f_mh)))
                s_ml, sp_l = _invert_vm_mips_bisect(ctx, L_eb, vmt_l, j_lo, f_ml)
                s_mh, sp_h = _invert_vm_mips_bisect(ctx, L_eb, vmt_h, j_hi, f_mh)
                if (
                    sp_l >= 15.0 * quantum_of(f_ml) and sp_h >= 15.0 * quantum_of(f_mh)
                    and 0.57 < s_ml < 1.63 and 0.57 < s_mh < 1.63 and s_raw[j_hi] > 0.4
                ):
                    raw_step = (s_raw[j_lo] / s_raw[j_hi]) / (s_ml / s_mh)
                    rel_mean_shift = raw_step * (band_gmeans[bi + 1] / max(band_gmeans[bi], 1e-6))
                    if 0.88 <= rel_mean_shift <= 1.14:
                        rel_mean_shift = max(0.94, min(1.06, 0.5 * rel_mean_shift + 0.5))
                        band_shift[bi + 1] = max(0.93, min(1.07, band_shift[bi] * rel_mean_shift))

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


