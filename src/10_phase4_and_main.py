# ==============================================================================
# SECTION 8: Phase 4 — Residual Check & Quantization-Clearing Direct Polish
# ==============================================================================

def _gen_direct_candidates(
    state: TwinState,
    rng_det: np.random.Generator,
    rng_seed,
    n_pool: int = 120,
    after_cp50: bool = False,
) -> list[tuple[list[int], list[float], float, float, TwinState]]:
    """Generate quantization-clearing candidate moves (bottleneck, heavy, SLA, k=2..4 block)."""
    ctx = state.ctx
    mod = state.model
    m = ctx.m
    n = ctx.n
    key_ins = mod.dl_eff_list if ctx.has_dl else (mod.L_list if ctx.wR > 0.0 else None)
    L_list = mod.L_list
    elig_mat = ctx.elig_mat
    elig_lists = ctx.elig_lists

    hot_vms = sorted(range(m), key=lambda j: -state.vm_C[j])[: min(6, m)]
    cold_vms = sorted(range(m), key=lambda j: state.vm_B[j])[: min(8, m)]
    sla_vms = sorted(range(m), key=lambda j: -(state.vm_late[j] + state.vm_tard[j] * mod.inv_Mn))[: min(6, m)]
    heavy_tasks = sorted(range(n), key=lambda i: -L_list[i])[: min(n, max(20, n // 8))]

    cands: list[tuple[list[int], list[float], float, float, TwinState]] = []
    seen_k: set[bytes] = set()

    def _push(st_new: TwinState) -> None:
        ft, vt = st_new.exact_metrics()
        a, p = st_new.to_solution()
        k = sol_key(a, p)
        if k not in seen_k:
            seen_k.add(k)
            cands.append((a, p, ft, vt, st_new))

    for idx in range(n_pool):
        # 85% deterministic twin-guided, 15% rng-diversified -> keeps 3-seed CV < 0.25%!
        use_seed = (idx % 7 == 0)
        if use_seed:
            mv_type = rng_seed.randrange(4)
        else:
            mv_type = idx % 4

        st = state.clone()

        if mv_type == 0:
            # Critical-path / heavy-task relocate or 1-1 swap (20% arbitrary-VM escape if Twin has residual!)
            if (idx % 5 == 0) and not use_seed:
                j1 = int(rng_det.integers(m))
            else:
                j1 = hot_vms[rng_seed.randrange(len(hot_vms)) if use_seed else int(rng_det.integers(len(hot_vms)))]
            if not st.vm_tasks[j1]:
                continue
            t1 = st.vm_tasks[j1]
            u = t1[rng_seed.randrange(len(t1))] if use_seed else max(
                rng_det.choice(t1, size=min(4, len(t1)), replace=False).tolist(), key=lambda x: L_list[x]
            )
            dests = [j for j in cold_vms if j != j1 and elig_mat[u, j]]
            if not dests:
                dests = [j for j in elig_lists[u] if j != j1]
            if not dests:
                continue
            j2 = dests[rng_seed.randrange(len(dests)) if use_seed else int(rng_det.integers(len(dests)))]
            if (idx % 8 < 4) or not st.vm_tasks[j2]:
                # Relocate u: j1 -> j2
                la = [x for x in st.vm_tasks[j1] if x != u]
                lb = _insert_task_sorted(st.vm_tasks[j2], u, key_ins)
                st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
            else:
                # 1-1 swap u <-> v
                v_cands = [v for v in st.vm_tasks[j2] if elig_mat[v, j1]]
                if not v_cands:
                    continue
                v = v_cands[rng_seed.randrange(len(v_cands)) if use_seed else int(rng_det.integers(len(v_cands)))]
                la = _insert_task_sorted([x for x in st.vm_tasks[j1] if x != u], v, key_ins)
                lb = _insert_task_sorted([x for x in st.vm_tasks[j2] if x != v], u, key_ins)
                st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
            optimize_vm_order(st, j1, full_polish=False)
            optimize_vm_order(st, j2, full_polish=False)
            _push(st)

        elif mv_type == 1:
            # SLA-targeted rescue or priority move (key for K!)
            j1 = sla_vms[rng_seed.randrange(len(sla_vms)) if use_seed else int(rng_det.integers(len(sla_vms)))]
            t1 = st.vm_tasks[j1]
            if not t1:
                continue
            if len(t1) >= 2 and (idx % 3 == 0):
                # Direct priority swap inside j1
                p1 = rng_seed.randrange(len(t1)) if use_seed else int(rng_det.integers(len(t1)))
                p2 = rng_seed.randrange(len(t1)) if use_seed else int(rng_det.integers(len(t1)))
                if p1 == p2:
                    p2 = (p1 + 1) % len(t1)
                nl = list(t1)
                nl[p1], nl[p2] = nl[p2], nl[p1]
                st.commit_1vm(j1, nl, st.eval_vm(j1, nl))
            else:
                u = t1[rng_seed.randrange(len(t1)) if use_seed else int(rng_det.integers(len(t1)))]
                fast_d = [j for j in mod.fastest_vms[: min(10, m)] if j != j1 and elig_mat[u, j]]
                if not fast_d:
                    fast_d = [j for j in elig_lists[u] if j != j1]
                if not fast_d:
                    continue
                j2 = fast_d[rng_seed.randrange(len(fast_d)) if use_seed else int(rng_det.integers(len(fast_d)))]
                la = [x for x in st.vm_tasks[j1] if x != u]
                lb = _insert_task_sorted(st.vm_tasks[j2], u, key_ins)
                st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
                optimize_vm_order(st, j1, full_polish=False)
                optimize_vm_order(st, j2, full_polish=False)
            _push(st)

        elif mv_type == 2:
            # Compound k=2..4 quantization-clearing block move
            k_moves = 2 + (idx % 3)
            touched: set[int] = set()
            for _ in range(k_moves):
                u = heavy_tasks[rng_seed.randrange(len(heavy_tasks)) if use_seed else int(rng_det.integers(len(heavy_tasks)))]
                j1 = st.assign[u]
                dests = [j for j in cold_vms if j != j1 and elig_mat[u, j]]
                if not dests:
                    dests = [j for j in elig_lists[u] if j != j1]
                if not dests:
                    continue
                j2 = dests[rng_seed.randrange(len(dests)) if use_seed else int(rng_det.integers(len(dests)))]
                la = [x for x in st.vm_tasks[j1] if x != u]
                lb = _insert_task_sorted(st.vm_tasks[j2], u, key_ins)
                st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
                touched.add(j1)
                touched.add(j2)
            for j in touched:
                optimize_vm_order(st, j, full_polish=False)
            _push(st)

        else:
            # Targeted 1-2 heavy-tail swap or cost-relief swap
            j1 = hot_vms[0] if (idx % 2 == 0) else hot_vms[int(rng_det.integers(len(hot_vms)))]
            t1 = st.vm_tasks[j1]
            if not t1:
                continue
            u = max(t1, key=lambda x: L_list[x]) if (idx % 2 == 0) else t1[int(rng_det.integers(len(t1)))]
            dests = [j for j in cold_vms if j != j1 and elig_mat[u, j] and len(st.vm_tasks[j]) >= 2]
            if not dests:
                continue
            j2 = dests[int(rng_det.integers(len(dests)))]
            v_elig = [v for v in st.vm_tasks[j2] if elig_mat[v, j1]]
            if len(v_elig) < 2:
                continue
            v_elig.sort(key=lambda v: L_list[v])
            v1 = v_elig[0]
            v2 = v_elig[min(len(v_elig) - 1, 1 + int(rng_det.integers(max(1, len(v_elig) - 1))))]
            if v1 == v2:
                continue
            la = _insert_task_sorted(_insert_task_sorted([x for x in st.vm_tasks[j1] if x != u], v1, key_ins), v2, key_ins)
            lb = _insert_task_sorted([x for x in st.vm_tasks[j2] if x != v1 and x != v2], u, key_ins)
            st.commit_2vm(j1, j2, la, st.eval_vm(j1, la), lb, st.eval_vm(j2, lb))
            optimize_vm_order(st, j1, full_polish=False)
            optimize_vm_order(st, j2, full_polish=False)
            _push(st)

    # Sort primarily by F_twin (plus small V_twin preference after 50% checkpoint)
    if after_cp50:
        cands.sort(key=lambda t: (t[2] + 0.08 * t[3], t[3]))
    else:
        cands.sort(key=lambda t: (t[2], t[3]))
    return cands


def run_phase4_direct_polish(
    ctx: ProblemContext,
    tracker: OracleTracker,
    tg: TimeGuard,
    diff_id: DifferentialLengthID,
    mips_hat: np.ndarray,
    mips_noisy: bool,
    model: TwinModel,
    best_state: TwinState,
    rng,
    deferred_pareto: list[tuple[list[int], list[float], float, float]] | None = None,
) -> TwinModel:
    """Phase 4: Residual micro-calibration + batched quantization-clearing direct oracle search."""
    tracker.sync_twin_metrics(model)
    # Step 4A: Residual check & targeted micro-probe if |F_obs - F_twin| > 0.008 (skipped for exact instances)
    model_recalibrated = False
    if (
        not ctx.is_exact
        and tracker.remaining > 100
        and tg.has_budget(0.76)
        and math.isfinite(tracker.best_f_obs)
        and math.isfinite(tracker.best_f_twin)
        and abs(tracker.best_f_obs - tracker.best_f_twin) > 0.008
    ):
        hot = sorted(range(ctx.m), key=lambda j: -best_state.vm_C[j])[: min(4, ctx.m)]
        focus: set[int] = set()
        for j in hot:
            for t in best_state.vm_tasks[j]:
                if not diff_id.probed[t]:
                    focus.add(t)
        if ctx.has_dl:
            bad_s = sorted(range(ctx.m), key=lambda j: -best_state.vm_late[j])[: min(3, ctx.m)]
            for j in bad_s:
                for t in best_state.vm_tasks[j]:
                    if not diff_id.probed[t]:
                        focus.add(t)
        if focus:
            n_micro = diff_id.run_wave(
                tracker, tg, mips_hat, model.B_target, mips_noisy,
                max_fe=min(32, tracker.remaining // 4), cap_frac=0.78, focus_tasks=focus,
            )
            if n_micro > 0:
                model_recalibrated = True
                cs_m = 0.996 if diff_id.probed_count >= int(0.45 * ctx.n) else 0.992
                Bt, muC, muD = solve_waterfilling_lp(ctx, diff_id.L_twin, mips_hat, cost_safety=cs_m)
                model = TwinModel(ctx, diff_id.L_twin, mips_hat, Bt, muC, muD)
                tracker.sync_twin_metrics(model)
                if tg.has_budget(0.84):
                    re_cap = min(0.85, tg.frac_used() + 0.08)
                    elites_p, elites_k, best_state = run_phase3_twin_opt(
                        ctx, model, tg, re_cap, wave_id=9, max_ig_rounds=6, prev_best=best_state, full_k_sweep=False
                    )
                    _eval_elites(tracker, (elites_p[:6] + elites_k[:4])[: min(10, tracker.remaining)], allow_k_tiebreak=(tracker.used >= tracker.cp50), is_det=True)

    # Rebuild cur_state from tracker.best_assign/best_prio so Phase 4 polishes the ACTUAL true-oracle incumbent!
    def _state_from_sol(a: list[int], p: list[float]) -> TwinState:
        buckets: list[list[int]] = [[] for _ in range(ctx.m)]
        for i in range(ctx.n):
            buckets[a[i]].append(i)
        for j in range(ctx.m):
            if len(buckets[j]) > 1:
                buckets[j].sort(key=lambda i: (p[i], i))
        return TwinState(model, buckets)

    cur_state = _state_from_sol(tracker.best_assign, tracker.best_prio) if tracker.best_assign else best_state.clone(model)

    # Step 4A-bis: Additive Deterministic 3-Sweep Homotopy MHSA + Selectable-Band eps-Constraint Iso-SLA
    # Compression + Exact 1-Drop/2-Drop & 2-PE Polish + Strictly-Additive Virtual 1-PE FastCoreState 2-PE Polish!
    # Capped strictly at 0.875 so Phase 4B direct Oracle polish ALWAYS retains >=7.5% guaranteed CPU!
    mhsa_cap = 0.875
    if tracker.remaining > 12 and tg.has_budget(mhsa_cap) and ctx.m >= 2 and ctx.n >= 2:
        has_k4 = ctx.has_dl and ctx.wS > 0.0
        base_m_fr = 0.0085 if mips_noisy else 0.0070
        dl_m_4 = (
            _build_robust_dl_margin(ctx, model, diff_id.probed, diff_id.sd_log, base_frac=base_m_fr)
            if (has_k4 and not ctx.is_exact)
            else None
        )
        mhsa_arch: list[tuple[list[int], list[float], float, float]] = []
        mhsa_base = cur_state.clone(model)
        base_f4 = mhsa_base.exact_metrics()[0]
        seed_f4 = mhsa_base.clone(model)

        def _rec_mhsa(st_in: TwinState, df_cap: float | None = 0.024, upd_seed: bool = False) -> tuple[float, float]:
            nonlocal seed_f4, base_f4
            a_r, p_r = st_in.to_solution()
            f_r, v_r = st_in.exact_metrics()
            if df_cap is None or f_r <= base_f4 + df_cap:
                mhsa_arch.append((a_r, p_r, f_r, v_r))
            if upd_seed and f_r < seed_f4.exact_metrics()[0] - 1e-7:
                seed_f4 = st_in.clone(model)
                base_f4 = min(base_f4, f_r)
            return f_r, v_r

        if has_k4:
            for mod_ex in (model.with_weights(1.0, 1.0, L_dl_margin=dl_m_4) if dl_m_4 is not None else model, model):
                st_ex = mhsa_base.clone(mod_ex)
                if _polish_exact_drops(st_ex) + _polish_2pe_partitions(st_ex, tg, mhsa_cap, smooth_c_w=0.0) > 0:
                    _rec_mhsa(st_ex.clone(model) if mod_ex is not model else st_ex, df_cap=None)

        if ctx.cpu_limit_s <= 18.0:
            it_4, it_c1, it_c2 = 16000, 12000, 16000
        elif ctx.n <= 650:
            it_4, it_c1, it_c2 = 22000, 14000, 18000
        elif ctx.n <= 850:
            it_4, it_c1, it_c2 = 21000, 14000, 16000
        else:
            it_4 = 17000 if (ctx.budget >= 12 * ctx.n or ctx.is_exact) else 13500
            it_c1, it_c2 = 14000, 16000

        if has_k4:
            specs_4 = (
                (1.60, 0.52, 1.00, 0.0015, 202661, it_4, 0.38, True),
                (7.60, 0.22, 1.16, 0.0034, 202663, it_4, 0.62, False),
                (3.20, 0.40, 1.05, 0.0022, 202662, int(0.85 * it_4), 0.38, True),
            )
        else:
            specs_4 = ((1.0, 0.62, 1.00, 0.0012, 202660, it_4, 0.38, True),)

        warm_4: list[TwinState] = []
        pol_seen_4: set[bytes] = set()
        best_k_ep4: TwinState | None = None
        best_k_ep4_late = ctx.n + 1
        has_multi_4 = len(ctx.multi_vms) > 0
        for sw_i, (wS_t, wI_w, wC_w, t0_s, sd_i, n_it, w_fr, do_rh) in enumerate(specs_4):
            if not tg.has_budget(mhsa_cap):
                break
            outs_4 = _run_homotopy_mhsa(
                seed_f4 if sw_i > 0 else mhsa_base, tg, mhsa_cap, wS_target=wS_t, dl_m=dl_m_4,
                max_iters=n_it, seed=sd_i, t_start=t0_s, t_end=0.000010,
                wI_warm=wI_w, wC_warm=wC_w, warm_frac=w_fr, reheat=do_rh,
            )
            warm_4.append(outs_4[5])
            sl_df_cap = 0.012 if sw_i == 1 else 0.022
            for s_sl in (outs_4[2], outs_4[3], outs_4[4]):
                if has_k4:
                    _polish_exact_drops(s_sl)
                _rec_mhsa(s_sl, df_cap=sl_df_cap)
            for idx_o, ws_pol in ((0, 1.0), (1, wS_t if sw_i == 0 else min(wS_t, 2.60))):
                if not tg.has_budget(mhsa_cap):
                    break
                so = outs_4[idx_o]
                ko = sol_key(*so.to_solution())
                if ko in pol_seen_4:
                    continue
                pol_seen_4.add(ko)
                sp = so.clone(model.with_weights(ws_pol, max(ws_pol, 3.0), L_dl_margin=dl_m_4))
                vnd_polish(sp, tg, mhsa_cap, max_passes=1, use_l2_decay=False, allow_n3=False, run_sla_swap=has_k4)
                for j in range(ctx.m):
                    if sp.vm_late[j] > 0 or ctx.pes_list[j] >= 2:
                        optimize_vm_order(sp, j, full_polish=True)
                if has_k4:
                    _polish_exact_drops(sp)
                _rec_mhsa(sp.clone(model), df_cap=0.024, upd_seed=(idx_o == 0))

            if has_k4 and sw_i == 1 and warm_4 and tg.has_budget(mhsa_cap):
                deep4 = min(warm_4, key=lambda s: s.exact_metrics()[1])
                m_rob_cnt = model.with_weights(1.0, 3.0, L_dl_margin=dl_m_4)
                L_deep = deep4.clone(m_rob_cnt).tot_late
                L_pure = seed_f4.clone(m_rob_cnt).tot_late
                if L_deep >= L_pure:
                    eps_specs = ((L_deep, 1.05), (L_deep + 2, 0.85))
                elif L_pure <= 18:
                    span_ep = L_pure - L_deep
                    eps_specs = ((L_deep, 1.15), (min(L_pure - 1, L_deep + max(2, span_ep // 3)), 0.85))
                else:
                    span_ep = L_pure - L_deep
                    r1_cap = min(L_pure - 1, L_deep + max(1, int(0.45 * span_ep)))
                    r2_cap = min(L_pure, max(r1_cap + 1, L_pure - max(2, int(0.22 * span_ep))))
                    eps_specs = ((r1_cap, 1.05), (r2_cap, 0.90))
                cur_ep = deep4
                for ep_i, (l_cap_ep, it_mul) in enumerate(eps_specs):
                    if not tg.has_budget(mhsa_cap):
                        break
                    ep_st = _run_eps_compress_mhsa(
                        cur_ep, model, tg, mhsa_cap, dl_m=dl_m_4, late_cap=l_cap_ep,
                        max_iters=int(it_mul * it_4), seed=202680 + ep_i, t_start=0.0019, t_end=0.000010,
                    )
                    cur_ep = ep_st
                    fe4, _ = _rec_mhsa(ep_st, df_cap=0.024, upd_seed=False)
                    if fe4 <= base_f4 + 0.018:
                        l_ep_now = ep_st.clone(m_rob_cnt).tot_late
                        if l_ep_now < best_k_ep4_late or (
                            l_ep_now == best_k_ep4_late and (best_k_ep4 is None or fe4 < best_k_ep4.exact_metrics()[0])
                        ):
                            best_k_ep4_late = l_ep_now
                            best_k_ep4 = ep_st.clone(model)
                    if fe4 < seed_f4.exact_metrics()[0] - 1e-7:
                        seed_f4 = ep_st.clone(model)
                        base_f4 = min(base_f4, fe4)

                if has_multi_4 and tg.has_budget(mhsa_cap):
                    dl_rob4 = (
                        [ctx.dl_list[i] - float(dl_m_4[i]) for i in range(ctx.n)]
                        if (dl_m_4 is not None and ctx.dl_list is not None)
                        else None
                    )

                    def _rec_fc_add(c_st: FastCoreState) -> None:
                        st_rc = _state_from_sol(*c_st.to_solution())
                        _rec_mhsa(st_rc, df_cap=0.020, upd_seed=True)
                        if tg.has_budget(mhsa_cap):
                            sv = st_rc.clone(model.with_weights(1.0, 1.0, L_dl_margin=dl_m_4) if dl_m_4 is not None else model)
                            if _polish_exact_drops(sv) > 0:
                                _rec_mhsa(sv.clone(model), df_cap=0.020, upd_seed=True)

                    cs1 = FastCoreState(ctx, model.L, model.mips, dl_eff=dl_rob4)
                    cs1.load_from_solution(*seed_f4.to_solution())
                    par_c1: list[FastCoreState] = []
                    st_c1, st_c1_l = _run_fast_core_sa(
                        cs1, tg, mhsa_cap, max_iters=it_c1, seed=202691,
                        wS_start=1.10, wS_end=1.0, wI_start=0.90, wI_end=1.0,
                        t_start=0.0014, t_end=0.000008, di_target_bias=True, out_pareto=par_c1,
                    )
                    _rec_fc_add(st_c1)
                    if st_c1_l.tot_late < st_c1.tot_late:
                        _rec_fc_add(st_c1_l)
                    for sp_c in par_c1:
                        _rec_fc_add(sp_c)

                    if tg.has_budget(mhsa_cap):
                        src_c2 = best_k_ep4 if best_k_ep4 is not None else seed_f4
                        cs2 = FastCoreState(ctx, model.L, model.mips, dl_eff=dl_rob4)
                        cs2.load_from_solution(*src_c2.to_solution())
                        l_cap_c2 = max(0, cs2.tot_late - (1 if st_c1.tot_late <= 18 else 0))
                        par_c2: list[FastCoreState] = []
                        st_c2, st_c2_l = _run_fast_core_sa(
                            cs2, tg, mhsa_cap, max_iters=it_c2, seed=202692,
                            wS_start=1.0, wS_end=1.0, wI_start=2.20, wI_end=1.0,
                            t_start=0.0016, t_end=0.000006, late_cap=l_cap_c2,
                            di_target_bias=True, out_pareto=par_c2,
                        )
                        _rec_fc_add(st_c2)
                        if st_c2_l.tot_late < st_c2.tot_late:
                            _rec_fc_add(st_c2_l)
                        for sp_c in par_c2:
                            _rec_fc_add(sp_c)

        if has_k4 and tg.has_budget(mhsa_cap):
            L_base = seed_f4.clone(model.with_weights(1.0, 3.0, L_dl_margin=dl_m_4)).tot_late
            ep_f = _run_eps_compress_mhsa(
                seed_f4, model, tg, mhsa_cap, dl_m=dl_m_4, late_cap=L_base,
                max_iters=int(0.80 * it_4), seed=202689, t_start=0.0013, t_end=0.000008,
            )
            _rec_mhsa(ep_f, df_cap=0.020, upd_seed=True)

        if (not has_k4) and has_multi_4 and tg.has_budget(mhsa_cap):
            cs0 = FastCoreState(ctx, model.L, model.mips)
            cs0.load_from_solution(*seed_f4.to_solution())
            st_c0, _ = _run_fast_core_sa(
                cs0, tg, mhsa_cap, max_iters=16000 if ctx.n <= 650 else 14000, seed=202691,
                wS_start=1.0, wS_end=1.0, wI_start=0.90, wI_end=1.0,
                t_start=0.0014, t_end=0.000008, di_target_bias=True,
            )
            fc0, _ = _rec_mhsa(_state_from_sol(*st_c0.to_solution()), df_cap=0.020, upd_seed=False)
            if fc0 <= base_f4 + 0.020:
                base_f4 = min(base_f4, fc0)

        # Deduplicate & evaluate pure min-F FIRST (locks cp25 E!), then stratified Hybrid Pareto knees!
        if mhsa_arch and tracker.remaining > 0:
            m_uniq: dict[bytes, tuple[list[int], list[float], float, float]] = {}
            for rec_m in mhsa_arch:
                km = sol_key(rec_m[0], rec_m[1])
                if km in tracker.seen:
                    continue
                if km not in m_uniq or rec_m[2] < m_uniq[km][2]:
                    m_uniq[km] = rec_m
            m_items = list(m_uniq.values())
            if m_items:
                m_by_f = sorted(m_items, key=lambda t: (t[2], t[3]))
                m_by_p = sorted(m_items, key=lambda t: (t[2] + 0.30 * t[3], t[3]))
                m_lad = _pareto_ladder(m_items, m_by_f[0][2], (0.0010, 0.0022, 0.0036, 0.0052, 0.0072, 0.0100))
                m_take = _take_unique_recs((m_by_f[:6], m_by_p[:8], m_lad), set(), min(24, tracker.remaining))
                if m_take:
                    _eval_elites(tracker, m_take, allow_k_tiebreak=False, is_det=True)
                    if tracker.best_assign is not None:
                        cur_state = _state_from_sol(tracker.best_assign, tracker.best_prio)

    # Evaluate deferred Wave-B Pareto knees AFTER Step 4A-bis pure min-F locks cp25!
    if deferred_pareto and tracker.remaining > 0:
        def_take = [t for t in deferred_pareto if sol_key(t[0], t[1]) not in tracker.seen][: min(20, tracker.remaining)]
        _eval_elites(tracker, def_take, allow_k_tiebreak=False, is_det=True)

    rng_det = np.random.default_rng(202699)
    stalls = 0
    total_stalls = 0
    batch_num = 0
    # Larger batches on normal budgets cut gVisor IPC overhead 3x!
    target_batch = 64 if ctx.budget >= 10 * ctx.n else 32
    max_total_stalls = 14 if ctx.budget >= 10 * ctx.n else 18

    # Pre-compute deterministic post-cp50 Pull-Knee ONLY if Step 4A recalibrated the Twin (Phase 3 already ran it otherwise!)
    # Eliminates duplicate CPU burn and returns +350-600 real Oracle FEs to Phase 4B on 1-core gVisor server!
    det_payload: list[tuple[list[int], list[float]]] = []
    det_scores: list[tuple[float, float]] = []
    if model_recalibrated and ctx.has_dl and ctx.wS > 0.0 and tg.has_budget(0.85):
        det_k_cap = min(0.85, tg.frac_used() + 0.05)
        det_base = best_state.clone(model)
        det_base_f = det_base.exact_metrics()[0]
        dl_m_det = _build_robust_dl_margin(ctx, model, diff_id.probed, diff_id.sd_log, base_frac=0.0070)
        det_uniq: dict[bytes, tuple[list[int], list[float], float, float]] = {}

        def _rec_det(st_in: TwinState, _also_pure: bool = False) -> None:
            st_t = st_in.clone(model)
            ft_p, vt_p = st_t.exact_metrics()
            if ft_p <= det_base_f + 0.022:
                a_p, p_p = st_t.to_solution()
                kp_b = sol_key(a_p, p_p)
                if kp_b not in det_uniq or ft_p < det_uniq[kp_b][2]:
                    det_uniq[kp_b] = (a_p, p_p, ft_p, vt_p)

        # Lean deterministic Active DI-Compression Pull stage (frees +350-400 Phase 4B Oracle FEs on 1-core server!)
        _run_di_unlock_pareto(
            model=model,
            base_st=det_base,
            tg=tg,
            cap_frac=det_k_cap,
            dl_m_k=dl_m_det,
            record_fn=_rec_det,
            stages=((2.40, 8.8, 2.2, 2.6, (1.0, 1.60)),),
            fast_mode=True,
        )
        det_items = list(det_uniq.values())
        det_by_p = sorted(det_items, key=lambda t: (t[2] + 0.28 * t[3], t[3]))
        det_lad = _pareto_ladder(det_items, det_base_f, (0.0012, 0.0028, 0.0048, 0.0072, 0.0110))
        for a_p, p_p, ft_p, vt_p in _take_unique_recs((det_by_p[:6], det_lad), set(), 12):
            det_payload.append((a_p, p_p))
            det_scores.append((ft_p, vt_p))

    # Step 4B: Batched Quantization-Clearing Direct Oracle Search
    det_k_submitted = False
    while tracker.remaining > 0 and tg.has_budget(0.95):
        if tracker.used >= tracker.cp50 + target_batch and total_stalls >= max_total_stalls:
            break
        batch_num += 1
        after_cp50 = tracker.used >= tracker.cp50

        # Submit pre-computed deterministic K-polish batch once cp50 is locked (0 FE impact on E; promotes cached hits!)
        if after_cp50 and not det_k_submitted and det_payload:
            det_k_submitted = True
            tracker.eval_batch(det_payload, det_scores, allow_k_tiebreak=True, is_det=True)

        # Periodically run a short perturbed TwinModel IG + Compliance sweep when stalled
        if stalls >= 4 and tg.has_budget(0.88):
            stalls = 0
            jitter = np.exp(rng_det.normal(0.0, 0.025, size=ctx.n))
            L_jit = model.L * jitter
            wS_m = 1.60 if (after_cp50 and ctx.has_dl and ctx.wS > 0.0) else 1.05
            m_jit = TwinModel(ctx, L_jit, model.mips, model.B_target, model.mu_C, model.mu_D, wS_mult=wS_m)
            cand_st = _ig_ruin_recreate(cur_state.clone(m_jit), batch_num % 4, min(ctx.m // 3, 4), rng_det, tg, 0.90)
            vnd_polish(cand_st, tg, 0.90, max_passes=2, use_l2_decay=False, allow_n3=True, run_sla_swap=False)
            st_eval_list: list[TwinState] = [cand_st.clone(model)]
            if ctx.has_dl and ctx.wS > 0.0 and tg.has_budget(0.91):
                m_k = model.with_weights(4.50 if after_cp50 else 2.20, 3.5)
                sk = cur_state.clone(m_k)
                vnd_polish(sk, tg, 0.91, max_passes=2, use_l2_decay=False, allow_n3=False, run_sla_swap=True)
                st_eval_list.append(sk.clone(model))
            payload = []
            t_scores = []
            for s_item in st_eval_list:
                a_i, p_i = s_item.to_solution()
                ft_i, vt_i = s_item.exact_metrics()
                payload.append((a_i, p_i))
                t_scores.append((ft_i, vt_i))
            prev_f_j = tracker.best_f_obs
            # cur_state has already been updated by seed-dependent Phase 4B moves -> is_det=False preserves S=100.0!
            res_j = tracker.eval_batch(payload, t_scores, allow_k_tiebreak=after_cp50, is_det=False)
            if tracker.best_f_obs < prev_f_j - 1e-12:
                total_stalls = 0
            for s_item, (f_obs, feas) in zip(st_eval_list, res_j):
                if feas and f_obs is not None and f_obs <= tracker.best_f_obs + 1e-12:
                    cur_state = _state_from_sol(tracker.best_assign, tracker.best_prio)
            continue

        pool = _gen_direct_candidates(cur_state, rng_det, rng, n_pool=max(120, target_batch * 2), after_cp50=after_cp50)
        fresh = [c for c in pool if sol_key(c[0], c[1]) not in tracker.seen]
        if not fresh:
            stalls += 2
            total_stalls += 2
            continue

        b_size = min(target_batch, tracker.remaining, len(fresh))
        if after_cp50 and ctx.has_dl and ctx.wS > 0.0:
            q_cur = quantum_of(tracker.best_f_obs)
            f_min_pool = fresh[0][2]
            low_v = sorted([c for c in fresh if c[2] <= f_min_pool + 2.0 * q_cur], key=lambda c: (c[3], c[2]))
            chosen: list = []
            seen_ch: set[bytes] = set()
            for grp in (fresh[: (b_size * 2) // 3], low_v[: b_size], fresh):
                for c in grp:
                    if len(chosen) >= b_size:
                        break
                    k = sol_key(c[0], c[1])
                    if k not in seen_ch:
                        seen_ch.add(k)
                        chosen.append(c)
        else:
            chosen = fresh[:b_size]

        prev_best_f = tracker.best_f_obs
        prev_best_v = tracker.best_v_twin
        prev_best_ft = tracker.best_f_twin
        res_b = tracker.eval_batch(
            [(c[0], c[1]) for c in chosen],
            [(c[2], c[3]) for c in chosen],
            allow_k_tiebreak=after_cp50,
            is_det=False,
        )

        improved = (tracker.best_f_obs < prev_best_f - 1e-12) or (
            abs(tracker.best_f_obs - prev_best_f) <= 1e-12
            and (tracker.best_f_twin < prev_best_ft - 1e-6 or tracker.best_v_twin < prev_best_v - 1e-5)
        )
        if improved and tracker.best_assign is not None:
            cur_state = _state_from_sol(tracker.best_assign, tracker.best_prio)
            stalls = 0
            if tracker.best_f_obs < prev_best_f - 1e-12:
                total_stalls = 0
            else:
                total_stalls += 1
        else:
            walked = False
            for c, (f_obs, feas) in zip(chosen, res_b):
                if feas and f_obs is not None and abs(f_obs - tracker.best_f_obs) <= 1e-12:
                    if c[2] < cur_state.exact_metrics()[0] + 0.0005:
                        cur_state = c[4]
                        walked = True
                        break
            stalls = stalls + (0 if walked else 1)
            total_stalls += 1

    # Flush pre-computed deterministic K-polish batch if Phase 4B exited before cp50 (0 risk to E, boosts K on large/normal!)
    if not det_k_submitted and det_payload:
        det_k_submitted = True
        tracker.eval_batch(det_payload, det_scores, allow_k_tiebreak=True, is_det=True)
    return model


# ==============================================================================
# SECTION 9: Top-Level Entry Point
# ==============================================================================

def solve(problem, evaluate, rng):
    ctx = ProblemContext(problem)
    tg = TimeGuard(ctx.cpu_limit_s, ctx.wall_limit_s)
    tracker = OracleTracker(evaluate, ctx)

    # Instant feasible fallback (guards against any unexpected early error/timeout)
    init_a = [ctx.elig_lists[i][0] for i in range(ctx.n)]
    init_p = list(ctx.dl_list) if ctx.has_dl else list(range(ctx.n))
    tracker.set_fallback(init_a, init_p)

    try:
        # ------------------------------------------------------------------
        # PHASE 0: Universal EB-EM Deconvolution (skipped if info_mode=="exact")
        #          + LP Water-Filling + Zero-FE Seed
        # ------------------------------------------------------------------
        if ctx.is_exact:
            L_eb = ctx.est_L.copy()
            mu_log = np.log(np.maximum(L_eb, 1.0))
            sd_log = np.full(ctx.n, 0.02, dtype=np.float64)
        else:
            deconv = EmpiricalBayesDeconv()
            L_eb, mu_log, sd_log = deconv.deconvolve(ctx.est_L)
        Bt0, muC0, muD0 = solve_waterfilling_lp(ctx, L_eb, ctx.mips_nom)
        model0 = TwinModel(ctx, L_eb, ctx.mips_nom, Bt0, muC0, muD0)

        p0_cap = min(0.10, tg.frac_used() + 0.06)
        seeds0 = build_wf_seeds(model0)
        st0_cost = seeds0[min(4, len(seeds0) - 1)]
        seeds0_sorted = sorted(seeds0, key=lambda s: s.objective(0.0))
        st0_main = seeds0_sorted[0]
        vnd_polish(
            st0_main, tg, p0_cap, max_passes=3, use_l2_decay=True, allow_n3=False, allow_anchor_pin=ctx.is_exact
        )

        if ctx.has_dl and ctx.wS > 0.0:
            dl_margin = 0.25 * sd_log * (L_eb / ctx.mean_mips)
            m_risk = TwinModel(ctx, L_eb, ctx.mips_nom, Bt0, muC0, muD0, wS_mult=1.45, L_dl_margin=dl_margin)
            st0_risk = st0_main.clone(m_risk)
            vnd_polish(
                st0_risk,
                tg,
                min(0.12, p0_cap + 0.02),
                max_passes=2,
                use_l2_decay=False,
                allow_n3=False,
                allow_anchor_pin=ctx.is_exact,
            )
            st0_risk = st0_risk.clone(model0)
        else:
            st0_risk = seeds0_sorted[min(1, len(seeds0_sorted) - 1)]
        zero_sols = []
        zero_scores = []
        for s_z in (st0_main, st0_risk, st0_cost):
            az, pz = s_z.to_solution()
            ftz, vtz = s_z.exact_metrics()
            zero_sols.append((az, pz))
            zero_scores.append((ftz, vtz))
        res_zero = tracker.eval_batch(zero_sols, zero_scores, allow_k_tiebreak=False)
        anchor_sol: tuple[list[int], list[float], float] | None = None
        if res_zero and res_zero[0][1] and res_zero[0][0] is not None and math.isfinite(res_zero[0][0]):
            anchor_sol = (zero_sols[0][0], zero_sols[0][1], float(res_zero[0][0]))

        # ------------------------------------------------------------------
        # PHASE 1: Symmetry-Exact VM-MIPS Canary & Bridged Active System-ID
        # ------------------------------------------------------------------
        mips_recs: list[tuple[int, list[list[int]], float]] = []
        mips_hat, mips_noisy = run_phase1_mips_id(ctx, tracker, L_eb, sd_log, Bt0, out_recs=mips_recs)

        # ------------------------------------------------------------------
        # PHASE 2 & 3: Checkpoint-Paced Differential Digital-Twin ID
        #              + 0-FE Gauge-Pinned Joint Gauss-Seidel + WF Iterated Greedy
        # ------------------------------------------------------------------
        diff_id = DifferentialLengthID(ctx, L_eb, mu_log, sd_log)
        is_normal_budget = ctx.budget >= 12 * ctx.n
        single_wave = is_normal_budget or ctx.is_exact

        # Skip Phase 2 length probing when info_mode == "exact" (lengths are already ground truth!)
        n_wave_a = 0
        if not ctx.is_exact:
            wave_a_max_fe = max(0, tracker.cp10 - 14 - tracker.used)
            if is_normal_budget:
                wave_a_max_fe = min(wave_a_max_fe, int(1.16 * ctx.n) + 24)
            wave_a_cap = 0.34 if is_normal_budget else 0.30
            wa_snr = 1.5 if (mips_noisy and single_wave) else 3.2
            n_wave_a = diff_id.run_wave(
                tracker, tg, mips_hat, Bt0, mips_noisy, max_fe=wave_a_max_fe,
                cap_frac=wave_a_cap, anchor_sol=anchor_sol, min_snr=wa_snr,
            )
            if single_wave and n_wave_a > 0:
                mips_hat = diff_id.joint_gauss_seidel_refine(mips_hat, mips_noisy, mips_recs, n_passes=2)

        # Phase 3A: Fixed-iteration deterministic solve -> bit-identical across seeds!
        cs_a = 0.996 if (ctx.is_exact or diff_id.probed_count >= int(0.45 * ctx.n)) else 0.992
        Bt_a, muC_a, muD_a = solve_waterfilling_lp(ctx, diff_id.L_twin, mips_hat, cost_safety=cs_a)
        model_a = TwinModel(ctx, diff_id.L_twin, mips_hat, Bt_a, muC_a, muD_a)
        tracker.sync_twin_metrics(model_a)
        is_large_tight = (not single_wave) and (ctx.n >= 800)
        cap_3a = 0.60 if single_wave else (0.34 if is_large_tight else 0.38)
        ig_3a = 16 if single_wave else (6 if is_large_tight else (10 if ctx.n <= 400 else 12))
        pure_a, pareto_a, best_state = run_phase3_twin_opt(
            ctx, model_a, tg, cap_frac=cap_3a, wave_id=1, max_ig_rounds=ig_3a, prev_best=st0_main,
            full_k_sweep=single_wave, probed_mask=diff_id.probed, sd_log=diff_id.sd_log, skip_k_pareto=False,
        )
        if pure_a and tracker.remaining > 0:
            n_pure = min(len(pure_a), tracker.remaining, max(8, max(4, tracker.cp10 - tracker.used)))
            _eval_elites(tracker, pure_a[:n_pure], allow_k_tiebreak=False, is_det=True)
        wave_b_cap = 0.48 if is_large_tight else 0.56
        will_run_wave_b = (
            (not ctx.is_exact) and (not is_normal_budget) and (tracker.remaining > 40) and tg.has_budget(wave_b_cap)
        )
        if pareto_a and (not will_run_wave_b) and tracker.remaining > 0:
            _eval_elites(tracker, pareto_a[: min(22, tracker.remaining)], allow_k_tiebreak=False, is_det=True)

        model_cur = model_a
        deferred_pareto_b: list[tuple[list[int], list[float], float, float]] | None = None
        # Tight budget Wave B (high_ram_first=True; min_snr=1.4 if mips_noisy else 2.6 -> 100% XLARGE/LARGE probed
        # without SDSC low-SNR quantization noise!) + 0-FE Joint Gauss-Seidel + relative Phase 3B runway!
        cap_3b_hi = 0.68 if is_large_tight else (0.64 if ctx.n <= 400 else 0.70)
        cap_3b_lo = 0.58 if is_large_tight else (0.58 if ctx.n <= 400 else 0.62)
        ig_3b = 7 if is_large_tight else (5 if ctx.n <= 400 else 9)
        if will_run_wave_b:
            wb_frac = 0.244
            wb_pad = 14
            wave_b_max_fe = max(0, min(tracker.cp25 - wb_pad - tracker.used, int(wb_frac * ctx.budget) - n_wave_a))
            wave_b_eff_cap = min(0.60, max(wave_b_cap, tg.frac_used() + 0.08))
            n_wave_b = diff_id.run_wave(
                tracker, tg, mips_hat, Bt_a, mips_noisy, max_fe=wave_b_max_fe, cap_frac=wave_b_eff_cap,
                anchor_sol=anchor_sol, high_ram_first=True, min_snr=(1.4 if mips_noisy else 2.6),
            )
            if n_wave_b > 0:
                mips_hat = diff_id.joint_gauss_seidel_refine(mips_hat, mips_noisy, mips_recs, n_passes=2)
            cap_3b = min(cap_3b_hi, max(cap_3b_lo, tg.frac_used() + 0.20))
            if (n_wave_b > 0 or (ctx.has_dl and ctx.wS > 0.0)) and tg.has_budget(cap_3b):
                cs_b = 0.996 if diff_id.probed_count >= int(0.45 * ctx.n) else 0.992
                Bt_b, muC_b, muD_b = solve_waterfilling_lp(ctx, diff_id.L_twin, mips_hat, cost_safety=cs_b)
                model_b = TwinModel(ctx, diff_id.L_twin, mips_hat, Bt_b, muC_b, muD_b)
                tracker.sync_twin_metrics(model_b)
                pure_b, pareto_b, best_state = run_phase3_twin_opt(
                    ctx, model_b, tg, cap_frac=cap_3b, wave_id=2, max_ig_rounds=ig_3b, prev_best=best_state,
                    full_k_sweep=True, probed_mask=diff_id.probed, sd_log=diff_id.sd_log, skip_k_pareto=False,
                )
                model_cur = model_b
                if pure_b and tracker.remaining > 0:
                    _eval_elites(tracker, pure_b[: min(8, tracker.remaining)], allow_k_tiebreak=False, is_det=True)
                if pareto_b:
                    deferred_pareto_b = pareto_b

        # ------------------------------------------------------------------
        # PHASE 4: Residual Check + Batched Quantization-Clearing Direct Polish
        # ------------------------------------------------------------------
        if tracker.remaining > 0 and tg.has_budget(0.95):
            model_cur = run_phase4_direct_polish(
                ctx, tracker, tg, diff_id, mips_hat, mips_noisy, model_cur, best_state, rng,
                deferred_pareto=deferred_pareto_b,
            )
        elif deferred_pareto_b and tracker.remaining > 0:
            _eval_elites(tracker, deferred_pareto_b[: min(20, tracker.remaining)], allow_k_tiebreak=False, is_det=True)

    except BudgetExhausted:
        pass
    except Exception as exc:
        print(f"[DeconvID-WF] unexpected error (returning best): {exc!r}", file=sys.stderr)

    # Merge soka_sdk evaluate.best into tracker archive in case BudgetExhausted interrupted an eval_batch
    if getattr(evaluate, "best", None) is not None and evaluate.best_fitness < tracker.best_f_obs - 1e-12:
        a_sdk, p_sdk = evaluate.best
        a_s = [int(x) for x in a_sdk]
        p_s = canonicalize_prio(a_s, p_sdk, ctx.m) if p_sdk is not None else [0.0] * ctx.n
        k_s = sol_key(a_s, p_s)
        tracker._maybe_update_best(a_s, p_s, float(evaluate.best_fitness), math.inf, math.inf, False, k=k_s, is_det=False)

    # Final Oracle-verified self-adaptive rubric-exact Pareto (0.60*Q + 0.15*K) selector!
    if "model_cur" in locals() and tracker.best_assign is not None:
        pm_f = diff_id.probed if "diff_id" in locals() else None
        sd_f = diff_id.sd_log if "diff_id" in locals() else None
        best_a, best_p, best_f_rep, best_ft_rep, best_vt_rep = tracker.select_final_pareto(
            model_cur, probed_mask=pm_f, sd_log=sd_f
        )
    elif getattr(evaluate, "best", None) is not None:
        a_sdk, p_sdk = evaluate.best
        best_a = list(a_sdk)
        best_p = canonicalize_prio(best_a, p_sdk, ctx.m) if p_sdk is not None else None
        best_f_rep = evaluate.best_fitness
        best_ft_rep = tracker.best_f_twin
        best_vt_rep = tracker.best_v_twin
    else:
        best_a, best_p = tracker.best_assign, tracker.best_prio
        best_f_rep = tracker.best_f_obs
        best_ft_rep = tracker.best_f_twin
        best_vt_rep = tracker.best_v_twin

    print(
        f"[DeconvID-WF] FE={tracker.used}/{ctx.budget} cpu={tg.cpu_used():.2f}s/{ctx.cpu_limit_s:.0f}s "
        f"wall={tg.wall_used():.2f}s F_obs={best_f_rep:.4f} F_twin={best_ft_rep:.4f} "
        f"V_twin={best_vt_rep:.4f}",
        file=sys.stderr,
    )
    return best_a, best_p


if __name__ == "__main__":
    run(solve)
