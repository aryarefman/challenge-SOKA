# ==============================================================================
# SECTION 2: Phase 0 — Universal Empirical-Bayes EM Deconvolution
# ==============================================================================

class EmpiricalBayesDeconv:
    """Universal nonparametric Empirical-Bayes EM deconvolution of est_length -> E[L_true | est]."""

    def __init__(self, n_delta: int = 301):
        ct = np.array(COND_QUANTILES, dtype=np.float64)
        self.n_bins = ct.shape[0]
        log_ct = np.log(ct)
        self.d_min = -0.80
        self.d_max = 1.85
        self.n_delta = n_delta
        self.d_grid = np.linspace(self.d_min, self.d_max, n_delta)
        self.d_step = (self.d_max - self.d_min) / (n_delta - 1)

        pdf = np.zeros((self.n_bins, n_delta), dtype=np.float64)
        inv_s2p = 1.0 / math.sqrt(2.0 * math.pi)
        for b in range(self.n_bins):
            z = log_ct[b]
            h = max(0.018, 0.30 * float(np.std(z)))
            diff = (self.d_grid[:, None] - z[None, :]) / h
            dens = np.mean(np.exp(-0.5 * diff * diff) * (inv_s2p / h), axis=1)
            dens = dens + 1e-6 * np.exp(-0.5 * ((self.d_grid - float(z.mean())) / 0.65) ** 2)
            # Trapezoidal integral (compatible with both NumPy 1.x and 2.x)
            area = float(np.sum(0.5 * (dens[:-1] + dens[1:]) * self.d_step))
            pdf[b] = dens / max(area, 1e-12)
        self.pdf64 = pdf
        self.pdf32 = pdf.astype(np.float32)

    def deconvolve(
        self,
        est_length: np.ndarray,
        n_grid: int = 128,
        n_iter: int = 24,
        smooth_w: float = 0.15,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_all = np.log(np.maximum(est_length.astype(np.float64), 1.0))
        y_uniq, inv_idx, counts = np.unique(y_all, return_inverse=True, return_counts=True)
        cnt_w = (counts / float(len(y_all))).astype(np.float32)

        x_lo = float(y_uniq[0]) - 1.50
        x_hi = float(y_uniq[-1]) + 0.55
        x_grid = np.linspace(x_lo, x_hi, n_grid, dtype=np.float64)
        exp_x = np.exp(x_grid)

        # Precompute delta lookup indices ONCE outside the EM loop
        delta = y_uniq[:, None] - x_grid[None, :]
        pos_d = np.clip((delta - self.d_min) / self.d_step, 0.0, self.n_delta - 1.000001)
        id0 = pos_d.astype(np.int32)
        fd32 = (pos_d - id0).astype(np.float32)
        om_fd32 = np.float32(1.0) - fd32

        w, _ = np.histogram(y_all, bins=n_grid, range=(x_lo, x_hi))
        w = (w.astype(np.float64) + 0.25)
        w /= w.sum()
        k0, k1, k2 = 0.5 * smooth_w, 1.0 - smooth_w, 0.5 * smooth_w

        pdf32 = self.pdf32
        n_bins = self.n_bins
        for it in range(n_iter):
            cdf = np.cumsum(w) - 0.5 * w
            bp = np.clip(cdf * n_bins - 0.5, 0.0, n_bins - 1.000001)
            ib0 = bp.astype(np.int32)
            fb = (bp - ib0).astype(np.float32)[None, :]
            ib0_2d = ib0[None, :]

            v0 = pdf32[ib0_2d, id0] * om_fd32 + pdf32[ib0_2d, id0 + 1] * fd32
            v1 = pdf32[ib0_2d + 1, id0] * om_fd32 + pdf32[ib0_2d + 1, id0 + 1] * fd32
            K = v0 * (np.float32(1.0) - fb) + v1 * fb

            post = K * w.astype(np.float32)[None, :]
            row_sum = post.sum(axis=1, keepdims=True)
            post /= np.maximum(row_sum, np.float32(1e-30))
            w_new = (cnt_w @ post).astype(np.float64)

            if smooth_w > 0.0 and it < n_iter - 3:
                w_pad = np.pad(w_new, 1, mode="edge")
                w_new = k0 * w_pad[:-2] + k1 * w_pad[1:-1] + k2 * w_pad[2:]
            w_new = np.maximum(w_new, 1e-12)
            w_new /= w_new.sum()
            damp = 0.55 if it < 12 else 0.35
            diff_w = float(np.max(np.abs(w_new - w)))
            w = (1.0 - damp) * w + damp * w_new
            if it >= 10 and diff_w < 1e-4:
                break

        # Final high-precision float64 posterior pass
        fd64 = pos_d - id0
        cdf = np.cumsum(w) - 0.5 * w
        bp = np.clip(cdf * n_bins - 0.5, 0.0, n_bins - 1.000001)
        ib0 = bp.astype(np.int32)
        fb64 = (bp - ib0)[None, :]
        ib0_2d = ib0[None, :]
        v0 = self.pdf64[ib0_2d, id0] * (1.0 - fd64) + self.pdf64[ib0_2d, id0 + 1] * fd64
        v1 = self.pdf64[ib0_2d + 1, id0] * (1.0 - fd64) + self.pdf64[ib0_2d + 1, id0 + 1] * fd64
        K64 = v0 * (1.0 - fb64) + v1 * fb64
        post64 = K64 * w[None, :]
        post64 /= np.maximum(post64.sum(axis=1, keepdims=True), 1e-300)

        mu_u = post64 @ x_grid
        var_u = np.maximum(1e-4, (post64 @ (x_grid * x_grid)) - mu_u * mu_u)
        sd_u = np.sqrt(var_u)
        L_u = post64 @ exp_x

        return L_u[inv_idx], mu_u[inv_idx], sd_u[inv_idx]


# ==============================================================================
# SECTION 3: Exact Continuous-Relaxation Water-Filling LP (HiGHS)
# ==============================================================================

def _analytic_waterfill_fallback(
    ctx: ProblemContext, L: np.ndarray, mips: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Fallback target busy-time profile if HiGHS LP is unavailable or fails."""
    m = ctx.m
    cap = ctx.pes * mips
    W_tot = float(np.sum(L))
    B_eq = np.full(m, W_tot / max(float(np.sum(cap)), 1e-9), dtype=np.float64)
    if ctx.Cmax is None:
        return B_eq, 0.0, 0.0
    cost_eq = float(np.sum(B_eq * ctx.pes * ctx.rate))
    if cost_eq <= ctx.Cmax:
        return B_eq, 0.0, 0.0
    # Tier-wise greedy water-filling by ascending rate/mips
    order = np.argsort(ctx.rate / mips)
    B_t = np.zeros(m, dtype=np.float64)
    rem_W = W_tot
    # Push onto cheaper half first
    cheapest = order[: max(1, int(0.7 * m))]
    cap_ch = float(np.sum(cap[cheapest]))
    B_t[cheapest] = rem_W / max(cap_ch, 1e-9)
    return B_t, ctx.lam / ctx.Cmax, 0.0


def solve_waterfilling_lp(
    ctx: ProblemContext,
    L: np.ndarray,
    mips: np.ndarray,
    cost_safety: float = 0.992,
    deadline_safety: float = 1.0,
) -> tuple[np.ndarray, float, float]:
    """Solve continuous relaxation for exact target busy-time B_target[j] and dual prices.

    Uses 2 Dinkelbach iterations with SciPy HiGHS LP (~2.5 ms). Handles arbitrary weights,
    noisy heterogeneous mips, multi-tier ram_req, active cost_max, and active deadline_s.
    """
    m = ctx.m
    cap = ctx.pes * mips  # MI / s per VM
    cost_per_mi = ctx.rate / mips  # $ / MI per VM

    # Group tasks by unique RAM tiers (typically 1..4 tiers)
    uniq_ram, ram_inv = np.unique(ctx.ram_req, return_inverse=True)
    n_tiers = len(uniq_ram)
    W_tier = np.bincount(ram_inv, weights=L, minlength=n_tiers).astype(np.float64)
    W_tot = float(np.sum(W_tier))
    if W_tot <= 0.0:
        return np.zeros(m, dtype=np.float64), 0.0, 0.0

    # Active variables: x_{r,j} for eligible (r, j), then M, B_max, B_min, p_D, p_C
    pair_list: list[tuple[int, int]] = []
    for r in range(n_tiers):
        req = int(uniq_ram[r])
        for j in range(m):
            if ctx.ram[j] >= req:
                pair_list.append((r, j))
    n_x = len(pair_list)
    idx_M = n_x
    idx_Bmax = n_x + 1
    idx_Bmin = n_x + 2
    idx_pD = n_x + 3
    idx_pC = n_x + 4
    n_vars = n_x + 5

    # Equality constraints: sum_j x_{r,j} == W_tier[r]
    A_eq = np.zeros((n_tiers, n_vars), dtype=np.float64)
    for k, (r, j) in enumerate(pair_list):
        A_eq[r, k] = 1.0
    b_eq = W_tier.copy()

    # Inequality constraints:
    # 1) B_j - B_max <= 0  (m rows)
    # 2) -B_j + B_min <= 0 (m rows)
    # 3) B_max - M <= 0    (1 row)
    # 4) optional M - p_D <= D
    # 5) optional sum c_j x_{r,j} - p_C <= safety * Cmax
    n_ub = 2 * m + 1 + (1 if ctx.D else 0) + (1 if ctx.Cmax else 0)
    A_ub = np.zeros((n_ub, n_vars), dtype=np.float64)
    b_ub = np.zeros(n_ub, dtype=np.float64)

    for k, (r, j) in enumerate(pair_list):
        inv_c = 1.0 / cap[j]
        A_ub[j, k] = inv_c
        A_ub[m + j, k] = -inv_c
    for j in range(m):
        A_ub[j, idx_Bmax] = -1.0
        A_ub[m + j, idx_Bmin] = 1.0

    row = 2 * m
    A_ub[row, idx_Bmax] = 1.0
    A_ub[row, idx_M] = -1.0
    row += 1

    row_D = -1
    if ctx.D:
        row_D = row
        A_ub[row, idx_M] = 1.0
        A_ub[row, idx_pD] = -1.0
        b_ub[row] = ctx.D
        row += 1

    row_C = -1
    if ctx.Cmax:
        row_C = row
        for k, (r, j) in enumerate(pair_list):
            A_ub[row, k] = cost_per_mi[j]
        A_ub[row, idx_pC] = -1.0
        b_ub[row] = cost_safety * ctx.Cmax
        row += 1

    L_max = float(np.max(L))
    M_lb = L_max / float(np.max(mips))
    bounds = [(0.0, None)] * n_vars
    bounds[idx_M] = (M_lb, None)

    meanB_est = W_tot / max(float(np.sum(cap)), 1e-9)

    def _run_lp(safety_val: float, d_safety_val: float = 1.0):
        if row_D >= 0:
            b_ub[row_D] = d_safety_val * ctx.D
        if row_C >= 0:
            b_ub[row_C] = safety_val * ctx.Cmax
        cur_meanB = meanB_est
        res = None
        for _ in range(2):
            c_obj = np.zeros(n_vars, dtype=np.float64)
            for k, (r, j) in enumerate(pair_list):
                c_obj[k] = ctx.wC * cost_per_mi[j] / ctx.Cn
            c_obj[idx_M] = ctx.wM / ctx.Mn
            di_s = ctx.wI / max(cur_meanB, 1e-9)
            c_obj[idx_Bmax] = di_s
            c_obj[idx_Bmin] = -di_s
            c_obj[idx_pD] = (ctx.lam / ctx.D) if ctx.D else 1e6
            c_obj[idx_pC] = (ctx.lam / ctx.Cmax) if ctx.Cmax else 1e6
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
            if not res.success or res.x is None:
                return None
            x = res.x
            B_sol = np.zeros(m, dtype=np.float64)
            for k, (r, j) in enumerate(pair_list):
                B_sol[j] += x[k] / cap[j]
            cur_meanB = max(float(np.mean(B_sol)), 1e-9)
        return res

    try:
        res = _run_lp(cost_safety, deadline_safety)
        if res is None:
            return _analytic_waterfill_fallback(ctx, L, mips)
        need_c_relax = row_C >= 0 and cost_safety < 1.0 and res.x[idx_pC] > 1e-6
        need_d_relax = row_D >= 0 and deadline_safety < 1.0 and res.x[idx_pD] > 1e-6
        if need_c_relax or need_d_relax:
            res2 = _run_lp(1.0 if need_c_relax else cost_safety, 1.0 if need_d_relax else deadline_safety)
            if res2 is not None:
                res = res2
        x = res.x
        B_target = np.zeros(m, dtype=np.float64)
        for k, (r, j) in enumerate(pair_list):
            B_target[j] += x[k] / cap[j]
        # Symmetrize degenerate simplex vertices across identical VMs (preserves exact LP optimality!)
        sym_groups: dict[tuple, list[int]] = {}
        for j in range(m):
            sk = (ctx.pes_list[j], round(float(mips[j]), 6), ctx.rate_list[j], int(ctx.ram[j]))
            sym_groups.setdefault(sk, []).append(j)
        for js in sym_groups.values():
            if len(js) > 1:
                B_target[js] = float(np.mean(B_target[js]))
        mu_C = 0.0
        mu_D = 0.0
        if hasattr(res, "ineqlin") and res.ineqlin is not None and res.ineqlin.marginals is not None:
            marg = res.ineqlin.marginals
            if row_C >= 0:
                mu_C = max(0.0, -float(marg[row_C]))
            if row_D >= 0:
                mu_D = max(0.0, -float(marg[row_D]))
        return B_target, mu_C, mu_D
    except Exception:
        return _analytic_waterfill_fallback(ctx, L, mips)


