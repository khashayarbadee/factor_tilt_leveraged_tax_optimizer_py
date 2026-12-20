"""Direct sparse OSQP formulation for cross-implementation comparisons.

The variable and row order mirror the native C++ formulation. The primary
reference solver still uses CVXPY with Clarabel.
"""

from time import perf_counter

import numpy as np
import osqp
from scipy import sparse

from .qp import BOOK_PENALTY, EXIT_PENALTY, QpResult, variable_bounds, violation


def build_matrices(inp, signs):
    n, k, L = inp.n, inp.k, len(inp.lot_v)
    w, g, y, a, p, m, s, z = (
        0,
        n,
        2 * n,
        2 * n + k,
        3 * n + k,
        4 * n + k,
        5 * n + k,
        5 * n + k + L,
    )
    required = inp.long_min > 0 or inp.short_min > 0
    u = z + int(inp.fin_spread > 0)  # shortfall of the long and short books
    total = u + 2 * required
    diagonal = np.zeros(total)
    diagonal[w : w + n] = inp.delta * inp.gamma * inp.D
    diagonal[g : g + n] = inp.q
    diagonal[y : y + k] = inp.delta * inp.gamma * inp.sigma
    linear = np.zeros(total)
    linear[w : w + n] = -inp.delta * inp.alpha - inp.delta * inp.gamma * inp.D * inp.wb
    linear[w : w + n] += np.where(
        inp.sig > 0, inp.eps, np.where(inp.sig < 0, -(inp.delta * inp.f + inp.eps), 0)
    )
    linear[g : g + n] = inp.kappa
    linear[p : p + n] = inp.eps
    linear[m : m + n] = inp.delta * inp.f + inp.eps
    linear[s : s + L] = inp.gamma_tax * inp.lot_T
    if inp.exit_names is not None:
        linear[w : w + n] += EXIT_PENALTY * inp.sig * inp.exit_names
    if required:
        linear[u : u + 2] = BOOK_PENALTY
    if inp.fin_spread > 0:
        linear[z] = inp.delta * inp.fin_spread
    constant = inp.delta * float(inp.alpha @ inp.wb) + 0.5 * inp.delta * inp.gamma * float(
        inp.D @ inp.wb**2
    )
    rows, cols, data, lower, upper = [], [], [], [], []

    def row(lo, hi, terms):
        idx = len(lower)
        lower.append(lo)
        upper.append(hi)
        for col, value in terms:
            if value != 0:
                rows.append(idx)
                cols.append(col)
                data.append(value)

    incidence = [[] for _ in range(n)]
    for j, i in enumerate(inp.lot_asset):
        incidence[i].append(j)
    for r in range(k):
        rhs = -float(inp.X[:, r] @ inp.wb)
        row(rhs, rhs, [(y + r, 1)] + [(w + i, -inp.X[i, r]) for i in range(n)])
    for i in range(n):
        row(
            inp.w0[i],
            inp.w0[i],
            [(w + i, 1), (a + i, -inp.sig[i]), (p + i, -1), (m + i, 1)]
            + [(s + j, inp.sig[i]) for j in incidence[i]],
        )
    for i in range(n):
        row(
            0,
            0,
            [(g + i, 1), (a + i, -1), (p + i, -1), (m + i, -1)]
            + [(s + j, -1) for j in incidence[i]],
        )
    row(
        -np.inf,
        inp.long_max,
        [(w + i, 1) for i in range(n) if inp.sig[i] > 0] + [(p + i, 1) for i in range(n)],
    )
    row(
        -np.inf,
        inp.short_max,
        [(w + i, -1) for i in range(n) if inp.sig[i] < 0] + [(m + i, 1) for i in range(n)],
    )
    net = [(w + i, 1) for i in range(n)]
    row(inp.net_min, inp.net_max, net)
    beta = float(inp.X[:, 0] @ inp.wb)
    row(beta - inp.beta_tol, beta + inp.beta_tol, [(w + i, inp.X[i, 0]) for i in range(n)])
    for sector in np.unique(inp.sector):
        ids = np.flatnonzero(inp.sector == sector)
        wb = float(inp.wb[ids].sum())
        row(wb - inp.sector_active_max, wb + inp.sector_active_max, [(w + i, 1) for i in ids])
    if inp.turnover_max is not None:
        row(-np.inf, inp.turnover_max, [(g + i, 0.5) for i in range(n)])
    if inp.fin_spread > 0:
        row(-np.inf, 1, net + [(z, -1)])
    if required:
        longs = [(w + i, 1) for i in range(n) if inp.sig[i] > 0] + [(p + i, 1) for i in range(n)]
        shorts = [(w + i, -1) for i in range(n) if inp.sig[i] < 0] + [(m + i, 1) for i in range(n)]
        row(inp.long_min, np.inf, longs + [(u, 1)])
        row(inp.short_min, np.inf, shorts + [(u + 1, 1)])
    lo = np.zeros(total)
    hi = np.full(total, np.inf)
    lo[w : w + n], hi[w : w + n], hi[a : a + n], hi[p : p + n], hi[m : m + n], hi[s : s + L] = (
        variable_bounds(inp, signs)
    )
    hi[g : g + n] = inp.cap
    lo[y : y + k] = -np.inf
    for i in range(total):
        row(lo[i], hi[i], [(i, 1)])
    P = sparse.diags(diagonal, format="csc")
    A = sparse.coo_matrix((data, (rows, cols)), shape=(len(lower), total)).tocsc()
    return P, linear, A, np.array(lower), np.array(upper), constant, (w, g, y, a, p, m, s, z)


def solve_native(inp, signs=None, eps=1e-8, max_iter=200000):
    start = perf_counter()
    signs = np.zeros(inp.n, dtype=int) if signs is None else np.asarray(signs)
    P, linear, A, lo, hi, const, offsets = build_matrices(inp, signs)
    model = osqp.OSQP()
    try:
        model.setup(
            P=P,
            q=linear,
            A=A,
            l=lo,
            u=hi,
            verbose=False,
            polishing=True,
            eps_abs=eps,
            eps_rel=eps,
            max_iter=max_iter,
            adaptive_rho_interval=25,
        )
        r = model.solve(raise_error=False)
    except osqp.OSQPException:
        return QpResult("other", solve_ms=(perf_counter() - start) * 1000)
    ms = (perf_counter() - start) * 1000
    if r.info.status_val not in (1, 2):
        return QpResult(
            "infeasible" if r.info.status_val in (3, 4) else "other",
            solve_ms=ms,
            n_vars=P.shape[0],
            n_rows=A.shape[0],
        )
    n, k, L = inp.n, inp.k, len(inp.lot_v)
    w, g, y, a, p, m, s, _ = offsets
    x = r.x
    return QpResult(
        "optimal" if r.info.status_val == 1 else "optimal_inaccurate",
        float(r.info.obj_val + const),
        x[w : w + n],
        x[g : g + n],
        x[a : a + n],
        x[p : p + n],
        x[m : m + n],
        x[s : s + L],
        x[y : y + k],
        ms,
        P.shape[0],
        A.shape[0],
        violation(inp, x[w : w + n], x[g : g + n]),
    )
