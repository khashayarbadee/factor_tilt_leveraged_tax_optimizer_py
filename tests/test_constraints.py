from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from test_reference import ledger_days, qinputs

from talsopt.config import resolve_config
from talsopt.inputs import build_qp_inputs
from talsopt.ledger import Ledger
from talsopt.model import alpha_vector
from talsopt.optimizer import optimize_rebalance, tracking_error
from talsopt.qp import QpResult, solve_qp
from talsopt.synth import generate
from talsopt.wash import optimizer_flags


def test_book_and_trade_constraints():
    x = [[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 1], [1, 0, 1]]
    q = qinputs(x, [0.05] * 6, [1 / 6] * 6, [3, -3, 2, -2, 1, -1])
    q.long_max = 1.3
    q.short_max = 0.3
    r = solve_qp(q)
    assert r.ok
    assert np.maximum(r.w, 0).sum() == pytest.approx(1.3, abs=1e-6)
    assert np.maximum(-r.w, 0).sum() == pytest.approx(0.3, abs=1e-6)
    q.short_max = 0
    assert np.min(solve_qp(q).w) >= -1e-7
    q.block_open_long[0] = True
    r = solve_qp(q)
    assert abs(r.w[0]) < 1e-6
    q.block_open_long[0] = False
    q.cap[0] = 0.02
    assert solve_qp(q).w[0] <= 0.02 + 1e-7
    q = qinputs(
        x,
        [0.05] * 6,
        [1 / 6] * 6,
        [3, -3, 2, -2, 1, -1],
        [1 / 6] * 6,
        range(6),
        [1 / 6] * 6,
        [0] * 6,
    )
    q.turnover_max = 0.05
    r = solve_qp(q)
    assert 0.5 * r.g.sum() == pytest.approx(0.05, abs=1e-6)
    assert r.max_violation < 1e-6


def test_fallback(monkeypatch):
    import talsopt.optimizer as opt

    q = qinputs(
        [[1, 1, 0], [1, 0, 1], [1, 0, 1]],
        [0.02, 0.03, 0.04],
        [1 / 3] * 3,
        [0] * 3,
        [1 / 3] * 3,
        range(3),
        [1 / 3] * 3,
        [-0.1, 0.02, 0.03],
        1,
    )
    real = opt.solve_qp

    def fail_stage2(inp, signs=None, **kwargs):
        return real(inp, **kwargs) if signs is None else QpResult("infeasible")

    monkeypatch.setattr(opt, "solve_qp", fail_stage2)
    result = optimize_rebalance(q, resolve_config())
    assert result.status == "relaxed_fallback" and result.f1 is not None
    monkeypatch.setattr(opt, "solve_qp", lambda *args, **kwargs: QpResult("infeasible"))
    result = optimize_rebalance(q, resolve_config())
    assert result.status == "failed_hold"
    assert np.array_equal(result.w, q.w0)


def test_wash_optimizer_flags_and_schedule():
    ledger = ledger_days([0, 40, 69, 71], [100, 80, 80, 80])
    ledger.open_position(0, 100, 0)
    ledger.close_position(0, 100, 1)
    assert optimizer_flags(ledger, 0, 69) == (False, True, False, False)
    assert optimizer_flags(ledger, 0, 71) == (False, False, False, False)
    ledger.cfg["tax"]["schedule_file"] = "tax_schedule.csv"
    ledger.schedule = {1970: (0.3, 0.15, 0.1)}
    assert ledger.rates(3).st == 0.3


def test_tax_blind_optimizer_can_ignore_wash_sales():
    ledger = ledger_days([0, 40, 69, 71], [100, 80, 80, 80])
    ledger.open_position(0, 100, 0)
    ledger.close_position(0, 100, 1)
    ledger.cfg["tax"]["wash_sale_avoidance"] = "when_tax_aware"
    assert optimizer_flags(ledger, 0, 69) == (False, False, False, False)
    ledger.cfg["tax"]["aversion"] = 1
    assert optimizer_flags(ledger, 0, 69) == (False, True, False, False)


def test_holding_horizon_and_tracking_error_limit_reach_the_optimizer():
    ds = generate("small")
    plain = resolve_config({})
    yearly = resolve_config({"risk": {"horizon_years": 1}, "tilt": {"limit_te_at_target": True}})
    ledger = Ledger(ds, plain)
    alpha = alpha_vector(ds, plain, 0, 1)
    q = build_qp_inputs(ds, plain, ledger, 0, ledger.nav(0), alpha, True)
    assert q.delta == pytest.approx(plain["run"]["rebalance_days"] / 252) and q.te_limit is None
    q = build_qp_inputs(ds, yearly, Ledger(ds, yearly), 0, ledger.nav(0), alpha, True)
    assert q.delta == 1 and q.te_limit == yearly["tilt"]["te_target"]


def test_tracking_error_limit_binds_in_one_solve():
    ds = generate("small")
    cfg = resolve_config(
        {
            "tilt": {"strength": 3},
            "risk": {"aversion": 1},
            "tax": {"aversion": 0},
            "costs": {"spread_mult": 0, "impact_coeff": 0},
        }
    )
    ledger = Ledger(ds, cfg)
    q = build_qp_inputs(ds, cfg, ledger, 0, ledger.nav(0), alpha_vector(ds, cfg, 0, 3), True)
    free = solve_qp(q)
    limit = 0.8 * tracking_error(q, free.w)
    held = solve_qp(replace(q, te_limit=limit))
    assert held.ok and tracking_error(q, held.w) <= limit + 1e-5
    # A limit no portfolio can meet is passed by as little as possible, not failed.
    floor = solve_qp(replace(q, te_limit=1e-6))
    assert floor.ok and tracking_error(q, floor.w) < tracking_error(q, held.w)


def test_lowest_cost_per_trade_and_daily_engine_refuses_reinvested_savings():
    from talsopt.backtest import run_backtest
    from talsopt.model import kappa_vector

    ds = generate("small")
    kappa = kappa_vector(ds, resolve_config({"costs": {"min_cost_bps": 4}}))
    assert kappa.min() >= 4e-4 - 1e-12
    with pytest.raises(ValueError, match="monthly engine only"):
        run_backtest(ds, {"tax": {"savings_growth": "strategy"}})
    with pytest.raises(ValueError, match="monthly engine only"):
        run_backtest(ds, {"tilt": {"mode": "exposure", "exposure": 0.3}})


def test_tracking_error_retry():
    ds = generate("small")
    cfg = resolve_config(
        {
            "tilt": {"strength": 3},
            "risk": {"aversion": 1, "te_max": 0.09},
            "tax": {"aversion": 0},
            "costs": {"spread_mult": 0, "impact_coeff": 0},
        }
    )
    ledger = Ledger(ds, cfg)
    q = build_qp_inputs(ds, cfg, ledger, 0, ledger.nav(0), alpha_vector(ds, cfg, 0, 3), True)
    unconstrained = deepcopy(cfg)
    unconstrained["risk"]["te_max"] = None
    first = optimize_rebalance(q, unconstrained)
    result = optimize_rebalance(q, cfg)
    assert tracking_error(q, result.w) <= tracking_error(q, first.w) + 1e-7
    assert tracking_error(q, result.w) <= 0.09 * (1 + 1e-6) or "cap not reached" in result.warning
    assert result.gamma_used >= q.gamma
