import json

import numpy as np
import pytest

from talsopt.cli import main
from talsopt.config import resolve_config
from talsopt.corporate_actions import (
    capital_gain_distribution,
    cash_with_stock_kept,
    merger,
    reduce_basis,
    spin_off,
)
from talsopt.factor_risk_model import FactorRiskModel
from talsopt.ledger import Ledger
from talsopt.lots import Lot
from talsopt.monthly_backtest import _Prices, run_monthly_backtest
from talsopt.monthly_data import RETURNS, STOCKS, load_monthly_data
from talsopt.schema import DatasetError
from talsopt.synth_monthly import monthly_frames, write_monthly_data

TODAY = 20000
# Index members at their weights: no tilt, shorts, trading costs or taxes.
PASSIVE = {
    "tilt": {"strength": 0},
    "exposure": {
        "long_max": 1.0,
        "short_max": 0,
        "net_min": 0.999999,
        "net_max": 1.0,
        "beta_tol": 5,
        "sector_active_max": 1,
        "turnover_max": 100,
        "participation_max": 1000,
        "max_pos_long": 1,
        "book_rule": "ceiling",
    },
    "costs": {"spread_mult": 0, "impact_coeff": 0},
    "tax": {"st_rate": 0, "lt_rate": 0, "div_rate": 0, "aversion": 0, "wash_sale": False},
    "risk": {"aversion": 1000},
}
TILTED = {"exposure": {"max_pos_long": 0.08}}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_monthly_data(tmp_path_factory.mktemp("monthly"), stocks=60, months=30, seed=7)


@pytest.fixture(scope="module")
def data(folder):
    return load_monthly_data(folder)


def account(*lots, cash=0.0, price=50.0):
    """A three-stock ledger holding the given (asset, shares, basis, days held) lots."""
    prices = _Prices(
        ["a", "b", "c"],
        np.array([TODAY, TODAY + 30]),
        np.full((2, 3), price),
        np.zeros(3),
        {},
        [],
    )
    ledger = Ledger(prices, resolve_config({"tax": {"wash_sale": False}}), 0, {})
    ledger.cash = cash
    for asset, shares, basis, held in lots:
        day = TODAY - held
        ledger.book.add(Lot(asset, abs(shares), shares < 0, basis, day, day, 0))
    return ledger


def test_stock_merger_moves_cost_and_holding_period():
    ledger = account((0, 100, 30.0, 500))
    assert merger(ledger, 0, 1, 0.5, 0.0, 50.0, 50.0, 0, TODAY) == "tax_free_exchange"
    (lot,) = ledger.book.lots(1)
    assert (lot.shares, lot.basis, lot.acquire_day) == (50.0, 60.0, TODAY - 500)
    assert ledger.book.position_shares(0) == 0 and ledger.counters.lt_gain == 0


def test_cash_and_stock_merger_taxes_gain_up_to_the_cash():
    ledger = account((0, 100, 30.0, 500))
    assert merger(ledger, 0, 1, 0.5, 20.0, 30.0, 50.0, 0, TODAY) == "exchange_with_cash"
    (lot,) = ledger.book.lots(1)
    # Gain of 20 per share, all of it covered by the 20 of cash: the cost does not change.
    assert ledger.counters.lt_gain == pytest.approx(2000)
    assert lot.shares * lot.basis == pytest.approx(3000)
    assert ledger.cash == pytest.approx(2000)


def test_cash_and_stock_merger_does_not_allow_a_loss():
    ledger = account((0, 100, 90.0, 10))
    merger(ledger, 0, 1, 1.0, 20.0, 30.0, 50.0, 0, TODAY)
    (lot,) = ledger.book.lots(1)
    assert ledger.counters.st_loss == 0 and ledger.counters.st_gain == 0
    assert lot.basis == pytest.approx(70.0)


def test_mostly_cash_merger_is_a_sale():
    ledger = account((0, 100, 30.0, 500))
    assert merger(ledger, 0, 1, 0.1, 45.0, 5.0, 50.0, 0, TODAY) == "sold_and_rebought"
    (lot,) = ledger.book.lots(1)
    assert ledger.counters.lt_gain == pytest.approx(2000)
    assert (lot.shares, lot.basis, lot.acquire_day) == (pytest.approx(10), 50.0, TODAY)
    assert ledger.cash + lot.shares * lot.basis == pytest.approx(5000)


def test_merger_without_prices_for_the_new_stock_is_a_sale():
    ledger = account((0, -100, 80.0, 40), cash=8000)
    assert merger(ledger, 0, -1, 0.0, 0.0, 0.0, 50.0, 0, TODAY) == "sold"
    assert ledger.cash == pytest.approx(3000) and ledger.counters.st_gain == pytest.approx(3000)


def test_spin_off_splits_cost_and_keeps_holding_period():
    ledger = account((0, 100, 40.0, 400))
    spin_off(ledger, 0, 1, 0.5, 0.25, 12.0, TODAY)
    (parent,), (child,) = ledger.book.lots(0), ledger.book.lots(1)
    assert parent.basis == pytest.approx(30.0)
    assert (child.shares, child.basis, child.acquire_day) == (50.0, 20.0, TODAY - 400)
    assert parent.shares * parent.basis + child.shares * child.basis == pytest.approx(4000)
    assert ledger.counters.lt_gain == 0


def test_spin_off_without_prices_is_taken_in_cash():
    ledger = account((0, -100, 40.0, 40), cash=8000)
    spin_off(ledger, 0, -1, 0.5, 0.25, 12.0, TODAY)
    # A short pays the value away: 12 paid against a quarter of the 40 sale price.
    assert ledger.cash == pytest.approx(6800)
    assert ledger.counters.st_loss == pytest.approx(200)
    assert ledger.book.lots(0)[0].basis == pytest.approx(30.0)


def test_special_payments():
    ledger = account((0, 100, 2.0, 500))
    reduce_basis(ledger, 0, 3.0, TODAY)
    assert ledger.book.lots(0)[0].basis == 0 and ledger.counters.lt_gain == pytest.approx(100)
    capital_gain_distribution(ledger, 0, 1.0, TODAY)
    assert ledger.counters.lt_gain == pytest.approx(200) and ledger.cash == pytest.approx(400)
    short = account((0, -100, 40.0, 40), cash=8000)
    capital_gain_distribution(short, 0, 1.0, TODAY)
    assert short.counters.st_loss == pytest.approx(100) and short.cash == pytest.approx(7900)
    kept = account((0, 100, 45.0, 500))
    cash_with_stock_kept(kept, 0, 10.0, 50.0, TODAY)
    assert kept.counters.lt_gain == pytest.approx(1000)
    assert kept.book.lots(0)[0].basis == pytest.approx(45.0)


def test_passive_run_reproduces_the_benchmark(data):
    result = run_monthly_backtest(data, PASSIVE)
    equity = result.equity
    np.testing.assert_allclose(equity.nav_pre, equity.bench_pre, rtol=2e-5)
    assert result.summary["corporate_actions"].keys() >= {"sold", "tax_free_exchange"}
    assert result.summary["counts"]["failed_hold"] == 0


def test_tilted_run_keeps_the_book_sizes(data):
    result = run_monthly_backtest(data, TILTED)
    log = result.rebalance_log
    assert result.summary["counts"]["book_short"] == 0
    assert result.summary["counts"]["failed_hold"] == 0
    np.testing.assert_allclose(log.gross_long, 1.3, atol=0.002)
    np.testing.assert_allclose(log.gross_short, 0.3, atol=0.002)
    assert log.max_violation.max() < 1e-5
    check = result.summary["risk_model_check"]
    assert 0.5 < check["bias_statistic"] < 2
    assert json.dumps(result.summary, allow_nan=False)


def test_beta_band_and_industry_limit_default_to_five_percent():
    exposure = resolve_config({})["exposure"]
    assert exposure["beta_tol"] == 0.05  # beta between 0.95 and 1.05 times the index's beta
    assert exposure["sector_active_max"] == 0.05  # each industry within 5% of the index weight


def test_beta_band_and_industry_limit_hold_every_month(data):
    tight = {"exposure": {"max_pos_long": 0.08, "beta_tol": 0.03, "sector_active_max": 0.04}}
    result = run_monthly_backtest(data, tight)
    check = result.summary["limits_check"]
    assert check["beta_band_allowed"] == 0.03 and check["industry_limit_allowed"] == 0.04
    assert check["months_beta_outside"] == 0 and check["months_industry_outside"] == 0
    assert check["beta_gap_largest"] <= 0.03 + 1e-5
    assert check["industry_gap_largest"] <= 0.04 + 1e-5
    table = result.tables["limits_check"]
    assert len(table) == len(result.rebalance_log)
    gap = table.portfolio_beta - table.index_beta
    np.testing.assert_allclose(gap, table.beta_gap, atol=1e-9)


def test_stocks_outside_the_index_are_never_increased(data):
    result = run_monthly_backtest(data, TILTED)
    weights = result.weights
    outside = weights[weights.benchmark_weight == 0]
    assert len(outside)
    assert np.all(outside.weight_after.abs() <= outside.weight_before.abs() + 1e-6)


def test_later_data_does_not_change_earlier_trades(folder, tmp_path):
    frames = monthly_frames(stocks=60, months=30, seed=7)
    cut = sorted(frames[STOCKS].date.unique())[18]
    stocks, returns = frames[STOCKS], frames[RETURNS]
    later = stocks.date > cut
    stocks.loc[later, "score_value"] = -stocks.loc[later, "score_value"]
    stocks.loc[later, "beta"] = stocks.loc[later, "beta"] * 1.5
    after = returns.date >= cut
    returns.loc[after, "return_total"] = returns.loc[after, "return_total"] * 3
    for name, frame in frames.items():
        frame.to_csv(tmp_path / name, index=False, float_format="%.12g")
    base = run_monthly_backtest(load_monthly_data(folder), TILTED).weights
    changed = run_monthly_backtest(load_monthly_data(tmp_path), TILTED).weights
    old, new = base[base.date <= cut], changed[changed.date <= cut]
    assert list(old.asset_id) == list(new.asset_id)
    np.testing.assert_allclose(old.weight_after, new.weight_after, atol=1e-7)


def test_risk_model_uses_only_finished_months(data):
    model = FactorRiskModel(data)
    before = model.covariance(12)[0]
    model.factor_returns[11:] = 1.0
    np.testing.assert_array_equal(model.covariance(12)[0], before)
    X, variances, specific = model.for_optimizer(12, np.arange(20))
    exposures = model.exposures(12, np.arange(20))
    np.testing.assert_allclose(X**2 @ variances, np.diag(exposures @ before @ exposures.T))
    assert variances[0] == 0 and np.all(specific > 0)


def test_tracking_error_target(data):
    def run(target):
        tilt = {"mode": "te_target", "te_target": target}
        return run_monthly_backtest(data, {"tilt": tilt, **TILTED}).summary

    assert run(0.07)["calibrated_te"] == pytest.approx(0.07, abs=0.002)
    # A 130/30 book on few stocks cannot get this close to the index, and the run says so.
    floor = run(0.01)
    assert floor["calibrated_te"] > 0.02
    assert any("minimum feasible" in w for w in floor["warnings"])


def test_held_portfolio_stays_within_the_target_tracking_error(data):
    tilt = {"mode": "te_target", "te_target": 0.07, "limit_te_at_target": True}
    cfg = {"tilt": tilt, "risk": {"horizon_years": 1}, **TILTED}
    summary = run_monthly_backtest(data, cfg).summary
    check = summary["risk_model_check"]
    assert check["te_limit"] == 0.07 and check["months_predicted_te_above_limit"] == 0
    assert check["predicted_te_max"] <= 0.07 + 1e-4
    assert check["realized_over_predicted_te"] > 0
    assert summary["counts"]["failed_hold"] == 0 and summary["counts"]["book_short"] == 0
    # Below the lowest risk a 130/30 book can reach, the limit gives way and the run counts it.
    tilt = {**tilt, "te_target": 0.01}
    low = run_monthly_backtest(data, {**cfg, "tilt": tilt}).summary
    assert low["risk_model_check"]["months_predicted_te_above_limit"] > 0
    assert low["counts"]["failed_hold"] == 0 and low["counts"]["book_short"] == 0


def test_reinvested_tax_savings_change_after_tax_results_only(data):
    cash = run_monthly_backtest(data, TILTED)
    reinvested = run_monthly_backtest(data, {**TILTED, "tax": {"savings_growth": "strategy"}})
    np.testing.assert_allclose(cash.weights.weight_after, reinvested.weights.weight_after)
    a, b = cash.summary["pre_liquidation"], reinvested.summary["pre_liquidation"]
    assert a["excess_pretax"] == pytest.approx(b["excess_pretax"])
    assert a["excess_aftertax"] != pytest.approx(b["excess_aftertax"], abs=1e-9)


def test_lowest_cost_per_trade_raises_trading_cost(data):
    plain = run_monthly_backtest(data, TILTED).summary["pre_liquidation"]
    floor = run_monthly_backtest(data, {**TILTED, "costs": {"min_cost_bps": 30}})
    assert (
        floor.summary["pre_liquidation"]["trading_cost_bps_per_year"]
        > plain["trading_cost_bps_per_year"]
    )
    trades = floor.trades
    assert (trades.cost_dollars >= 0.003 * trades.dollars * (1 - 1e-9)).all()


def test_unreachable_tracking_error_target_is_reported_not_raised(data):
    # A long-only book capped at 8% per stock cannot run 20% active risk, however strong the tilt.
    long_only = {
        "tilt": {"mode": "te_target", "te_target": 0.2},
        "exposure": {"long_max": 1.0, "short_max": 0, "max_pos_long": 0.08},
    }
    summary = run_monthly_backtest(data, long_only).summary
    assert any("unreachable" in w for w in summary["warnings"])
    assert summary["calibrated_te"] < 0.2
    # The tilt stops where more of it adds no risk; it does not grow year after year.
    assert summary["calibrated_tilt"] < 1000
    assert summary["counts"]["failed_hold"] == 0


def test_turnover_limit_is_lifted_only_when_nothing_else_works(data):
    tight = {"exposure": {"max_pos_long": 0.08, "turnover_max": 0.0001}}
    result = run_monthly_backtest(data, tight)
    counts = result.summary["counts"]
    assert counts["turnover_limit_lifted"] > 0 and counts["failed_hold"] == 0
    assert not any("constraint violation" in w for w in result.summary["warnings"])
    assert result.rebalance_log.gross_long.max() <= 1.3 + 1e-5


def test_appreciated_start_and_liquidation(data):
    result = run_monthly_backtest(
        data,
        {
            **TILTED,
            "run": {
                "start_mode": "appreciated",
                "liquidate_at_end": True,
                "start_date": "2000-03-01",
                "end_date": "2001-03-01",
            },
        },
    )
    assert result.equity.date.iloc[0] >= "2000-03-01" and len(result.equity) == 13
    assert result.equity.long_weight.iloc[-1] == 0
    assert "post_liquidation" in result.summary


def test_command_line_and_missing_column(folder, tmp_path, capsys):
    out = tmp_path / "out"
    config = tmp_path / "config.json"
    config.write_text(json.dumps(TILTED), encoding="utf-8")
    main(["run", "--data", str(folder), "--config", str(config), "--out", str(out)])
    assert (out / "corporate_actions.csv").is_file() and (out / "risk_check.csv").is_file()
    main(["validate-data", "--data", str(folder)])
    assert "months" in capsys.readouterr().out
    frames = monthly_frames(stocks=40, months=4)
    frames[STOCKS] = frames[STOCKS].drop(columns="beta")
    for name, frame in frames.items():
        frame.to_csv(tmp_path / name, index=False)
    with pytest.raises(DatasetError, match="beta"):
        load_monthly_data(tmp_path)


def test_compounded_after_tax_basis_by_hand():
    from talsopt.after_tax_bases import SIDES, after_tax_results

    path = {
        "nav": [100.0, 110.0, 99.0],
        "cash_return": [0.0, 0.01, 0.01],
        "capital_tax_st": [0.0, 2.0, -1.0],  # 2 paid in month 1, 3 saved in month 2
        "capital_tax_lt": [0.0, 0.0, 0.0],
        "dividend_tax": [0.0, 0.0, 0.5],
        "trading_cost": [0.1, 0.1, 0.2],
        "borrow_cost": [0.0, 0.05, 0.1],
        "tax_account": [0.0, 0.0, 0.0],
        "bench_value": [100.0, 105.0, 103.0],
        "bench_dividend_tax": [0.0, 0.3, 0.6],
        "bench_tax_account": [0.0, 0.0, 0.0],
        **{k: [0.0, 0.0, 0.0] for k in SIDES},
    }
    sale = {"nav_before": 99.0, "nav_after": 98.9, "capital_tax": 5.0, "bench_tax": 1.0}
    out = after_tax_results(path, sale, 100.0)

    def cagr(value):  # two months = 1/6 of a year
        return (value / 100) ** 6 - 1

    wealth = 100 * (110 - 2) / 100 * (99 + 2.5) / 110
    bench = 100 * (105 - 0.3) / 100 * (103 - 0.3) / 105
    pre, post = out["pre"], out["post"]
    assert pre["cagr_aftertax_compounded"] == pytest.approx(cagr(wealth))
    assert pre["cagr_bench_aftertax_compounded"] == pytest.approx(cagr(bench))
    assert pre["tax_alpha_compounded"] == pytest.approx(
        cagr(wealth) - cagr(bench) - (cagr(99) - cagr(103))
    )
    assert post["cagr_aftertax_compounded"] == pytest.approx(cagr(wealth * (98.9 - 5) / 99))
    assert post["cagr_bench_aftertax_compounded"] == pytest.approx(cagr(bench * (1 - 1 / 103)))
    # Side account at the T-bill rate: -2 after month 1, then -2 * 1.01 + 2.5 = 0.48.
    assert pre["cagr_aftertax_side_account_at_tbill"] == pytest.approx(cagr(99.48))
    assert pre["cagr_bench_aftertax_side_account_at_tbill"] == pytest.approx(cagr(103 - 0.603))
    assert post["cagr_aftertax_side_account_at_tbill"] == pytest.approx(cagr(98.9 + 0.48 - 5))
    gross = 100 * 100.1 / 100 * 110.05 / 100 * 99.15 / 110
    assert pre["cagr_pretax_gross_of_costs"] == pytest.approx(cagr(gross))


def test_monthly_path_scores_the_tbill_basis_exactly_and_trades_do_not_change(data):
    from talsopt.after_tax_bases import SIDES

    book = {
        "exposure": {"max_pos_long": 0.08, "long_max": 1.3, "short_max": 0.3},
        "run": {"liquidate_at_end": True},
    }
    tbill = run_monthly_backtest(data, {**book, "tax": {"savings_growth": "cash"}})
    reinvested = run_monthly_backtest(data, {**book, "tax": {"savings_growth": "strategy"}})
    np.testing.assert_allclose(tbill.weights.weight_after, reinvested.weights.weight_after)
    scored = reinvested.summary["after_tax_bases"]
    for stage, name in (("pre", "pre_liquidation"), ("post", "post_liquidation")):
        engine = tbill.summary[name]
        assert scored[stage]["cagr_aftertax_side_account_at_tbill"] == pytest.approx(
            engine["cagr_aftertax"], abs=1e-12
        )
        assert scored[stage]["cagr_bench_aftertax_side_account_at_tbill"] == pytest.approx(
            engine["cagr_bench_aftertax"], abs=1e-12
        )
    # The path and the final sale hold every tax and every realized gain and loss.
    path, sale = reinvested.tables["monthly_path"], reinvested.summary["liquidation"]
    post = reinvested.summary["post_liquidation"]
    last = path.iloc[-1]
    taxes = last.capital_tax_st + last.capital_tax_lt + last.dividend_tax + sale["capital_tax"]
    assert taxes == pytest.approx(post["tax_paid_total"])
    for term in ("st", "lt"):
        for kind in ("gain", "loss"):
            total = sum(last[k] + sale[k] for k in SIDES if k.endswith(f"_{term}_{kind}"))
            assert total == pytest.approx(post[f"cum_{term}_{kind}"])
    assert reinvested.summary["active_exposures_mean"]["beta"] == pytest.approx(0, abs=0.06)


def test_limited_outside_gains_carry_a_loss_forward():
    from talsopt.dates import days_from_iso

    prices = _Prices(
        ["a"], np.array([TODAY, TODAY + 30]), np.full((2, 1), 50.0), np.zeros(1), {}, []
    )
    cfg = resolve_config(
        {
            "tax": {
                "investor_type": "limited_gains",
                "outside_gains_annual": 0.1,  # 100 a year on a start of 1000
                "st_rate": 0.4,
                "lt_rate": 0.2,
                "wash_sale": False,
            },
            "run": {"initial_nav": 1000},
        }
    )
    ledger = Ledger(prices, cfg, 0, {})
    first, second = days_from_iso("2024-12-01"), days_from_iso("2025-03-01")
    # A 150 short-term loss uses all 100 of this year's outside gains and carries 50 forward.
    assert ledger.capital_tax_on(-150.0, False, first) == pytest.approx(-0.2 * 100)
    # Next year: a 30 short-term gain plus the carried 50 loss leaves a 20 loss against 100 of gains.
    assert ledger.capital_tax_on(30.0, False, second) == pytest.approx(0.2 * 80 - 0.2 * 100)
    # Taking back 10 of the first year's loss (a wash sale) shrinks the carry, so next year pays 2 more.
    assert ledger.capital_tax_on(10.0, False, first) == pytest.approx(0.2 * 10)


def test_ample_outside_gains_tax_like_a_long_term_only_investor(data):
    book = {**TILTED, "run": {"liquidate_at_end": True}}
    only = run_monthly_backtest(data, {**book, "tax": {"investor_type": "lt_only"}})
    ample = run_monthly_backtest(
        data, {**book, "tax": {"investor_type": "limited_gains", "outside_gains_annual": 100}}
    )
    np.testing.assert_allclose(only.weights.weight_after, ample.weights.weight_after)
    a, b = only.summary["post_liquidation"], ample.summary["post_liquidation"]
    assert a["tax_paid_total"] == pytest.approx(b["tax_paid_total"], abs=1e-6)
    none = run_monthly_backtest(
        data, {**book, "tax": {"investor_type": "limited_gains", "outside_gains_annual": 0}}
    )
    # With no outside gains a loss can only offset the portfolio's own gains, now or later, so the
    # capital tax paid so far is never below zero.
    path = none.tables["monthly_path"]
    assert ((path.capital_tax_st + path.capital_tax_lt) >= -1e-6).all()


def test_aged_start_continues_from_an_earlier_runs_book(data):
    from talsopt.dates import iso_from_days

    switch = iso_from_days(data.dates[12])
    zero_tilt = {"tilt": {"strength": 0}, "exposure": {"max_pos_long": 0.08}}
    aging = run_monthly_backtest(data, {**zero_tilt, "run": {"end_date": switch}})
    book = aging.final_book
    assert book["date"] == switch and book["lots"]
    aged = {**TILTED, "run": {"start_mode": "aged", "start_date": switch, "liquidate_at_end": True}}
    result = run_monthly_backtest(data, aged, start_book=book)
    first = result.weights[result.weights.date == switch]
    assert first.weight_before.sum() == pytest.approx(1 - book["cash"] / book["nav"])
    assert result.summary["post_liquidation"]["cagr_pretax"] is not None
    with pytest.raises(ValueError, match="aged start needs start_book"):
        run_monthly_backtest(data, aged)
    later = {**aged, "run": {**aged["run"], "start_date": iso_from_days(data.dates[13])}}
    with pytest.raises(ValueError, match="ended on this start date"):
        run_monthly_backtest(data, later, start_book=book)


def test_tilt_search_near_the_lowest_risk_is_not_taken_for_the_top():
    # A leveraged book has a floor of risk; a weak tilt adds little to it, so one doubling adds almost
    # nothing. That must not be read as the book's most risk: each doubling adds more than the last.
    from talsopt.monthly_backtest import search_tilt_multiplier

    def evaluate(m):
        return float(np.hypot(0.05, 0.01 * m))

    m, te, warning = search_tilt_multiplier(evaluate, 0.06, 0.05)
    assert warning == ""
    assert te == pytest.approx(0.06, abs=1e-3)  # the calibration tolerance
    assert m == pytest.approx(np.sqrt(0.06**2 - 0.05**2) / 0.01, rel=0.05)


def test_tilt_search_stops_at_the_most_risk_the_book_allows():
    from talsopt.monthly_backtest import MOST_RISK_SHARE, search_tilt_multiplier

    def evaluate(m):  # rises from 1% and levels off at 4%
        return 0.01 + 0.03 * m / (m + 0.5)

    m, te, warning = search_tilt_multiplier(evaluate, 0.06, 1.0)
    assert "unreachable" in warning
    assert te >= MOST_RISK_SHARE * 0.04 - 2e-3
    assert m < 64  # the tilt does not grow without end
    # From a much weaker tilt carried from the year before, eight doublings may not reach the top;
    # the year after starts from where this one stopped.
    m_weak, _, warning_weak = search_tilt_multiplier(evaluate, 0.06, 0.01)
    assert "unreachable" in warning_weak
    assert m_weak <= 0.01 * 2**8
    _, te_next, _ = search_tilt_multiplier(evaluate, 0.06, m_weak)
    assert te_next >= MOST_RISK_SHARE * 0.04 - 2e-3


LONG_ONLY = {"long_max": 1.0, "short_max": 0.0, "max_pos_long": 0.08}


@pytest.mark.parametrize("books", [{}, LONG_ONLY], ids=["130/30", "100/0"])
def test_pinned_signal_exposure_is_held_every_month(data, books):
    cfg = {
        "tilt": {"mode": "exposure", "exposure": 0.3},
        "exposure": {**TILTED["exposure"], **books},
    }
    summary = run_monthly_backtest(data, cfg).summary
    assert summary["counts"]["exposure_target_missed"] == 0
    assert summary["counts"]["failed_hold"] == 0
    assert summary["signal_exposure_min"] >= 0.3 * 0.99 - 1e-4
    assert summary["signal_exposure_mean"] == pytest.approx(0.3, abs=0.003)
    assert summary["calibrated_tilt"] == 0


def test_pinned_exposure_takes_more_risk_only_for_more_exposure(data):
    # Long-only: in this small universe a 130/30 book's least risk is above what the tilt adds.
    def risk(level):
        cfg = {"tilt": {"mode": "exposure", "exposure": level}, "exposure": LONG_ONLY}
        return run_monthly_backtest(data, cfg).summary["risk_model_check"]["predicted_te_mean"]

    assert risk(0.15) < risk(0.45)


def test_out_of_reach_exposure_is_reported_not_raised(data):
    cfg = {"tilt": {"mode": "exposure", "exposure": 8.0}, "exposure": LONG_ONLY}
    summary = run_monthly_backtest(data, cfg).summary
    assert summary["counts"]["exposure_target_missed"] > 0
    assert summary["signal_exposure_mean"] < 8
    assert any("Pinned signal exposure not reached" in w for w in summary["warnings"])


def test_exposure_floor_is_never_crossed_and_never_tighter_than_pinning(data):
    def run(bound):
        tilt = {"mode": "exposure", "exposure": 0.05, "exposure_bound": bound}
        return run_monthly_backtest(data, {"tilt": tilt, **TILTED}).summary

    floor, pinned = run("at_least"), run("equal")
    assert floor["counts"]["exposure_target_missed"] == 0
    assert floor["signal_exposure_min"] >= 0.05 * 0.99 - 1e-4
    assert floor["signal_exposure_mean"] >= pinned["signal_exposure_mean"] - 1e-4


def test_zero_tilt_opens_new_shorts_in_the_lowest_signal_stocks(data):
    # With the tilt off, the side rule still follows the signal: the book leans to it like the
    # least-risk pinned book, not to the data order.
    books = {**TILTED["exposure"], "long_max": 1.3, "short_max": 0.3}
    zero = {"tilt": {"mode": "scale", "strength": 0.0}, "exposure": books}
    least = {
        "tilt": {"mode": "exposure", "exposure": 0.0, "exposure_bound": "at_least"},
        "exposure": books,
    }
    off = run_monthly_backtest(data, zero).summary
    floor = run_monthly_backtest(data, least).summary
    assert off["calibrated_tilt"] == 0
    assert off["signal_exposure_mean"] > 0
    assert off["signal_exposure_mean"] == pytest.approx(floor["signal_exposure_mean"], abs=0.05)
