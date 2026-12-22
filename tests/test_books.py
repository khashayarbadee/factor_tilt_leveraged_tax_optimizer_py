"""Full sales, required book sizes, netting for lt_only investors and solver rounding.

Expected tax amounts are hand calculations shown in the comments.
"""

import numpy as np
import pytest
from test_reference import ledger_days, qinputs

from talsopt.backtest import run_backtest
from talsopt.book import book_sides
from talsopt.config import ConfigError, resolve_config
from talsopt.dates import iso_from_days
from talsopt.execution import execute
from talsopt.inputs import build_qp_inputs
from talsopt.ledger import Ledger
from talsopt.model import alpha_vector
from talsopt.qp import solve_qp
from talsopt.synth import generate
from talsopt.tax import Rates, lot_tax_rate


@pytest.mark.parametrize("side", [1, -1])
def test_full_sale_leaves_nothing_behind(side):
    ds = generate("tiny")
    ledger = Ledger(ds, resolve_config())
    for shares in (33.3333333, 0.1, 7.7777777):  # several lots with awkward sizes
        ledger.open_position(0, side * shares, 0)
    target = np.zeros(ds.n)
    target[0] = side * 1e-9  # what a solver returns for "nothing"
    execute(ledger, 0, ledger.nav(0), target)
    assert ledger.book.lots(0) == []
    assert ledger.positions()[0] == 0


def small_run(days, run=None, exposure=None):
    ds = generate("small")
    cfg = resolve_config(
        {
            "run": {"end_date": iso_from_days(ds.dates[days - 1]), **(run or {})},
            "exposure": exposure or {},
        }
    )
    return run_backtest(ds, cfg)


@pytest.mark.parametrize("long,short", [(1.0, 0.0), (1.3, 0.3), (1.5, 0.5)])
def test_required_books_are_held(long, short):
    result = small_run(252, exposure={"long_max": long, "short_max": short})
    log = result.rebalance_log
    assert log.gross_long.to_numpy() == pytest.approx(long, abs=1e-4)
    assert log.gross_short.to_numpy() == pytest.approx(short, abs=1e-4)
    assert (log.status == "optimal").all()
    assert result.summary["counts"]["book_short"] == 0


def test_appreciated_start_sells_holdings_to_build_the_short_book():
    result = small_run(126, run={"start_mode": "appreciated"})
    log = result.rebalance_log
    # Every stock starts long, and a holding cannot turn short within one rebalance.
    assert log.gross_short.iloc[0] == pytest.approx(0, abs=1e-6)
    assert log.gross_short.iloc[2:].to_numpy() == pytest.approx(0.3, abs=1e-4)
    assert result.summary["counts"]["book_short"] >= 1


def test_required_books_must_fit_the_net_limits():
    with pytest.raises(ConfigError):
        resolve_config({"exposure": {"long_max": 1.3, "short_max": 0.2}})
    resolve_config({"exposure": {"long_max": 1.3, "short_max": 0.2, "book_rule": "ceiling"}})


def test_flat_stocks_open_on_one_side_only():
    n = 10
    none = np.zeros(n, dtype=bool)
    block_long, block_short, exits = book_sides(
        np.zeros(n),
        np.arange(n, dtype=float),
        np.full(n, 0.5),
        np.full(n, 0.2),
        np.full(n, 1.0),
        1.3,
        0.3,
        none,
        none,
        none,
    )
    assert (block_long ^ block_short).all()
    assert block_long[0] and not block_short[0]  # lowest forecast: short only
    assert block_short[-1] and not block_long[-1]
    assert not exits.any()


@pytest.mark.parametrize("start", ["cash", "appreciated"])
def test_both_solvers_agree_on_a_required_book(start):
    ds = generate("small")
    cfg = resolve_config({"run": {"start_mode": start}})
    ledger = Ledger(ds, cfg)
    q = build_qp_inputs(ds, cfg, ledger, 0, ledger.nav(0), alpha_vector(ds, cfg, 0, 1), True)
    a, b = solve_qp(q), solve_qp(q, backend="osqp")
    assert a.ok and b.ok
    assert b.w == pytest.approx(a.w, abs=5e-4)
    assert b.objective == pytest.approx(a.objective, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("gain_first", [True, False])
def test_lt_only_nets_short_term_items_within_a_year(gain_first):
    # $3,000 short-term gain and $3,000 short-term loss in one year: no tax.
    ledger = ledger_days([0, 40], [100, 130], wash=False, investor="lt_only")
    ledger.open_position(0, 100, 0)  # long: gains 3,000
    ledger.open_position(1, -100, 0)  # short: loses 3,000
    for asset in (0, 1) if gain_first else (1, 0):
        ledger.close_position(asset, 100, 1)
    assert ledger.counters.capital_tax == pytest.approx(0)
    assert ledger.tax_account == pytest.approx(0)


def test_lt_only_does_not_net_across_years():
    # Gain of 3,000 taxed at 40.8% in 1970; loss of 3,000 worth 23.8% in 1971.
    ledger = ledger_days([0, 40, 400], [100, 130, 100], wash=False, investor="lt_only")
    ledger.open_position(0, 100, 0)
    ledger.close_position(0, 100, 1)
    ledger.open_position(1, 100, 1)
    ledger.close_position(1, 100, 2)
    assert ledger.counters.capital_tax == pytest.approx(3000 * 0.408 - 3000 * 0.238)


def test_lt_only_wash_sale_restores_the_netting():
    ledger = ledger_days([0, 40, 45], [100, 80, 85], investor="lt_only")
    ledger.open_position(0, 100, 0)  # loses 2,000
    ledger.open_position(1, -150, 0)  # gains 3,000
    ledger.close_position(1, 150, 1)
    ledger.close_position(0, 100, 1)
    assert ledger.counters.capital_tax == pytest.approx(1000 * 0.408)
    ledger.open_position(0, 100, 2)  # wash sale: the loss is disallowed again
    assert ledger.counters.capital_tax == pytest.approx(3000 * 0.408)


def test_lt_only_optimizer_rate_follows_the_year_to_date_net():
    ledger = ledger_days([0, 40], [100, 80], wash=False, investor="lt_only")
    ledger.open_position(0, 100, 0)
    lot, rates = ledger.book.lots(0)[0], Rates(0.408, 0.238, 0.238)
    losing = [lot_tax_rate(lot, 80, 40, rates, "lt_only", st_net=x) for x in (0, 500)]
    assert losing == pytest.approx([0.238 * -0.25, 0.408 * -0.25])
    winning = [lot_tax_rate(lot, 125, 40, rates, "lt_only", st_net=x) for x in (0, -500)]
    assert winning == pytest.approx([0.408 * 0.2, 0.238 * 0.2])


def test_solver_rounding_does_not_trigger_the_fallback(monkeypatch):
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

    def stage2_a_hair_lower(inp, signs=None, **kwargs):
        result = real(inp, **kwargs)
        if signs is not None:
            result.objective -= 1.5e-9
        return result

    monkeypatch.setattr(opt, "solve_qp", stage2_a_hair_lower)
    assert opt.optimize_rebalance(q, resolve_config()).status == "optimal"


def test_a_wider_short_zone_lets_more_stocks_open_short():
    n = 40
    none = np.zeros(n, dtype=bool)

    def short_only(share):
        block_long, block_short, _ = book_sides(
            np.zeros(n),
            np.arange(n, dtype=float),
            np.full(n, 0.1),
            np.full(n, 0.05),
            np.full(n, 1.0),
            1.3,
            0.3,
            none,
            none,
            none,
            zone_share=share,
        )
        return np.flatnonzero(block_long & ~block_short)

    default, wide = short_only(None), short_only(0.5)
    assert len(wide) > len(default)
    assert set(default) <= set(wide)
    assert wide.max() < n // 2 + 1  # still the lowest forecasts only
