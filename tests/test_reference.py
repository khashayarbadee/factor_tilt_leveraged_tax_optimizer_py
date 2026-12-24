"""Known answers, worked out by hand or in closed form, apart from the code."""

import numpy as np
import pytest

from talsopt.config import resolve_config
from talsopt.dates import days_from_iso, iso_from_days, weekday_dates
from talsopt.ledger import Ledger
from talsopt.lots import Lot
from talsopt.optimizer import optimize_rebalance
from talsopt.qp import QpInputs, solve_qp
from talsopt.rng import Xoshiro256ss
from talsopt.synth import generate
from talsopt.tax import Rates, is_long_term, lot_tax_rate


def test_random_numbers_dates_and_made_up_data():
    rng = Xoshiro256ss(42)
    assert [rng.uniform() for _ in range(3)] == pytest.approx(
        [0.08386297105988216, 0.3789802506626686, 0.6800434110281394], rel=1e-12
    )
    rng = Xoshiro256ss(42)
    assert [rng.normal() for _ in range(3)] == pytest.approx(
        [-0.303263064678738, 0.28846173882942383, 1.3438117634372806], rel=1e-12
    )
    dates = weekday_dates(days_from_iso("2015-01-05"), 1260)
    assert [iso_from_days(dates[i]) for i in [0, 5, 21, 62, 251, 1259]] == [
        "2015-01-05",
        "2015-01-12",
        "2015-02-03",
        "2015-04-01",
        "2015-12-22",
        "2019-11-01",
    ]
    d = generate("tiny")
    assert d.X[:3, 0] == pytest.approx(
        [0.9393473870642524, 1.0576923477658848, 1.268762352687456], rel=1e-9
    )
    for observed, expected in [
        (d.idio_vol[0], 0.16104322238583627),
        (d.shares_out[0], 7071811.565875493),
        (d.half_spread_bps[0], 6.294441644022711),
        (d.borrow_fee_annual[0], 0.02614535618268739),
        (d.close[0, 0], 129.04261744716047),
        (d.close[-1, 0], 130.86849351687985),
        (d.close[0, 1], 72.05528699662696),
        (d.close[-1, 7], 81.41726552673128),
        (d.close[-1].sum(), 603.3570704373551),
        (d.dividend[62, 0], 1.4322792714971408),
        (d.adv_usd[0, 0], 4017105.6075665895),
        (d.signals[0, 0, 0], 0.181817596772398),
        (d.signals[3, 1, 1], -0.8284272993748836),
    ]:
        assert observed == pytest.approx(expected, rel=1e-9)


def qinputs(X, D, wb, alpha, w0=None, lot_asset=(), lot_v=(), lot_T=(), tax=0.0):
    n = len(wb)
    zero = np.zeros(n)
    w0 = zero.copy() if w0 is None else np.array(w0)
    return QpInputs(
        np.array(X),
        np.array([0.0256, 0.04, 0.04]),
        np.array(D),
        np.array(wb),
        w0,
        np.sign(w0),
        np.array(alpha),
        1 / 12,
        10,
        tax,
        np.full(n, 0.0005 if tax else 0),
        zero.copy(),
        np.full(n, 0.01 if tax else 0),
        1e-6 if tax else 0,
        np.array(lot_asset, dtype=int),
        np.array(lot_v),
        np.array(lot_T),
        np.full(n, 5.0),
        np.full(n, 5.0),
        np.full(n, 50.0),
        50,
        50,
        0.99 if tax else 1,
        1.01 if tax else 1,
        10,
        np.argmax(np.array(X)[:, 1:], axis=1),
        10,
        None,
        0,
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=bool),
    )


@pytest.mark.parametrize("backend", ["clarabel", "osqp"])
def test_optimal_weights_in_closed_form(backend):
    q = qinputs(
        [[1, 1, 0], [1, 0, 1], [1, 0, 1]], [0.02, 0.03, 0.04], [1 / 3] * 3, [0.02, 0, -0.02]
    )
    r = solve_qp(q, backend=backend)
    assert r.ok
    assert r.w == pytest.approx([0.35772358, 0.34796748, 0.29430894], abs=1e-6)
    assert r.objective == pytest.approx(-5.2845531e-05, abs=1e-9)
    assert r.max_violation < 1e-6


@pytest.mark.parametrize("backend", ["clarabel", "osqp"])
def test_tax_aware_swap_and_short_cover_in_the_optimizer(backend):
    q = qinputs(
        [[1, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 1]],
        [0.01] * 4,
        [0.25] * 4,
        [0] * 4,
        [0.30, 0.20, 0.25, 0.25],
        range(4),
        [0.3, 0.2, 0.25, 0.25],
        [-0.102, 0.0476, 0.0238, 0.0238],
        1,
    )
    q.Ul[:] = 0.5
    q.long_max = 1
    q.short_max = 0
    q.beta_tol = 0.05
    r = optimize_rebalance(q, resolve_config(), backend)
    assert r.status == "optimal"
    assert r.f1 == pytest.approx(-0.0303011321, abs=1e-6)
    assert r.f2 == pytest.approx(-0.0298184036, abs=1e-6)
    assert r.w == pytest.approx([0, 0.46894681, 0.26052661, 0.26052661], abs=1e-4)
    assert r.signs.tolist() == [1, 0, 0, 0]
    assert q.lot_T @ r.qp.s == pytest.approx(-0.0306, abs=1e-6)
    add = solve_qp(q, np.array([-1, 0, 0, 0]), backend=backend)
    assert add.objective == pytest.approx(2.18e-05, abs=1e-6)
    q = qinputs(
        [[1, 1, 0], [1, 1, 0], [1, 0, 1]],
        [0.01] * 3,
        [1 / 3] * 3,
        [0] * 3,
        [-0.15, 0, 1],
        [0, 2],
        [0.15, 1],
        [-0.0816, 0.0238],
        1,
    )
    q.Ul[:] = 1.2
    q.Us[:] = 0.3
    q.long_max = 1.3
    q.short_max = 0.3
    q.beta_tol = 0.5
    r = optimize_rebalance(q, resolve_config(), backend)
    assert r.f1 == pytest.approx(0.0006290636, abs=1e-6)
    assert r.f2 == pytest.approx(0.0006290656, abs=1e-6)
    assert r.w == pytest.approx([0, 0.340733, 0.669267], abs=1e-4)
    assert q.lot_T @ r.qp.s == pytest.approx(-0.0043685, abs=1e-6)


def ledger_days(days, prices, wash=True, policy="ltfo", investor="full", deduct=False):
    ds = generate("tiny")
    ds.dates = np.asarray(days)
    ds.close = np.repeat(np.asarray(prices)[:, None], ds.n, axis=1).astype(float)
    ds.dividend = np.zeros_like(ds.close)
    cfg = resolve_config(
        {
            "tax": {
                "wash_sale": wash,
                "lot_policy": policy,
                "aversion": 0,
                "investor_type": investor,
                "deduct_short_dividends": deduct,
            }
        }
    )
    return Ledger(ds, cfg)


@pytest.mark.parametrize(
    "policy,investor,flow",
    [
        ("ltfo", "full", -1173),
        ("hifo", "full", -1122),
        ("fifo", "full", -119),
        ("ltfo", "lt_only", -952),
    ],
)
def test_tax_of_a_partial_sale_by_lot_policy(policy, investor, flow):
    ledger = ledger_days([1000], [100], False, policy, investor)
    for basis, hold in [(130, 400), (90, 500), (120, 100)]:
        ledger.book.add(Lot(0, 100, False, basis, 1000 - hold, 1000 - hold, 0))
    if investor == "full":
        assert [
            lot_tax_rate(l, 100, 1000, Rates(0.408, 0.238, 0.238), investor)
            for l in ledger.book.lots(0)
        ] == pytest.approx([-0.0714, 0.0238, -0.0816])
    ledger.close_position(0, 150, 0)
    assert ledger.counters.capital_tax == pytest.approx(flow, abs=1e-9)
    assert ledger.book.position_shares(0) == 150


def test_holding_term_short_cover_and_dividend_tax():
    day = days_from_iso("2024-03-01")
    l = Lot(0, 100, False, 100, day, day, 0)
    assert not is_long_term(l, days_from_iso("2025-03-01"))
    assert is_long_term(l, days_from_iso("2025-03-02"))
    ledger = ledger_days([0, 400], [100, 125], False)
    ledger.open_position(0, -100, 0)
    ledger.close_position(0, 100, 1)
    assert ledger.counters.capital_tax == pytest.approx(-1020)
    ledger = ledger_days([0, 400], [100, 80], False)
    ledger.open_position(0, -100, 0)
    ledger.close_position(0, 100, 1)
    assert ledger.counters.capital_tax == pytest.approx(816)
    for shares, deduct, cash, tax in [
        (100, False, 50, -11.9),
        (-100, False, -50, 0),
        (-100, True, -50, 20.4),
    ]:
        ledger = ledger_days([0, 1], [100, 100], False, deduct=deduct)
        ledger.open_position(0, shares, 0)
        ledger.ds.dividend[1, 0] = 0.5
        old = ledger.cash
        ledger.apply_dividends(1)
        assert ledger.cash - old == pytest.approx(cash)
        assert ledger.tax_account == pytest.approx(tax)


def test_wash_sale_when_bought_back_after_the_loss():
    l = ledger_days([0, 40, 50, 60], [100, 80, 85, 90])
    l.open_position(0, 100, 0)
    l.close_position(0, 100, 1)
    assert l.tax_account == pytest.approx(816)
    l.open_position(0, 100, 2)
    lot = l.book.lots(0)[0]
    assert (lot.basis, lot.acquire_day) == (105, 10)
    assert (l.counters.st_loss, l.tax_account, l.counters.wash) == pytest.approx((0, 0, 2000))
    l.close_position(0, 100, 3)
    assert (l.counters.st_loss, l.tax_account) == pytest.approx((1500, 612))


def test_wash_sale_from_a_purchase_before_the_loss():
    l = ledger_days([0, 40, 45], [100, 90, 80], policy="fifo")
    l.open_position(0, 100, 0)
    l.open_position(0, 100, 1)
    l.close_position(0, 100, 2)
    lot = l.book.lots(0)[0]
    assert (lot.basis, lot.acquire_day) == (110, -5)
    assert (l.counters.st_loss, l.tax_account, l.counters.wash) == pytest.approx((0, 0, 2000))


def test_partial_wash_sale_and_short_side_after_the_loss():
    l = ledger_days([0, 40, 50, 72], [100, 80, 85, 82])
    l.open_position(0, 100, 0)
    l.close_position(0, 100, 1)
    l.open_position(0, 40, 2)
    assert l.book.lots(0)[0].basis == 105
    assert l.book.lots(0)[0].acquire_day == 10
    assert (
        l.counters.st_loss,
        l.tax_account,
        l.counters.wash,
        l.loss_records[0].shares_unmatched,
    ) == pytest.approx((1200, 489.6, 800, 60))
    l.open_position(0, 60, 3)
    assert l.counters.st_loss == pytest.approx(1200)
    l = ledger_days([0, 40, 50], [100, 120, 115])
    l.open_position(0, -100, 0)
    l.close_position(0, 100, 1)
    l.open_position(0, -100, 2)
    assert l.book.lots(0)[0].basis == 95
    assert (l.counters.st_loss, l.tax_account, l.counters.wash) == pytest.approx((0, 0, 2000))


def test_wash_sale_from_a_short_opened_before_the_loss():
    # Short 100 at $100, then 100 more at $110. Buying back the first 100 at $120 loses $2,000, but the short of five
    # days earlier replaces it: no loss is allowed, and $20 a share comes off that short's proceeds.
    l = ledger_days([0, 40, 45, 60], [100, 110, 120, 100], policy="fifo")
    l.open_position(0, -100, 0)
    l.open_position(0, -100, 1)
    l.close_position(0, 100, 2)
    lot = l.book.lots(0)[0]
    assert (lot.basis, lot.acquire_day) == (90, -5)
    assert (l.counters.st_loss, l.tax_account, l.counters.wash) == pytest.approx((0, 0, 2000))
    # Covering the rest at $100 books the whole economic loss: 2,000 lost on the first short, 1,000 made on the second.
    l.close_position(0, 100, 3)
    assert (l.counters.st_loss, l.tax_account) == pytest.approx((1000, 408))


def test_part_of_a_lot_sold_at_a_loss_within_30_days_of_its_own_purchase():
    # 100 shares bought at $100; 40 of them sold at $80 after 20 days. The 60 shares left were bought in the same trade
    # and do not replace the 40, so the $800 loss counts in full.
    l = ledger_days([0, 20, 30], [100, 80, 85])
    l.open_position(0, 100, 0)
    l.close_position(0, 40, 1)
    assert [(lot.shares, lot.basis) for lot in l.book.lots(0)] == [(60, 100)]
    assert (l.counters.st_loss, l.tax_account, l.counters.wash) == pytest.approx((800, 326.4, 0))
    # Ten shares bought ten days later do replace ten of the 40: $200 of the loss moves into their cost.
    l.open_position(0, 10, 2)
    assert (l.counters.st_loss, l.tax_account, l.counters.wash) == pytest.approx((600, 244.8, 200))
    assert sorted(lot.basis for lot in l.book.lots(0)) == pytest.approx([100, 105])


@pytest.mark.parametrize("day,expected", [(70, 0), (71, 2000)])
def test_wash_window(day, expected):
    l = ledger_days([0, 40, day], [100, 80, 85])
    l.open_position(0, 100, 0)
    l.close_position(0, 100, 1)
    l.open_position(0, 100, 2)
    assert l.counters.st_loss == pytest.approx(expected)


def test_disposed_shares_cannot_replace_each_other():
    # Two loss lots closed on the same day. All 200 shares are disposed of,
    # so there are no replacement shares left and the whole $3,000 is realized.
    ledger = ledger_days([0, 40, 45], [100, 90, 80])
    ledger.open_position(0, 100, 0)
    ledger.open_position(0, 100, 1)
    ledger.close_position(0, 200, 2)
    assert ledger.book.position_shares(0) == 0
    assert ledger.counters.st_loss == pytest.approx(3000)
    assert ledger.counters.wash == 0
    assert ledger.tax_account == pytest.approx(1224)
