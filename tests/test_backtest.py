from pathlib import Path

import numpy as np
import pytest

from talsopt.backtest import run_backtest
from talsopt.config import ConfigError, resolve_config
from talsopt.dates import iso_from_days
from talsopt.io_csv import load_dataset, write_dataset
from talsopt.report import HEADERS, write_run
from talsopt.schema import DatasetError
from talsopt.synth import generate


def test_dataset_roundtrip_and_validation(tmp_path):
    ds = generate("tiny")
    write_dataset(ds, tmp_path)
    loaded = load_dataset(tmp_path)
    assert np.allclose(ds.close, loaded.close, rtol=1e-10)
    path = tmp_path / "prices.csv"
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows[:-1]))
    with pytest.raises(DatasetError, match="incomplete"):
        load_dataset(tmp_path)


def test_config():
    assert resolve_config(overrides=["tax.st_rate=0.35"])["tax"]["st_rate"] == 0.35
    with pytest.raises(ConfigError):
        resolve_config({"tax": {"foo": 0}})
    with pytest.raises(ConfigError):
        resolve_config({"exposure": {"short_max": -1}})
    with pytest.raises(ConfigError):
        resolve_config({"tax": {"lot_policy": "fifo"}})


def test_backtest_outputs_and_determinism(tmp_path):
    ds = generate("tiny")
    cfg = resolve_config({"run": {"end_date": iso_from_days(ds.dates[125])}})
    a = run_backtest(ds, cfg)
    b = run_backtest(ds, cfg)
    for path, r in [(tmp_path / "a", a), (tmp_path / "b", b)]:
        write_run(r, path)
        for name, header in HEADERS.items():
            assert (path / f"{name}.csv").read_text().splitlines()[0] == ",".join(header)
    for name in ("equity_curve", "weights", "trades"):
        assert (tmp_path / "a" / f"{name}.csv").read_bytes() == (
            tmp_path / "b" / f"{name}.csv"
        ).read_bytes()
    assert a.rebalance_log.max_violation.max() < 1e-5
    assert a.summary["counts"]["failed_hold"] == 0
    assert np.allclose(a.equity.nav_pre + a.equity.tax_account, a.equity.after_tax_value)


def test_replication_and_liquidation():
    ds = generate("small")
    cfg = resolve_config(
        {
            "run": {"end_date": iso_from_days(ds.dates[251]), "start_mode": "cash"},
            "tilt": {"strength": 0},
            "exposure": {"long_max": 1, "short_max": 0},
            "tax": {"aversion": 0, "wash_sale": False},
            "costs": {
                "spread_mult": 0,
                "impact_coeff": 0,
                "borrow_cost_annual": 0,
                "cash_rate_annual": 0,
            },
        }
    )
    r = run_backtest(ds, cfg, tie_breaker=0)
    m = r.summary["pre_liquidation"]
    assert abs(m["cagr_pretax"] - m["cagr_bench_pretax"]) < 0.0005
    assert r.rebalance_log.te_exante.max() < 1e-6
    cfg["run"]["liquidate_at_end"] = True
    liquidated = run_backtest(ds, cfg, tie_breaker=0)
    assert liquidated.equity.iloc[-1].long_weight == pytest.approx(0, abs=1e-10)
    assert liquidated.equity.iloc[-1].short_weight == pytest.approx(0, abs=1e-10)
    assert "post_liquidation" in liquidated.summary


def test_tilt_calibration():
    from talsopt.calibrate import calibrate_tilt

    ds = generate("small")
    cfg = resolve_config(
        {
            "tilt": {"mode": "te_target", "te_target": 0.02},
            "exposure": {"long_max": 1, "short_max": 0},
        }
    )
    m, te, warning = calibrate_tilt(ds, cfg, 0)
    assert not warning
    assert te == pytest.approx(0.02, abs=1e-4)
    assert m >= 0


def test_app():
    from streamlit.testing.v1 import AppTest

    a = AppTest.from_file(
        str(Path(__file__).parents[1] / "app/streamlit_app.py"), default_timeout=45
    ).run()
    assert not a.exception
    a.selectbox(key="preset").set_value("tiny")
    a.button(key="load_dataset").click().run()
    a.checkbox(key="also_agnostic").check()
    a.button(key="run_backtest").click().run()
    assert not a.exception and not a.error
    assert any("Tax alpha difference" in m.label for m in a.metric)
