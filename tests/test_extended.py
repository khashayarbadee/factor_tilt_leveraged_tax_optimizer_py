import pytest

from talsopt.backtest import run_backtest
from talsopt.config import resolve_config
from talsopt.dates import iso_from_days
from talsopt.synth import generate


@pytest.mark.slow
def test_tax_aware_runs_realize_more_net_losses():
    passes = 0
    for seed in range(1, 7):
        ds = generate("small", seed)
        cfg = resolve_config({"run": {"end_date": iso_from_days(ds.dates[755])}})
        values = []
        for aversion in (0, 1):
            cfg["tax"]["aversion"] = aversion
            r = run_backtest(ds, cfg)
            values.append(r.summary["pre_liquidation"]["net_capital_loss_pct_final"])
        passes += bool(values[1] >= values[0])
    assert passes >= 5
