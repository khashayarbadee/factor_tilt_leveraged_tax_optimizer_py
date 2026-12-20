"""Regression snapshots for the documented scenario configs."""

import json
from pathlib import Path

import pytest

from talsopt.backtest import run_backtest
from talsopt.config import load_config
from talsopt.dates import iso_from_days
from talsopt.io_csv import load_dataset, write_dataset
from talsopt.synth import generate

ROOT = Path(__file__).resolve().parents[1]
KEYS = (
    "cagr_pretax",
    "cagr_aftertax",
    "tax_alpha",
    "turnover_annual_oneway",
    "net_capital_loss_pct_final",
)


@pytest.fixture(scope="module")
def snapshot_data(tmp_path_factory):
    directory = tmp_path_factory.mktemp("golden_dataset")
    write_dataset(generate("small", 42), directory)
    return load_dataset(directory)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["base", "long_only_100_0", "ls_130_30", "ls_250_150"])
def test_snapshot(snapshot_data, name):
    cfg = load_config(
        ROOT / "examples" / f"{name}.json",
        [f"run.end_date={iso_from_days(snapshot_data.dates[755])}"],
    )
    expected = json.loads((ROOT / "tests/golden/snapshots" / f"{name}.json").read_text())
    result = run_backtest(snapshot_data, cfg)
    for key in KEYS:
        assert result.summary["pre_liquidation"][key] == pytest.approx(
            expected["pre_liquidation"][key], rel=1e-6, abs=1e-10
        )
