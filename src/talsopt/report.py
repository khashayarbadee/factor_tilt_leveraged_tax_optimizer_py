"""Stable, shared output contract and file export."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HEADERS = {
    "equity_curve": "date,nav_pre,tax_account,after_tax_value,bench_pre,bench_after,cash,long_weight,short_weight,net_weight,is_rebalance",
    "weights": "date,asset_id,weight_before,weight_after,benchmark_weight",
    "trades": "date,asset_id,side,dollars,shares,price,cost_dollars,realized_gain_st,realized_gain_lt,realized_loss_st,realized_loss_lt,wash_disallowed",
    "tax_ledger": "date,st_gain,lt_gain,st_loss,lt_loss,wash_disallowed,tax_flow,dividend_tax,cum_net_capital_loss_pct,n_lots",
    "rebalance_log": "date,status,stage1_obj,stage2_obj,te_exante,beta,gross_long,gross_short,n_reduce,n_add,turnover_oneway,trade_cost_dollars,solve_ms_stage1,solve_ms_stage2,n_vars,n_rows,max_violation,gamma_used",
}
HEADERS = {key: value.split(",") for key, value in HEADERS.items()}


@dataclass
class RunResult:
    tables: dict[str, pd.DataFrame]
    summary: dict

    @property
    def equity(self):
        return self.tables["equity_curve"]

    @property
    def weights(self):
        return self.tables["weights"]

    @property
    def trades(self):
        return self.tables["trades"]

    @property
    def tax_ledger(self):
        return self.tables["tax_ledger"]

    @property
    def rebalance_log(self):
        return self.tables["rebalance_log"]


def make_result(rows, summary):
    return RunResult(
        {k: pd.DataFrame(rows[k], columns=columns) for k, columns in HEADERS.items()}, summary
    )


def write_run(res, directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    for name, frame in res.tables.items():
        frame.to_csv(root / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    (root / "summary.json").write_text(
        json.dumps(res.summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
