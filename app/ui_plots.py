"""Presentation functions shared by all Streamlit result views."""

import pandas as pd
import plotly.graph_objects as go

COLORS = ["#146A67", "#2563A8", "#778899", "#B26A18", "#592E78"]


def lines(frame, columns, labels, ytitle, percent=False):
    fig = go.Figure()
    for i, (column, label) in enumerate(zip(columns, labels)):
        fig.add_trace(
            go.Scatter(
                x=frame["date"],
                y=frame[column],
                name=label,
                mode="lines",
                line={
                    "color": COLORS[i % len(COLORS)],
                    "width": 2,
                    "dash": "dash" if i in (2, 3) else "solid",
                },
            )
        )
    fig.update_layout(
        height=330,
        margin={"l": 8, "r": 8, "t": 16, "b": 8},
        legend={"orientation": "h", "y": 1.12},
        hovermode="x unified",
        yaxis_title=ytitle,
    )
    if percent:
        fig.update_yaxes(tickformat=".1%")
    return fig


def fig_equity(equity):
    return lines(
        equity,
        ["nav_pre", "after_tax_value", "bench_pre", "bench_after"],
        ["Portfolio pre-tax", "Portfolio after-tax", "Benchmark pre-tax", "Benchmark after-tax"],
        "Value ($)",
    )


def fig_exposures(equity):
    return lines(
        equity,
        ["long_weight", "short_weight", "net_weight"],
        ["Long", "Short", "Net"],
        "NAV weight",
        True,
    )


def fig_tax(ledger):
    frame = ledger.copy()
    for key in ("st_gain", "lt_gain", "st_loss", "lt_loss"):
        frame[key] = frame[key].cumsum()
    return lines(
        frame,
        ["st_gain", "lt_gain", "st_loss", "lt_loss"],
        ["Short-term gains", "Long-term gains", "Short-term losses", "Long-term losses"],
        "Realized ($)",
    )


def fig_netloss(ledger):
    return lines(ledger, ["cum_net_capital_loss_pct"], ["Net capital loss"], "Initial NAV", True)


def metrics_table(summary):
    m = summary.get("post_liquidation", summary["pre_liquidation"])
    return pd.DataFrame(
        [
            {
                "Metric": "Pre-tax CAGR",
                "Portfolio": m["cagr_pretax"],
                "Benchmark": m["cagr_bench_pretax"],
                "Difference": m["excess_pretax"],
            },
            {
                "Metric": "After-tax CAGR",
                "Portfolio": m["cagr_aftertax"],
                "Benchmark": m["cagr_bench_aftertax"],
                "Difference": m["excess_aftertax"],
            },
        ]
    ).set_index("Metric")
