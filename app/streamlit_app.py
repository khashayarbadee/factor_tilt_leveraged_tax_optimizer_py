"""Interactive local tax-aware optimization and backtesting dashboard."""

import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui_inputs import sidebar_config
from ui_plots import fig_equity, fig_exposures, fig_netloss, fig_tax, lines, metrics_table

from talsopt.backtest import run_backtest
from talsopt.io_csv import load_dataset
from talsopt.synth import PRESETS, generate

st.set_page_config(page_title="Tax-aware factor tilt | Portfolio lab", layout="wide")
st.title("Tax-aware portfolio optimizer")
st.caption(
    "Long/short factor tilts, trading constraints and tax-lot accounting. Research simulation."
)


@st.cache_data(show_spinner=False, max_entries=3)
def synthetic(preset, seed):
    return generate(preset, seed)


def bundle(result):
    file = io.BytesIO()
    with ZipFile(file, "w", ZIP_DEFLATED) as z:
        z.writestr("summary.json", json.dumps(result.summary, indent=2, allow_nan=False))
        for name, table in result.tables.items():
            z.writestr(
                name + ".csv", table.to_csv(index=False, float_format="%.10g", lineterminator="\n")
            )
    return file.getvalue()


def pct(value):
    return "—" if value is None else f"{value:.2%}"


with st.sidebar:
    st.header("Scenario")
    with st.expander("Data", expanded=True):
        source = st.radio("Data source", ["Synthetic", "Local CSV folder"], key="source")
        preset = st.selectbox("Dataset preset", list(PRESETS), index=1, key="preset")
        seed = st.number_input("Random seed", 0, 2**31 - 1, 42, key="seed")
        folder = st.text_input("Local CSV folder", key="folder", placeholder="data/my_dataset")
        if st.button("Generate / load dataset", key="load_dataset", width="stretch"):
            try:
                st.session_state["dataset"] = (
                    load_dataset(folder)
                    if source == "Local CSV folder"
                    else synthetic(preset, seed)
                )
                st.session_state["dataset_label"] = (
                    folder if source == "Local CSV folder" else f"Synthetic {preset}, seed {seed}"
                )
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(str(exc))
        if "dataset" not in st.session_state:
            st.session_state["dataset"] = synthetic("small", 42)
            st.session_state["dataset_label"] = "Synthetic small, seed 42"
        ds = st.session_state["dataset"]
        st.caption(
            f"Loaded: {st.session_state['dataset_label']} · {ds.n} assets · {ds.T} trading dates"
        )
    cfg = None
    try:
        cfg = sidebar_config(ds)
    except ValueError as exc:
        st.error(str(exc))
    backend = st.selectbox(
        "Numerical backend",
        ["clarabel", "osqp"],
        key="solver_backend",
        help="Choose OSQP for comparison with the native C++ engine.",
    )
    compare = st.checkbox("Also run tax-agnostic scenario", key="also_agnostic")
    trigger = st.button(
        "Run backtest", type="primary", width="stretch", key="run_backtest", disabled=cfg is None
    )
    if cfg is not None:
        with st.expander("Resolved configuration"):
            st.json(cfg)
            st.download_button(
                "Download configuration",
                json.dumps(cfg, indent=2),
                "config.json",
                mime="application/json",
                key="config_download",
            )

if trigger:
    bar = st.progress(0.0, text="Starting backtest")
    try:
        result = run_backtest(
            ds,
            cfg,
            lambda f, msg: bar.progress(f * (0.5 if compare else 1), text=msg),
            backend=backend,
        )
        other = None
        if compare:
            agnostic = json.loads(json.dumps(cfg))
            agnostic["tax"]["aversion"] = 0
            other = run_backtest(
                ds,
                agnostic,
                lambda f, msg: bar.progress(0.5 + 0.5 * f, text="Tax-agnostic " + msg),
                backend=backend,
            )
        st.session_state["result"] = result
        st.session_state["other"] = other
        st.session_state["result_label"] = st.session_state["dataset_label"]
        metrics = result.summary.get("post_liquidation", result.summary["pre_liquidation"])
        history = st.session_state.get("history", [])
        history.append(
            {
                "Dataset": st.session_state["dataset_label"],
                "Backend": backend,
                "Tilt": cfg["tilt"]["strength"],
                "Long book": cfg["exposure"]["long_max"],
                "Short book": cfg["exposure"]["short_max"],
                "Leverage rule": cfg["exposure"]["book_rule"],
                "Tax aversion": cfg["tax"]["aversion"],
                "After-tax CAGR": metrics["cagr_aftertax"],
                "Tax alpha": metrics["tax_alpha"],
                "Net losses": metrics["net_capital_loss_pct_final"],
            }
        )
        st.session_state["history"] = history[-5:]
        bar.empty()
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(f"Backtest failed: {exc}")
        bar.empty()

if "result" not in st.session_state:
    st.info(
        "Set your scenario in the sidebar and run a backtest to view performance, exposures and tax effects."
    )
    st.stop()

r = st.session_state["result"]
other = st.session_state["other"]
summary = r.summary
m = summary.get("post_liquidation", summary["pre_liquidation"])
st.subheader(st.session_state["result_label"])
cols = st.columns(4)
for col, label, key in zip(
    cols,
    ["After-tax CAGR", "Tax alpha", "Tracking error", "Net capital loss"],
    ["cagr_aftertax", "tax_alpha", "tracking_error_realized", "net_capital_loss_pct_final"],
):
    col.metric(label, pct(m[key]), border=True)
if summary["warnings"]:
    with st.expander(f"Optimizer warnings ({len(summary['warnings'])})", expanded=True):
        st.warning("\n\n".join(summary["warnings"][:30]))
tabs = st.tabs(["Summary", "Equity", "Tax", "Weights & exposures", "Rebalance log", "Compare"])
with tabs[0]:
    st.dataframe(
        metrics_table(summary).style.format("{:.2%}", na_rep="—"),
        alt="Portfolio and benchmark annualized return",
    )
    st.dataframe(
        pd.DataFrame({"Metric": list(m), "Value": list(m.values())}),
        hide_index=True,
        alt="Detailed backtest statistics",
    )
    if other is not None:
        om = other.summary.get("post_liquidation", other.summary["pre_liquidation"])
        st.metric(
            "Tax alpha difference vs tax-agnostic",
            pct(m["tax_alpha"] - om["tax_alpha"])
            if m["tax_alpha"] is not None and om["tax_alpha"] is not None
            else "—",
        )
    st.download_button(
        "Download all outputs (ZIP)",
        bundle(r),
        "backtest.zip",
        "application/zip",
        key="download_run",
    )
    if other is not None:
        st.download_button(
            "Download tax-agnostic outputs",
            bundle(other),
            "tax_agnostic.zip",
            "application/zip",
            key="download_other",
        )
    st.caption("This is a simulation for research. It is not tax or investment advice.")
with tabs[1]:
    st.plotly_chart(
        fig_equity(r.equity),
        alt="Portfolio and benchmark values before and after taxes",
        key="equity",
    )
    st.plotly_chart(
        lines(r.equity, ["tax_account"], ["Tax account"], "Value ($)"),
        alt="Cumulative cash tax credits and payments",
        key="tax_account",
    )
with tabs[2]:
    st.plotly_chart(
        fig_tax(r.tax_ledger),
        alt="Cumulative recognized gains and losses by holding term",
        key="tax_gain",
    )
    st.plotly_chart(
        fig_netloss(r.tax_ledger), alt="Net capital losses relative to starting NAV", key="net_loss"
    )
    fig = go.Figure(
        go.Bar(
            x=["Total tax paid", "Wash disallowed", "Dividend tax"],
            y=[m["tax_paid_total"], m["wash_disallowed_total"], m["dividend_tax_total"]],
        )
    )
    fig.update_layout(height=280, yaxis_title="Dollars")
    st.plotly_chart(
        fig,
        alt="Total tax payments, disallowed losses and dividend taxes in dollars",
        key="tax_bars",
    )
with tabs[3]:
    st.plotly_chart(
        fig_exposures(r.equity),
        alt="Portfolio long, short and net weights over the run",
        key="exposure",
    )
    last = r.weights[r.weights["date"] == r.weights["date"].max()].sort_values(
        "weight_after", ascending=False
    )
    if len(last) > 30:
        last = pd.concat([last.head(15), last.tail(15)])
    st.dataframe(last, hide_index=True, alt="Largest long and short weights at the final rebalance")
with tabs[4]:
    st.dataframe(
        r.rebalance_log,
        hide_index=True,
        alt="Solver objectives, feasibility residuals and trading activity by rebalance",
    )
    st.dataframe(r.trades, hide_index=True, alt="Executed net portfolio trades")
with tabs[5]:
    st.dataframe(
        pd.DataFrame(st.session_state.get("history", [])),
        hide_index=True,
        alt="Most recent scenarios and key metrics",
    )
    if other is not None:
        compare_frame = pd.DataFrame(
            {
                "date": r.equity["date"],
                "aware": r.equity["after_tax_value"],
                "agnostic": other.equity["after_tax_value"],
            }
        )
        st.plotly_chart(
            lines(
                compare_frame,
                ["aware", "agnostic"],
                ["Tax-aware", "Tax-agnostic"],
                "After-tax value ($)",
            ),
            alt="After-tax portfolio value under tax-aware and tax-agnostic trading",
            key="compare",
        )
