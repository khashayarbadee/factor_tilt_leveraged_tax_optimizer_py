"""Sidebar inputs derived from the shared version-one config specification."""

import streamlit as st

from talsopt.config import SPEC, default_config, resolve_config
from talsopt.dates import iso_from_days

GROUPS = ["Signal and tilt", "Risk and exposure", "Costs", "Taxes", "Run", "Advanced"]
LEVERAGE = {
    "100/0": (100.0, 0.0),
    "130/30": (130.0, 30.0),
    "150/50": (150.0, 50.0),
    "200/100": (200.0, 100.0),
    "250/150": (250.0, 150.0),
    "Custom": None,
}


def _apply_leverage():
    values = LEVERAGE[st.session_state["leverage"]]
    if values is not None:
        st.session_state["exposure.long_max"], st.session_state["exposure.short_max"] = values


def _custom_leverage():
    pair = (st.session_state["exposure.long_max"], st.session_state["exposure.short_max"])
    st.session_state["leverage"] = next(
        (name for name, v in LEVERAGE.items() if v == pair), "Custom"
    )


def _widget(key, rule, ds):
    ui = rule["ui"]
    label, kind, value = ui["label"], ui["widget"], rule["default"]
    if kind == "weights":
        st.caption("Factor weights are normalized internally.")
        return {
            name: st.slider(
                name.replace("_", " ").title(),
                0.0,
                1.0,
                float(value.get(name, 1 / len(ds.signal_names))),
                0.05,
                key=f"factor_{name}",
            )
            for name in ds.signal_names
        }
    if kind == "checkbox":
        return st.checkbox(label, value, key=key)
    if kind in ("radio", "select"):
        choices = ui.get("options", rule.get("choices"))
        method = st.radio if kind == "radio" else st.selectbox
        return method(label, choices, index=choices.index(value), key=key)
    if kind == "text":
        return st.text_input(label, value or "", key=key) or None
    if kind == "optional":
        enabled = st.checkbox("Enable " + label.lower(), False, key=key + "_enabled")
        if not enabled:
            return None
        value = ui.get("enabled_value", 0.04)
    mult = ui.get("mult", 1)
    if rule["type"] == "integer":
        lo, hi, step, shown = map(int, (ui["min"], ui["max"], ui["step"], value))
    else:
        lo, hi, step, shown = map(float, (ui["min"], ui["max"], ui["step"], value * mult))
    method = st.slider if kind == "slider" else st.number_input
    kwargs = {"key": key}
    if key in ("exposure.long_max", "exposure.short_max"):
        kwargs["on_change"] = _custom_leverage
    if key == "solver.eps":
        kwargs["format"] = "%.10f"
    shown = method(label, min_value=lo, max_value=hi, value=shown, step=step, **kwargs)
    # Rounded so that 23.8% is 0.238 exactly, as in a settings file.
    return int(shown) if rule["type"] == "integer" else round(shown / mult, 12)


def sidebar_config(ds):
    cfg = default_config()
    for group in GROUPS:
        with st.expander(group, expanded=group in ("Signal and tilt", "Risk and exposure")):
            if group == "Risk and exposure":
                st.selectbox(
                    "Leverage preset (long / short)",
                    list(LEVERAGE),
                    index=1,
                    key="leverage",
                    on_change=_apply_leverage,
                )
            if group == "Run":
                dates = [iso_from_days(d) for d in ds.dates]
                selected = st.selectbox(
                    "First trading date", dates[:-1], key="start_date_" + str(ds.dates[0])
                )
                start = dates.index(selected)
                available = ds.T - start
                length = st.number_input(
                    "Simulation length (trading dates)",
                    min_value=min(126, available),
                    max_value=available,
                    value=min(504, available),
                    step=21,
                    key=f"days_{ds.T}_{start}",
                )
                cfg["run"]["start_date"] = selected
                cfg["run"]["end_date"] = dates[start + int(length) - 1]
            for key, rule in SPEC.items():
                if rule.get("ui", {}).get("group") == group:
                    g, name = key.split(".")
                    cfg[g][name] = _widget(key, rule, ds)
    return resolve_config(cfg)
