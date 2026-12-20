"""Shared configuration contract and strict validation."""

import copy
import datetime as dt
import json
import math
from importlib.resources import files
from pathlib import Path

SPEC = json.loads(files("talsopt").joinpath("config_spec.json").read_text(encoding="utf-8"))
Config = dict


class ConfigError(ValueError):
    pass


def default_config() -> Config:
    cfg = {}
    for key, rule in SPEC.items():
        group, name = key.split(".")
        cfg.setdefault(group, {})[name] = copy.deepcopy(rule["default"])
    return cfg


def _valid(value, rule):
    kind = rule["type"]
    if value is None:
        return rule.get("nullable", False)
    if kind == "boolean":
        return type(value) is bool
    if kind == "weights":
        return isinstance(value, dict) and all(
            isinstance(k, str) and k and type(v) in (int, float) and math.isfinite(v) and v >= 0
            for k, v in value.items()
        )
    if kind in ("number", "integer"):
        if type(value) not in (int, float) or not math.isfinite(value):
            return False
        if kind == "integer" and type(value) is not int:
            return False
        low, high = rule.get("min", -math.inf), rule.get("max", math.inf)
        return (value > low if rule.get("exclusive_min") else value >= low) and value <= high
    if not isinstance(value, str):
        return False
    if kind == "date":
        try:
            return dt.date.fromisoformat(value).isoformat() == value
        except ValueError:
            return False
    if kind == "filename":
        return bool(value) and value not in (".", "..") and not any(c in value for c in "/\\:")
    return (not rule.get("nonempty") or bool(value.strip())) and (
        "choices" not in rule or value in rule["choices"]
    )


def resolve_config(partial=None, overrides=()) -> Config:
    cfg = default_config()
    if partial is not None:
        if not isinstance(partial, dict):
            raise ConfigError("Configuration must be an object")
        for group, entries in partial.items():
            if group not in cfg or not isinstance(entries, dict):
                raise ConfigError(f"Unknown or invalid group: {group}")
            for name, value in entries.items():
                if f"{group}.{name}" not in SPEC:
                    raise ConfigError(f"Unknown key: {group}.{name}")
                cfg[group][name] = copy.deepcopy(value)
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep or key not in SPEC:
            raise ConfigError(f"Invalid override: {key}")
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        group, name = key.split(".")
        cfg[group][name] = value
    errors = [
        key
        for key, rule in SPEC.items()
        if not _valid(cfg[key.split(".")[0]][key.split(".")[1]], rule)
    ]
    if not errors:
        if cfg["exposure"]["net_min"] > cfg["exposure"]["net_max"]:
            errors.append("exposure.net_min must be <= net_max")
        e = cfg["exposure"]
        net = e["long_max"] - e["short_max"]
        if e["book_rule"] == "required" and not e["net_min"] - 1e-9 <= net <= e["net_max"] + 1e-9:
            errors.append("A required book needs long_max - short_max between net_min and net_max")
        start, end = cfg["run"]["start_date"], cfg["run"]["end_date"]
        if start and end and start > end:
            errors.append("run.start_date must be <= end_date")
        if cfg["tax"]["aversion"] > 0 and cfg["tax"]["lot_policy"] not in ("auto", "ltfo"):
            errors.append("Tax-aware optimization requires auto or ltfo lot disposal")
    if errors:
        raise ConfigError("Invalid configuration:\n" + "\n".join(errors))
    return cfg


def load_config(path: str | Path | None = None, overrides=()) -> Config:
    partial = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else None
    return resolve_config(partial, overrides)
