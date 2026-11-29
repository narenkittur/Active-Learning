"""Config loading: YAML -> nested attribute-access dict, with CLI overrides.

Usage:
    cfg = load_config("configs/default.yaml", overrides=["model.freeze=all"])
    cfg.model.freeze          # 'all'
    cfg.selection.alpha       # 0.01  ('auto' resolved to 1 / al.budget_per_round)

From a CLI:
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

VALID_FREEZE = ("all", "layer4")
VALID_GREEDY = ("naive", "lazy", "stochastic")


class Config(dict):
    """A dict whose keys can also be read as attributes (recursively)."""

    def __init__(self, data: dict | None = None):
        super().__init__()
        for key, value in (data or {}).items():
            self[key] = Config(value) if isinstance(value, dict) else value

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def to_dict(self) -> dict:
        return {k: v.to_dict() if isinstance(v, Config) else copy.deepcopy(v) for k, v in self.items()}


def _apply_override(data: dict, override: str) -> None:
    """Apply one 'a.b.c=value' override. The key must already exist (catches typos)."""
    if "=" not in override:
        raise ValueError(f"Override must look like key.path=value, got {override!r}")
    key_path, raw_value = override.split("=", 1)
    keys = key_path.strip().split(".")
    node = data
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            raise KeyError(f"Unknown config section {key!r} in override {override!r}")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"Unknown config key {key_path!r} in override {override!r}")
    value = yaml.safe_load(raw_value)  # '3' -> 3, '1.0e-3' -> 0.001, 'all' -> 'all', '[0, 1]' -> [0, 1]
    if isinstance(value, str):
        try:  # YAML 1.1 reads '1e-3' as a string; accept it as a float
            value = float(value)
        except ValueError:
            pass
    node[keys[-1]] = value


def _resolve_and_validate(data: dict) -> None:
    sel, al, model = data["selection"], data["al"], data["model"]
    budget = al["budget_per_round"]
    if not isinstance(budget, int) or budget <= 0:
        raise ValueError(f"al.budget_per_round must be a positive int, got {budget!r}")
    # alpha: 'equal_potential' (resolved per round from the scores), 'inv_budget' (= 1/B, the
    # original plan), or a fixed number.
    if sel["alpha"] == "inv_budget":
        sel["alpha"] = 1.0 / budget
    elif sel["alpha"] != "equal_potential":
        try:
            sel["alpha"] = float(sel["alpha"])
        except (TypeError, ValueError):
            raise ValueError(f"selection.alpha must be 'equal_potential', 'inv_budget' or a number, "
                             f"got {sel['alpha']!r}") from None
        if sel["alpha"] < 0:
            raise ValueError("selection.alpha must be non-negative")
    sel["beta"] = float(sel["beta"])
    if sel["beta"] < 0:
        raise ValueError("selection.beta must be non-negative")
    if not isinstance(sel.get("center", True), bool):
        raise ValueError("selection.center must be true or false")
    if model["freeze"] not in VALID_FREEZE:
        raise ValueError(f"model.freeze must be one of {VALID_FREEZE}, got {model['freeze']!r}")
    if sel["greedy"] not in VALID_GREEDY:
        raise ValueError(f"selection.greedy must be one of {VALID_GREEDY}, got {sel['greedy']!r}")
    if not 0 < float(sel["stochastic_eps"]) < 1:
        raise ValueError("selection.stochastic_eps must be in (0, 1)")
    for section, key in (("model", "min_steps"), ("al", "pool_limit"), ("eval", "test_limit")):
        value = data.get(section, {}).get(key)
        if value is not None and (not isinstance(value, int) or value <= 0):
            raise ValueError(f"{section}.{key} must be null or a positive int, got {value!r}")


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> Config:
    """Load a YAML config, apply 'key.path=value' overrides, resolve alpha: auto, validate."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    for override in overrides or []:
        _apply_override(data, override)
    _resolve_and_validate(data)
    return Config(data)


def add_config_args(parser: argparse.ArgumentParser, default: str = "configs/default.yaml") -> None:
    """Add --config and repeatable --set key.path=value arguments to a parser."""
    parser.add_argument("--config", default=default, help="Path to a YAML config file.")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="Override a config value, e.g. --set model.freeze=all (repeatable).",
    )
