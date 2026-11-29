import argparse

import pytest

from src.utils.config import Config, add_config_args, load_config


def test_default_config_loads(default_config_path):
    cfg = load_config(default_config_path)
    assert cfg.selection.alpha == "equal_potential"  # resolved per round from the scores
    assert cfg.selection.center is True
    assert cfg.selection.beta == 1.0
    assert cfg.model.freeze == "layer4"
    assert cfg.al.seeds == [0, 1, 2]
    assert cfg.data.pool_size == 3000
    assert cfg["model"]["lr_fc"] == pytest.approx(1e-3)


def test_overrides_apply_and_inv_budget_alpha(default_config_path):
    cfg = load_config(default_config_path, ["model.freeze=all", "al.budget_per_round=20", "model.lr_fc=1e-2",
                                            "selection.alpha=inv_budget"])
    assert cfg.model.freeze == "all"
    assert cfg.al.budget_per_round == 20
    assert cfg.selection.alpha == pytest.approx(1 / 20)  # the original plan's alpha
    assert cfg.model.lr_fc == pytest.approx(1e-2)


def test_explicit_alpha_is_kept(default_config_path):
    cfg = load_config(default_config_path, ["selection.alpha=0"])
    assert cfg.selection.alpha == 0.0


@pytest.mark.parametrize("bad", ["model.freez=all", "modell.freeze=all", "no_equals_sign"])
def test_bad_overrides_raise(default_config_path, bad):
    with pytest.raises((KeyError, ValueError)):
        load_config(default_config_path, [bad])


@pytest.mark.parametrize("bad", ["model.freeze=layer3", "selection.greedy=fast", "selection.stochastic_eps=1.5",
                                 "selection.alpha=auto", "selection.alpha=-1", "selection.center=maybe"])
def test_invalid_values_raise(default_config_path, bad):
    with pytest.raises(ValueError):
        load_config(default_config_path, [bad])


def test_config_attribute_access_and_to_dict():
    cfg = Config({"a": {"b": 1}})
    assert cfg.a.b == 1
    assert cfg.to_dict() == {"a": {"b": 1}}
    with pytest.raises(AttributeError):
        _ = cfg.missing


def test_cli_args(default_config_path):
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    args = parser.parse_args(["--config", str(default_config_path), "--set", "model.freeze=all", "--set", "model.epochs=1"])
    cfg = load_config(args.config, args.set)
    assert cfg.model.freeze == "all" and cfg.model.epochs == 1
