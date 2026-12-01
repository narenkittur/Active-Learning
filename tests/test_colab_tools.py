"""Module 8 helpers: calibration log parsing and the completeness checker."""
import numpy as np

from src import al_loop
from src.calibrate import parse_epoch_line
from src.check_complete import TEST_SETS, missing


def test_parse_epoch_line_matches_train_log_format():
    from src.data import corruptions as C
    from src.data.datasets import ImageSet
    from src.model.net import build_model
    from src.model.train import train
    from src.utils.config import load_config
    from src.utils.seed import make_rng
    from tests.conftest import REPO_ROOT

    mcfg = load_config(REPO_ROOT / "configs" / "default.yaml",
                       ["model.epochs=2", "model.batch_size=4", "model.freeze=all", "model.min_steps=null"]).model
    imgs = make_rng(0).integers(0, 256, size=(6, 64, 64, 3), dtype=np.uint8)
    ds = ImageSet(imgs, np.arange(6), [C.clean_spec()] * 6, np.arange(6) % 3, train=True, aug_seed=0, size=64)
    lines = []
    train(build_model("all", 3, pretrained=False), ds, mcfg, seed=0, log=lines.append)
    epochs, loss, acc = parse_epoch_line(lines[-1])
    assert epochs == 2 and loss > 0 and 0 <= acc <= 1


def test_missing_reports_gaps_then_complete(tmp_path):
    def rows(strategy, seed, rounds):
        return [{"strategy": strategy, "seed": seed, "round": r, "n_labeled": 100, "test_set": t,
                 "accuracy": 0.5, "macro_f1": 0.5, "train_time_s": 1} for r in rounds for t in TEST_SETS]

    gaps = missing(tmp_path, ["random"], [0], rounds=2)
    assert "random seed 0 round 0" in gaps and "ceiling seed 0" in gaps
    al_loop.append_metrics(al_loop.metrics_path(tmp_path, "random", 0), rows("random", 0, [0, 1]))
    assert missing(tmp_path, ["random"], [0], rounds=2, ceiling=False) == ["random seed 0 round 2"]
    al_loop.append_metrics(al_loop.metrics_path(tmp_path, "random", 0), rows("random", 0, [2]))
    al_loop.append_metrics(al_loop.metrics_path(tmp_path, "ceiling", 0), rows("ceiling", 0, [0]))
    assert missing(tmp_path, ["random"], [0], rounds=2) == []
