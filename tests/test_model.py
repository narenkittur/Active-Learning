"""Module 2 tests. Random-weight ResNet18 on tiny 64x64 images: fast, CPU-only, no download."""
import json

import numpy as np
import pytest
import torch

from src.data import corruptions as C
from src.data.datasets import ImageSet
from src.data.oracle import Oracle
from src.model.net import EMBED_DIM, build_model, embed, forward_with_embeddings, set_train_mode
from src.model.train import (build_ceiling_train_set, build_train_set, evaluate, metrics_from_probs,
                             predict, train)
from src.utils.config import load_config
from src.utils.seed import make_rng

SIZE = 64


@pytest.fixture
def mcfg(default_config_path):
    return load_config(default_config_path, ["model.epochs=2", "model.batch_size=4"]).model


@pytest.fixture
def tiny_set():
    rng = make_rng(0)
    images = rng.integers(0, 256, size=(8, SIZE, SIZE, 3), dtype=np.uint8)
    labels = np.arange(8) % 10
    specs = [C.clean_spec()] * 4 + [C.make_spec("blur", 1, i) for i in range(4)]
    return ImageSet(images, np.arange(8), specs, labels, train=True, aug_seed=0, size=SIZE)


def trainable_names(model):
    return {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}


def test_freeze_policies():
    assert trainable_names(build_model("all", pretrained=False)) == {"fc"}
    assert trainable_names(build_model("layer4", pretrained=False)) == {"layer4", "fc"}
    with pytest.raises(ValueError):
        build_model("layer3", pretrained=False)


def test_head_and_embeddings():
    model = build_model("all", num_classes=10, pretrained=False).eval()
    x = torch.randn(3, 3, SIZE, SIZE)
    logits, feats = forward_with_embeddings(model, x)
    assert logits.shape == (3, 10) and feats.shape == (3, EMBED_DIM)
    assert torch.allclose(logits, model(x), atol=1e-5)
    assert torch.allclose(feats, embed(model, x))


def test_fc_init_is_seeded_and_leaves_global_rng_alone():
    torch.manual_seed(123)
    expected_next = torch.rand(1)
    torch.manual_seed(123)
    a = build_model("all", seed=1, pretrained=False)
    assert torch.equal(torch.rand(1), expected_next)  # global torch RNG untouched
    b = build_model("all", seed=1, pretrained=False)
    c = build_model("all", seed=2, pretrained=False)
    assert torch.equal(a.fc.weight, b.fc.weight)
    assert not torch.equal(a.fc.weight, c.fc.weight)


def test_set_train_mode_keeps_frozen_parts_in_eval():
    model = set_train_mode(build_model("layer4", pretrained=False))
    assert model.layer4.training and model.fc.training
    assert not model.bn1.training and not model.layer3.training


def test_frozen_batchnorm_stats_do_not_change(tiny_set, mcfg):
    model = build_model("layer4", pretrained=False)
    frozen_before = model.layer1[0].bn1.running_mean.clone()
    trained_before = model.layer4[0].bn1.running_mean.clone()
    conv_before = model.layer2[0].conv1.weight.clone()
    train(model, tiny_set, mcfg, seed=0, log=None)
    assert torch.equal(model.layer1[0].bn1.running_mean, frozen_before)
    assert torch.equal(model.layer2[0].conv1.weight, conv_before)
    assert not torch.equal(model.layer4[0].bn1.running_mean, trained_before)


def test_training_is_deterministic(tiny_set, mcfg):
    m1, _ = train(build_model("layer4", seed=0, pretrained=False), tiny_set, mcfg, seed=0, log=None)
    m2, _ = train(build_model("layer4", seed=0, pretrained=False), tiny_set, mcfg, seed=0, log=None)
    for (n, p1), (_, p2) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(p1, p2), n
    m3, _ = train(build_model("layer4", seed=0, pretrained=False), tiny_set, mcfg, seed=1, log=None)
    assert not torch.equal(m1.fc.weight, m3.fc.weight)


def test_predict_shapes_and_probabilities(tiny_set):
    model = build_model("all", pretrained=False)
    eval_set = ImageSet(tiny_set.images, tiny_set.rows, tiny_set.specs, tiny_set.labels, size=SIZE)
    probs, embs = predict(model, eval_set, batch_size=3, return_embeddings=True)
    assert probs.shape == (8, 10) and embs.shape == (8, EMBED_DIM)
    assert np.allclose(probs.sum(1), 1, atol=1e-5)
    assert set(evaluate(model, eval_set)) == {"accuracy", "macro_f1"}


def test_metrics_by_hand():
    probs = np.eye(3)[[0, 1, 2, 2]]  # predictions 0, 1, 2, 2
    labels = np.array([0, 1, 1, 2])  # 3 of 4 correct
    m = metrics_from_probs(probs, labels)
    assert m["accuracy"] == pytest.approx(0.75)
    # per-class F1: class0 = 1, class1 = 2/3, class2 = 2/3  -> mean 7/9
    assert m["macro_f1"] == pytest.approx(7 / 9)


# ------------------------------------------------ build_train_set on a fake data dir
@pytest.fixture
def fake_data(tmp_path):
    n_init, n_pool, n_test = 4, 6, 2
    images = make_rng(1).integers(0, 256, size=(n_init + n_pool + n_test, SIZE, SIZE, 3), dtype=np.uint8)
    labels = np.arange(len(images)) % 3
    np.save(tmp_path / "labels.npy", labels)
    splits = {"initial_labeled": list(range(n_init)), "pool": list(range(n_init, n_init + n_pool)),
              "test": list(range(n_init + n_pool, len(images)))}
    manifest = {"initial_labeled": [C.clean_spec()] * n_init,
                "pool": [C.make_spec("occlusion", 1, i) for i in range(n_pool)],
                "test_sets": {"test_clean": [C.clean_spec()] * n_test}}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path, images, labels, splits


def test_build_train_set(fake_data):
    data_dir, images, labels, splits = fake_data
    oracle = Oracle(labels[splits["pool"]])
    picked = [4, 1]
    ds = build_train_set(data_dir, images, picked, oracle.reveal(picked), aug=False, seed=0, corruption_aug_p=0.5)
    assert len(ds) == 4 + 2
    assert ds.rows.tolist() == [0, 1, 2, 3, 8, 5]  # initial rows, then pool rows 4+4, 4+1
    assert ds.labels.tolist() == labels[[0, 1, 2, 3, 8, 5]].tolist()
    assert ds.specs[0]["type"] == "clean" and ds.specs[4]["type"] == "occlusion"
    assert ds.train and ds.corruption_aug_p == 0.0
    ds_aug = build_train_set(data_dir, images, picked, oracle.reveal(picked), aug=True, seed=0, corruption_aug_p=0.5)
    assert ds_aug.corruption_aug_p == 0.5
    initial_only = build_train_set(data_dir, images, aug=False, seed=0, corruption_aug_p=0.5)
    assert len(initial_only) == 4
    with pytest.raises(ValueError):
        build_train_set(data_dir, images, [1, 1], [0, 0], aug=False, seed=0, corruption_aug_p=0.5)


def test_ceiling_uses_whole_pool_via_oracle(fake_data):
    data_dir, images, labels, splits = fake_data
    oracle = Oracle(labels[splits["pool"]])
    ds = build_ceiling_train_set(data_dir, images, oracle, aug=False, seed=0, corruption_aug_p=0.5)
    assert len(ds) == 4 + 6 and oracle.n_revealed == 6
