"""ResNet18 builder with a freeze policy (BUILD_PLAN Module 2).

    image -> conv1 -> layer1 -> layer2 -> layer3 -> layer4 -> avgpool -> [512 features] -> fc -> 10 logits
             └──────────────────────── backbone (ImageNet-pretrained) ────────────────┘

freeze='all'    : only fc trains                      (laptop debugging)
freeze='layer4' : layer4 + fc train; conv1-layer3 frozen (default for final runs)

Every call to build_model() starts from fresh pretrained weights, so retraining each
round never carries anything over from the previous round. The new fc layer is
initialised from `seed` without touching torch's global random state.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

FREEZE_POLICIES = ("all", "layer4")
EMBED_DIM = 512


def trainable_module_names(freeze: str) -> tuple[str, ...]:
    if freeze == "all":
        return ("fc",)
    if freeze == "layer4":
        return ("layer4", "fc")
    raise ValueError(f"freeze must be one of {FREEZE_POLICIES}, got {freeze!r}")


def build_model(freeze: str, num_classes: int = 10, seed: int = 0, pretrained: bool = True) -> nn.Module:
    """ResNet18 (ImageNet weights) with a new `num_classes` head and the freeze policy applied.

    pretrained=False gives random backbone weights (used by the unit tests, avoids the download).
    """
    trainable = trainable_module_names(freeze)
    # Constructing a ResNet randomly initialises every layer (even before pretrained weights are
    # loaded), so the whole build runs under a seeded, forked RNG; global state is restored afterwards.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(EMBED_DIM, num_classes)
    for name, module in model.named_children():
        for p in module.parameters():
            p.requires_grad = name in trainable
    model.freeze_policy = freeze  # remembered for set_train_mode / the optimiser
    return model


def set_train_mode(model: nn.Module) -> nn.Module:
    """Training mode for the trainable parts only.

    Frozen parts stay in eval mode so their BatchNorm running statistics keep the
    pretrained values instead of drifting toward our small training batches.
    """
    model.eval()
    for name in trainable_module_names(model.freeze_policy):
        getattr(model, name).train()
    return model


def embed(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The 512-d penultimate features (input to fc), not normalised."""
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


def forward_with_embeddings(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(logits, 512-d features) from a single forward pass."""
    feats = embed(model, x)
    return model.fc(feats), feats
