"""Stage 7b: PDE ablation variants build, keep the backbone initialisation and load from the side-car file."""
from __future__ import annotations

import json

import torch

from cardiomri_gpu.models import PDEScarSegNet, ScarSegNet, build_models, scar_arch


def test_fixed_pde_is_not_trained_and_no_pde_is_plain():
    fixed = build_models(pde_steps=4, learn_pde=False)["scar"]
    assert isinstance(fixed, PDEScarSegNet)
    assert not any(p.requires_grad for p in fixed.diffusion.parameters())
    learned = build_models(pde_steps=4)["scar"]
    assert all(p.requires_grad for p in learned.diffusion.parameters())
    plain = build_models(pde_steps=0)["scar"]
    assert type(plain) is ScarSegNet


def test_backbone_initialisation_is_the_same_with_and_without_pde():
    torch.manual_seed(7)
    a = build_models(pde_steps=4)["scar"].state_dict()
    torch.manual_seed(7)
    b = build_models(pde_steps=0)["scar"].state_dict()
    assert set(b) <= set(a)
    assert all(torch.equal(a[k], b[k]) for k in b)


def test_side_car(tmp_path):
    assert scar_arch(tmp_path) == {}
    (tmp_path / "scar_arch.json").write_text(json.dumps({"pde_steps": 0, "learn_pde": True}))
    assert scar_arch(tmp_path)["pde_steps"] == 0
