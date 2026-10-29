import torch

from cardiomri_gpu.losses import false_scar_penalty


def probs_with_spot(n=3, size=32, spot=0.0):
    probs = torch.zeros(n, 3, size, size)
    probs[:, 0] = 1.0
    if spot:
        probs[:, 0, 5:12, 5:12] = 1 - spot
        probs[:, 2, 5:12, 5:12] = spot
    return probs


def test_penalty_ignores_scar_slices_and_punishes_confident_spots():
    target = torch.zeros(3, 32, 32, dtype=torch.long)
    target[2, 20:25, 20:25] = 2                                  # slice 2 has real scar
    clean = false_scar_penalty(probs_with_spot(), target, top_k=32)
    faint = false_scar_penalty(probs_with_spot(spot=0.2), target, top_k=32)
    strong = false_scar_penalty(probs_with_spot(spot=0.9), target, top_k=32)
    assert clean.item() < 1e-5 and 0 < faint.item() < strong.item()
    assert abs(strong.item() - (-torch.log(torch.tensor(0.1))).item()) < 1e-3
    only_scar = torch.full((3, 32, 32), 2, dtype=torch.long)
    assert false_scar_penalty(probs_with_spot(spot=0.9), only_scar).item() == 0.0


def test_penalty_has_gradient_on_scar_probability():
    target = torch.zeros(2, 16, 16, dtype=torch.long)
    logits = torch.zeros(2, 3, 16, 16, requires_grad=True)
    false_scar_penalty(torch.softmax(logits, dim=1), target, top_k=8).backward()
    assert logits.grad[:, 2].abs().sum() > 0


def test_slice_mask_limits_the_penalty_to_selected_slices():
    target = torch.zeros(3, 32, 32, dtype=torch.long)
    probs = probs_with_spot(spot=0.9)
    everywhere = false_scar_penalty(probs, target, top_k=32)
    none = false_scar_penalty(probs, target, top_k=32,
                              slice_mask=torch.tensor([False, False, False]))
    one = false_scar_penalty(probs, target, top_k=32,
                             slice_mask=torch.tensor([True, False, False]))
    assert none.item() == 0.0 and abs(one.item() - everywhere.item()) < 1e-6


def test_scar_weighted_myocardium_loss_reduces_to_the_original():
    from cardiomri_gpu.losses import dice_cross_entropy, dice_cross_entropy_scar_weighted
    torch.manual_seed(0)
    logits = torch.randn(2, 2, 16, 16)
    classes = torch.zeros(2, 16, 16, dtype=torch.long)
    classes[:, 4:12, 4:12] = 1
    classes[:, 6:8, 6:8] = 2
    base = dice_cross_entropy(logits, (classes > 0).long())
    same = dice_cross_entropy_scar_weighted(logits, classes, 1.0)
    heavier = dice_cross_entropy_scar_weighted(logits, classes, 5.0)
    assert torch.allclose(base, same)
    assert not torch.allclose(base, heavier)
