import torch

from src.models.losses import compute_loss, dice_loss


def test_dice_loss_perfect_match_is_near_zero():
    targets = torch.zeros(2, 1, 8, 8)
    targets[:, :, 2:6, 2:6] = 1.0

    # Very confident, correct logits (large positive where target=1, large
    # negative where target=0).
    logits = torch.where(targets > 0, torch.tensor(10.0), torch.tensor(-10.0))

    loss = dice_loss(logits, targets)
    assert loss.item() < 0.01


def test_dice_loss_worst_case_is_near_one():
    targets = torch.zeros(2, 1, 8, 8)
    targets[:, :, 2:6, 2:6] = 1.0

    # Confidently wrong everywhere.
    logits = torch.where(targets > 0, torch.tensor(-10.0), torch.tensor(10.0))

    loss = dice_loss(logits, targets)
    assert loss.item() > 0.9


def test_compute_loss_returns_expected_keys_and_is_differentiable():
    outputs = {
        "class_logits": torch.randn(4, 2, requires_grad=True),
        "mask_logits": torch.randn(4, 1, 16, 16, requires_grad=True),
    }
    labels = torch.randint(0, 2, (4,))
    masks = torch.randint(0, 2, (4, 1, 16, 16)).float()

    losses = compute_loss(outputs, labels, masks)

    for key in ("total", "classification", "bce", "dice"):
        assert key in losses

    losses["total"].backward()
    assert outputs["class_logits"].grad is not None
    assert outputs["mask_logits"].grad is not None


def test_compute_loss_respects_weights():
    outputs = {
        "class_logits": torch.randn(4, 2),
        "mask_logits": torch.randn(4, 1, 16, 16),
    }
    labels = torch.randint(0, 2, (4,))
    masks = torch.randint(0, 2, (4, 1, 16, 16)).float()

    zero_mask_weight = compute_loss(
        outputs, labels, masks, cls_weight=1.0, bce_weight=0.0, dice_weight=0.0
    )
    assert torch.isclose(zero_mask_weight["total"], zero_mask_weight["classification"])
