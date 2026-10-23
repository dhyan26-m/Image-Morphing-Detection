"""Model forward-pass shape test -- Section 55.

Uses pretrained=False so this runs offline / in CI without needing to
download ImageNet weights.
"""

import torch

from src.models.tru_mvss import TruMVSS


def test_forward_pass_shapes():
    model = TruMVSS(pretrained=False)
    model.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        outputs = model(x)

    assert outputs["class_logits"].shape == (2, 2)
    assert outputs["mask_logits"].shape == (2, 1, 224, 224)
    assert outputs["reliability_logits"].shape == (2, 1, 224, 224)


def test_forward_pass_runs_on_non_square_batch_size_one():
    model = TruMVSS(pretrained=False)
    model.eval()

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        outputs = model(x)

    assert outputs["class_logits"].shape == (1, 2)
    assert outputs["mask_logits"].shape == (1, 1, 224, 224)


def test_gradients_flow_to_both_branches():
    """Sanity check that the forensic branch actually participates in the
    computation graph (this is exactly the kind of thing the fusion-resize
    bug fix in tru_mvss.py needs to keep working).
    """
    model = TruMVSS(pretrained=False)
    x = torch.randn(2, 3, 224, 224, requires_grad=False)

    outputs = model(x)
    loss = outputs["class_logits"].sum() + outputs["mask_logits"].sum()
    loss.backward()

    forensic_grad_norm = sum(
        p.grad.abs().sum().item()
        for p in model.forensic_cnn.parameters()
        if p.grad is not None
    )
    rgb_grad_norm = sum(
        p.grad.abs().sum().item()
        for p in model.layer1.parameters()
        if p.grad is not None
    )

    assert forensic_grad_norm > 0, "Forensic branch received no gradient"
    assert rgb_grad_norm > 0, "RGB branch received no gradient"
