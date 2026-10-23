#!/usr/bin/env python3
"""Run TruMVSS on a single image and save the mask/overlay/reliability figure.

Usage:
    python scripts/inference.py --image path/to/image.jpg [--config config.yaml] [--checkpoint PATH]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.config import load_config
from src.models.tru_mvss import TruMVSS
from src.seed import get_device
from src.training.checkpoint import load_checkpoint
from src.utils.image_utils import load_image_as_tensor
from src.utils.visualization import save_result_figure


@torch.no_grad()
def predict(model: torch.nn.Module, image_tensor: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    image_tensor = image_tensor.unsqueeze(0).to(device)

    outputs = model(image_tensor)

    class_prob = torch.softmax(outputs["class_logits"], dim=1)
    predicted_class = class_prob.argmax(dim=1).item()

    mask = torch.sigmoid(outputs["mask_logits"])[0, 0]
    reliability = torch.sigmoid(outputs["reliability_logits"])[0, 0]

    return {
        "class": predicted_class,
        "class_probability": class_prob[0].cpu(),
        "mask": mask.cpu(),
        "reliability": reliability.cpu(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None, help="Path to save the result figure")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()

    checkpoint_path = args.checkpoint or cfg.checkpoint.path
    if not Path(checkpoint_path).exists():
        print(f"No checkpoint found at {checkpoint_path}. Train the model first.")
        sys.exit(1)

    model = TruMVSS(pretrained=False, normalize_rgb=cfg.data.normalize).to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)

    image_tensor = load_image_as_tensor(args.image, image_size=cfg.data.image_size)
    result = predict(model, image_tensor, device)

    label_name = "FAKE" if result["class"] == 1 else "REAL"
    fake_prob = result["class_probability"][1].item()
    print(f"Prediction: {label_name}")
    print(f"Fake probability: {fake_prob * 100:.1f}%")

    threshold = cfg.inference.mask_threshold
    binary_mask = (result["mask"] > threshold).float()
    manipulated_fraction = binary_mask.mean().item()
    print(f"Approx. manipulated area: {manipulated_fraction * 100:.2f}% of pixels (threshold={threshold})")

    output_path = args.output or (
        Path(cfg.paths.outputs_dir) / "masks" / f"{Path(args.image).stem}_result.png"
    )
    save_result_figure(
        image_tensor,
        binary_mask,
        result["reliability"],
        save_path=output_path,
        title=f"{label_name} ({fake_prob * 100:.1f}% fake probability)",
    )
    print(f"Saved visualization to {output_path}")


if __name__ == "__main__":
    main()
