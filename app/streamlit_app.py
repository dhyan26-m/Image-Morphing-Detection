#!/usr/bin/env python3
"""TruMVSS Streamlit demo.

Usage:
    streamlit run app/streamlit_app.py

Kept separate from training/model code (imports only, per Section 40) --
this file is purely presentation.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.config import load_config
from src.models.tru_mvss import TruMVSS
from src.seed import get_device
from src.training.checkpoint import load_checkpoint
from src.utils.image_utils import mask_tensor_to_uint8, tensor_to_uint8_image
from src.utils.visualization import make_overlay

st.set_page_config(page_title="TruMVSS", layout="wide")


@st.cache_resource
def load_model(config_path: str, checkpoint_path: str):
    cfg = load_config(config_path)
    device = get_device()
    model = TruMVSS(pretrained=False, normalize_rgb=cfg.data.normalize).to(device)
    checkpoint = load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()
    return model, cfg, device, checkpoint


@torch.no_grad()
def run_inference(model, image: Image.Image, image_size: int, device):
    import torchvision.transforms.functional as TF

    resized = image.resize((image_size, image_size), Image.BILINEAR)
    tensor = TF.to_tensor(resized).unsqueeze(0).to(device)

    outputs = model(tensor)
    class_prob = torch.softmax(outputs["class_logits"], dim=1)[0].cpu()
    mask = torch.sigmoid(outputs["mask_logits"])[0, 0].cpu()
    reliability = torch.sigmoid(outputs["reliability_logits"])[0, 0].cpu()

    return tensor[0].cpu(), class_prob, mask, reliability


def main() -> None:
    st.title("TruMVSS")
    st.subheader("Digital Image Forgery Detection & Localization")
    st.caption(
        "Proposed research prototype -- not a validated forensic tool. "
        "Treat outputs as one signal among many, not as certainty."
    )

    config_path = st.sidebar.text_input("Config path", "config.yaml")
    checkpoint_path = st.sidebar.text_input("Checkpoint path", "checkpoints/best_trumvss.pth")
    threshold = st.sidebar.slider("Mask threshold", 0.0, 1.0, 0.5, 0.01)

    if not Path(checkpoint_path).exists():
        st.warning(f"No checkpoint found at `{checkpoint_path}`. Train the model first (scripts/train.py).")
        return

    model, cfg, device, checkpoint = load_model(config_path, checkpoint_path)

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if not uploaded:
        return

    image = Image.open(uploaded).convert("RGB")

    start = time.time()
    image_tensor, class_prob, mask, reliability = run_inference(
        model, image, cfg.data.image_size, device
    )
    elapsed = time.time() - start

    predicted_class = int(class_prob.argmax().item())
    label_name = "FAKE" if predicted_class == 1 else "REAL"
    fake_prob = class_prob[1].item()

    binary_mask = (mask > threshold).float()
    image_uint8 = tensor_to_uint8_image(image_tensor)
    mask_uint8 = mask_tensor_to_uint8(binary_mask)
    reliability_uint8 = mask_tensor_to_uint8(reliability)
    overlay_uint8 = make_overlay(image_uint8, mask_uint8)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original Image**")
        st.image(image_uint8, use_container_width=True)
    with col2:
        st.markdown("**Detection Result**")
        if label_name == "FAKE":
            st.error(f"Prediction: {label_name}")
        else:
            st.success(f"Prediction: {label_name}")
        st.metric("Fake probability", f"{fake_prob * 100:.1f}%")
        st.caption("A probability, not a certainty -- see the reliability map below.")

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Forgery Mask**")
        st.image(mask_uint8, use_container_width=True, clamp=True)
    with col4:
        st.markdown("**Localization Overlay**")
        st.image(overlay_uint8, use_container_width=True)

    st.markdown("**Reliability / Confidence Map**")
    st.image(reliability_uint8, use_container_width=True, clamp=True)
    st.caption(
        "Higher values indicate the model is more confident in its localization "
        "at that pixel. This is not a statistically calibrated probability."
    )

    manipulated_fraction = binary_mask.mean().item()
    with st.expander("Details"):
        st.write(f"Approx. manipulated area: {manipulated_fraction * 100:.2f}% of pixels")
        st.write(f"Mask threshold: {threshold}")
        st.write(f"Processing time: {elapsed * 1000:.0f} ms")
        st.write(f"Checkpoint epoch: {checkpoint.get('epoch')}")


if __name__ == "__main__":
    main()
