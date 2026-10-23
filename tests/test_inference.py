import sys
from pathlib import Path

import torch
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inference import predict  # noqa: E402

from src.models.tru_mvss import TruMVSS
from src.utils.image_utils import load_image_as_tensor
from src.utils.visualization import save_result_figure


def test_predict_returns_expected_keys_and_shapes():
    model = TruMVSS(pretrained=False)
    image_tensor = torch.rand(3, 224, 224)

    result = predict(model, image_tensor, device=torch.device("cpu"))

    assert result["class"] in (0, 1)
    assert result["class_probability"].shape == (2,)
    assert torch.isclose(result["class_probability"].sum(), torch.tensor(1.0), atol=1e-4)
    assert result["mask"].shape == (224, 224)
    assert result["reliability"].shape == (224, 224)
    assert (result["mask"] >= 0).all() and (result["mask"] <= 1).all()


def test_load_image_as_tensor_matches_requested_size(tmp_path):
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (400, 300), (10, 20, 30)).save(img_path)

    tensor = load_image_as_tensor(str(img_path), image_size=224)
    assert tensor.shape == (3, 224, 224)
    assert tensor.min() >= 0.0 and tensor.max() <= 1.0


def test_save_result_figure_writes_a_file(tmp_path):
    image_tensor = torch.rand(3, 32, 32)
    mask_tensor = torch.zeros(32, 32)
    mask_tensor[8:16, 8:16] = 1.0
    reliability_tensor = torch.rand(32, 32)

    out_path = tmp_path / "figures" / "result.png"
    save_result_figure(image_tensor, mask_tensor, reliability_tensor, out_path)

    assert out_path.exists()
    assert out_path.stat().st_size > 0
