"""CASIA 2.0 Dataset class with mask-consistent augmentation.

Follows the guide's Section 24 dataset class closely, with augmentation
(Section 25) layered on top. The one hard rule from the guide that shapes
this whole file:

    Any geometric transformation applied to an image must also be applied
    identically to its mask. Color augmentation should affect the image
    but not the mask.
"""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Optional

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.dataset.preprocessing import Sample


class CASIADataset(Dataset):
    def __init__(
        self,
        samples: list[Sample],
        image_size: int = 224,
        train: bool = False,
        aug_cfg: Optional[dict] = None,
    ):
        self.samples = samples
        self.image_size = image_size
        self.train = train
        self.aug_cfg = aug_cfg or {}

    def __len__(self) -> int:
        return len(self.samples)

    def _load_pair(self, sample: Sample) -> tuple[Image.Image, Image.Image]:
        image = Image.open(sample.image).convert("RGB")

        if sample.label == 1 and sample.mask is not None:
            mask = Image.open(sample.mask).convert("L")
        else:
            # Real image, or a fake sample with no mask on record: the
            # localization target is "nothing was manipulated" (Section 43).
            mask = Image.new("L", image.size, 0)

        return image, mask

    def _augment(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        cfg = self.aug_cfg

        if random.random() < cfg.get("horizontal_flip_prob", 0.5):
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        if random.random() < cfg.get("vertical_flip_prob", 0.2):
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        if random.random() < cfg.get("random_resized_crop_prob", 0.5):
            scale = tuple(cfg.get("random_resized_crop_scale", (0.7, 1.0)))
            try:
                from torchvision.transforms import RandomResizedCrop

                i, j, h, w = RandomResizedCrop.get_params(
                    image, scale=scale, ratio=(0.9, 1.1)
                )
                image = TF.resized_crop(
                    image, i, j, h, w, (self.image_size, self.image_size),
                    interpolation=TF.InterpolationMode.BILINEAR,
                )
                mask = TF.resized_crop(
                    mask, i, j, h, w, (self.image_size, self.image_size),
                    interpolation=TF.InterpolationMode.NEAREST,
                )
            except ValueError:
                pass  # crop box degenerate on a tiny image; skip this sample's crop

        # Color-only augmentation: never touches the mask.
        if random.random() < cfg.get("color_jitter_prob", 0.3):
            b = cfg.get("color_jitter_brightness", 0.2)
            c = cfg.get("color_jitter_contrast", 0.2)
            s = cfg.get("color_jitter_saturation", 0.2)
            image = TF.adjust_brightness(image, 1.0 + random.uniform(-b, b))
            image = TF.adjust_contrast(image, 1.0 + random.uniform(-c, c))
            image = TF.adjust_saturation(image, 1.0 + random.uniform(-s, s))

        # JPEG recompression augmentation: real-world images are often
        # recompressed, so simulate that on the image only.
        if random.random() < cfg.get("jpeg_augment_prob", 0.3):
            qlo, qhi = cfg.get("jpeg_quality_range", (50, 95))
            quality = random.randint(int(qlo), int(qhi))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            image = Image.open(buffer).convert("RGB")

        return image, mask

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        image, mask = self._load_pair(sample)

        if self.train:
            image, mask = self._augment(image, mask)

        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()

        return {
            "image": image,
            "mask": mask,
            "label": torch.tensor(sample.label, dtype=torch.long),
            "path": sample.image,
        }


def build_dataloader(
    samples: list[Sample],
    image_size: int,
    batch_size: int,
    train: bool,
    num_workers: int = 4,
    aug_cfg: Optional[dict] = None,
) -> DataLoader:
    dataset = CASIADataset(samples, image_size=image_size, train=train, aug_cfg=aug_cfg)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=train,
    )
