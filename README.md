# TruMVSS

A hybrid CNN for image-level forgery classification and pixel-level
forgery localization, combining a ResNet-18 RGB branch with a fixed-filter
forensic branch, multi-scale fusion, and a decoder that outputs both a
forgery mask and a reliability/confidence map.

> **TruMVSS is a proposed architecture**, inspired by the forensic
> reasoning of TruFor and the multi-scale/multi-view design of MVSS-Net.
> It is not an official model published under this name, and no
> performance numbers are claimed anywhere in this repo until you've
> actually run the experiments and measured them.

## Status of this codebase

This was built from a complete project specification, in an environment
with **no internet access and no `torch`/`streamlit` installed** -- so
every file has been written and carefully hand-checked (shapes traced
tensor-by-tensor through the whole forward pass, syntax-checked with
`py_compile`), but **none of it has actually been executed yet**. Do not
treat anything here as validated until you've run it yourself, starting
with the steps in "First run" below.

One real bug was found and fixed while implementing the model: the
forensic branch's finest feature map is produced at the *input's* full
resolution, not the RGB branch's resolution after the ResNet stem's 4x
downsampling. The original design concatenates it into the fusion tensor
without resizing, which throws a shape-mismatch error the moment
`forward()` actually runs. The fix (resize it like every other scale
already is) is documented inline in `src/models/tru_mvss.py`.

## Architecture

```
INPUT (224x224x3)
   |
   +----------------------+----------------------+
   |                                              |
RGB BRANCH (ResNet-18)                  FORENSIC BRANCH
   |                                     Fixed high-pass filters -> small CNN
   R1 R2 R3 R4 (4 scales)                    F1 F2 F3 (3 scales)
   |                                              |
   +------------------ project to 64ch, resize to R1's resolution --+
                              |
                    concat (7 x 64 = 448ch) -> FusionBlock -> 256ch
                              |
              +---------------+---------------+
              |                               |
      Classification Head              Localization Decoder
              |                               |
          REAL / FAKE                    Forgery Mask
                                               |
                                        Reliability Map
```

## Project layout

```
config.yaml              All hyperparameters -- single source of truth
requirements.txt

src/
  seed.py, config.py     Reproducibility + config loading
  dataset/
    preprocessing.py     CASIA2 scan, mask matching, validation
    split.py             Group-aware train/val/test split (leakage-aware)
    casia.py             Dataset class + mask-consistent augmentation
  models/
    forensic.py          Fixed filters + forensic CNN
    fusion.py            Multi-scale fusion (concat + gated variant)
    decoder.py           Classification head + U-Net-style decoder block
    losses.py            BCE + Dice combined loss
    tru_mvss.py           Full assembled model
  training/
    train.py, validate.py, checkpoint.py
  evaluation/
    classification.py, localization.py, metrics.py
  utils/
    image_utils.py, visualization.py, logger.py

scripts/                 CLI entry points (see "First run" below)
app/streamlit_app.py     Demo UI
tests/                   pytest unit tests
```

## Setup

```bash
python -m venv venv
Source venv/bin/ctivate          # Windows(powershell or VScode): venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Requires a real internet connection the first time you train with
`model.pretrained: true` in `config.yaml` (to download ImageNet ResNet-18
weights). If that download fails, `TruMVSS` prints a warning and falls
back to random initialization rather than crashing -- but classification
and localization quality will be substantially worse until it's fixed.

## Dataset layout

Download CASIA v2.0 and arrange it as:

```
data/raw/CASIA2/
  Au/                          authentic images
  Tp/                          tampered images
  CASIA 2 Groundtruth/         ground-truth masks
```

Ground-truth file naming in public CASIA2 mirrors is inconsistent
(extension mixing, an optional `_gt` suffix). `find_mask_for_tampered` in
`src/dataset/preprocessing.py` tries several conventions before giving up
on a tampered image; anything it can't match is excluded and counted,
never silently paired with the wrong mask.

## First run

Run these in order. Each one is a real, from-scratch step -- none of them
are pre-baked with results.

```bash
# 1. Confirm the dataset is readable and see real match/skip counts
python scripts/validate_dataset.py

# 2. Build a leakage-aware train/val/test split and save it to data/splits/
python scripts/create_splits.py

# 3. Sanity-check the model and loss on synthetic data (no dataset needed)
pytest tests/ -v

# 4. Critical overfit test (Section 60 of the guide): before spending
#    hours on full training, confirm the model can memorize 10-20 images.
#    Point config.yaml's splits at a tiny hand-picked subset first, or
#    temporarily edit scripts/train.py to slice train_samples[:15].
#    If loss doesn't crash toward ~0 and masks don't start matching
#    ground truth, something upstream is broken -- debug before step 5.

# 5. Full training
python scripts/train.py

# 6. Test-set evaluation (classification + localization metrics, confusion
#    matrix, saved under outputs/reports/)
python scripts/evaluate.py

# 7. Single-image inference
python scripts/inference.py --image path/to/image.jpg

# 8. Interactive demo
streamlit run app/streamlit_app.py
```

## Honesty guardrails baked into the code

- `validate_dataset.py` always prints *measured* counts -- nothing is
  hard-coded.
- Real images get an all-zero target mask (Section 43), so the
  localization branch doesn't learn "every image has a forgery somewhere."
- `validate_one_epoch` always reports classification *and* localization
  metrics together -- a model can look good on accuracy alone while
  producing poor localization (Section 28).
- Class weights are computed from measured training-split frequencies by
  default (`loss.class_weights: null` in `config.yaml`), not picked
  arbitrarily.
- `EarlyStopping` and checkpointing only ever save a checkpoint that
  actually improved validation loss -- there's no code path that reports a
  result without it having been produced by an actual run.

When you write up results, prefer the guide's suggested framing (Section
62): describe TruMVSS as "a proposed lightweight hybrid CNN architecture
that combines RGB semantic features with forensic high-frequency
representations and multi-scale fusion for joint image-level forgery
classification and pixel-level localization," and report only numbers
your own runs produced. Avoid claims like "state-of-the-art" or "works on
all manipulations" unless you've actually run the ablation and
cross-dataset experiments (Sections 46, 51-52) that would justify them.

## Known limitations / honest gaps

- **Not yet executed.** Written and shape-traced by hand in an offline
  sandbox; run `pytest tests/` yourself before trusting any of it.
- The localization decoder reuses the same skip connection (`r1`, at 1/4
  input resolution) at all three decoder stages rather than a true
  multi-resolution skip pyramid (e.g. also skipping from the ResNet stem
  or input directly). This matches the guide's own "starting
  implementation," which explicitly flags the decoder as something to
  revisit -- masks will look a bit blocky until it's refined.
- The train/val/test splitter's leakage protection is filename-pattern
  based (Section 26) -- it catches what CASIA2's naming convention
  reveals about shared source images, not a guarantee against every form
  of leakage.
- No GPU was available while building this, so batch size / AMP settings
  in `config.yaml` are the guide's suggested starting points (Section
  32-33), not values tuned against your actual RTX 3050.
