"""Rebuild nnUNet_raw/Dataset524 from dataset/ground_truth/{crops,crop_masks}.

Reproduces the Dataset524 build exactly:
  * per-bank-shape prep -- tall crops x0.75, wide crops x0.90 (wires ~10px in both)
  * labels binarised at > 50, the threshold manifest.json declares (== masks_threshold50)
  * masks downscaled with AREA + any-pixel-on, not NEAREST (keeps 10px wires intact)
  * 5-fold splits grouped BY SNAP -- four crops share a snap, so a crop-level split leaks
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path("/home/ubuntu/jeremy/nnunet")
CROPS = ROOT / "dataset/ground_truth/crops"
CROP_MASKS = ROOT / "dataset/ground_truth/crop_masks"
TEST_STEM = "TEST_R1C5_Snap1-2"
TALL_SCALE, WIDE_SCALE, LABEL_THRESHOLD = 0.75, 0.90, 50
NAME = "Dataset524_WiresCropWidthNormCV"
FOLDS = 5


def prep_rgb(image: Image.Image) -> Image.Image:
    w, h = image.size
    scale = WIDE_SCALE if w > h else TALL_SCALE
    target = (max(1, round(w * scale)), max(1, round(h * scale)))
    return image.convert("RGB").resize(target, Image.LANCZOS)


def prep_mask(mask: Image.Image) -> np.ndarray:
    w, h = mask.size
    scale = WIDE_SCALE if w > h else TALL_SCALE
    arr = (np.asarray(mask.convert("L")) > LABEL_THRESHOLD).astype("float32")
    tw, th = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
    return (small > 0).astype(np.uint8)


def case_id(stem: str, index: int) -> str:
    return f"crop_{stem.replace('-', '_')}_{index:02d}"


def main() -> None:
    raw = ROOT / "nnUNet_raw" / NAME
    if raw.exists():
        shutil.rmtree(raw)
    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (raw / sub).mkdir(parents=True)

    stems = sorted({p.name.rsplit("_region", 1)[0] for p in CROPS.glob("*.png")})
    train_cases: list[str] = []
    for stem in stems:
        test = stem == TEST_STEM
        img_dir = raw / ("imagesTs" if test else "imagesTr")
        lbl_dir = raw / ("labelsTs" if test else "labelsTr")
        for region in sorted(CROPS.glob(f"{stem}_region*.png")):
            index = int(re.search(r"_region(\d+)\.png$", region.name).group(1)) - 1
            cid = case_id(stem, index)
            image = prep_rgb(Image.open(region))
            label = prep_mask(Image.open(CROP_MASKS / region.name))
            assert image.size == (label.shape[1], label.shape[0]), f"{cid} size mismatch"
            image.save(img_dir / f"{cid}_0000.png")
            Image.fromarray(label, mode="L").save(lbl_dir / f"{cid}.png")
            if not test:
                train_cases.append(cid)
        print(f"  {stem:22s} {'test ' if test else 'train'} 4 crops")

    (raw / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": {"background": 0, "wire": 1},
        "numTraining": len(train_cases),
        "file_ending": ".png",
        "description": (
            f"Width-normalized wire-bank precrops: tall=native x{TALL_SCALE:g}, "
            f"wide=native x{WIDE_SCALE:g}; labels binarised at >{LABEL_THRESHOLD} "
            f"(the manifest's declared threshold). 5-fold CV grouped by snap."
        ),
    }, indent=2))

    by_snap: dict[str, list[str]] = {}
    for cid in train_cases:
        by_snap.setdefault(re.sub(r"^crop_(.+)_\d{2}$", r"\1", cid), []).append(cid)
    snaps = sorted(by_snap)
    splits = []
    for k in range(FOLDS):
        val_snaps = {s for i, s in enumerate(snaps) if i % FOLDS == k}
        val = sorted(c for s in val_snaps for c in by_snap[s])
        train = sorted(c for s in snaps if s not in val_snaps for c in by_snap[s])
        assert not (set(train) & set(val)), "crop in both train and val"
        splits.append({"train": train, "val": val})
        print(f"  fold {k}: train={len(train):3d} val={len(val):2d}  {sorted(val_snaps)}")
    (raw / "splits_final.json").write_text(json.dumps(splits, indent=2))
    print(f"built {NAME}: {len(train_cases)} train crops from {len(snaps)} snaps")


if __name__ == "__main__":
    main()
