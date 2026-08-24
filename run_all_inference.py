"""Batch wire-bond segmentation over every raw Snap1/Snap2 pair, plus TEST.

Two modes:
  proposal -- raw pair in, RegionProposal derives the wire banks (the real pipeline)
  manifest -- no green pair exists (TEST), so the catalogued rectangles are used
              and only the segmentation half is exercised

Raw snaps are 9344x7000 while the annotated snaps are pre-cropped to ~4850x3079,
so scoring first locates the annotated crop inside the raw frame by template match.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import cv2
import numpy as np
import typer
from skimage.morphology import skeletonize

from wirebond.inference import SegmentationPluginInference
from wirebond.region_proposal import Proposal

ROOT = Path(__file__).resolve().parent

logger = logging.getLogger(__name__)
GT_DIR = ROOT / "dataset/ground_truth/masks_threshold50"
TRAIN_IMG_DIR = ROOT / "dataset/image"
MANIFEST = ROOT / "dataset/ground_truth/manifest.json"
CROPS = ROOT / "dataset/ground_truth/crops"
TEST_STEM = "TEST_R1C5_Snap1-2"
TEST_IMAGE = Path("/home/ubuntu/jeremy/FlowDIS/dataset/cropped_0XFTOS/TEST_R1C5_Snap1-2.bmp")
TEST_GT = ROOT / "dataset/ground_truth/TEST_R1C5_Snap1-2.png"


def read_binary(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (raw > (0 if raw.max() <= 1 else 127)).astype(np.uint8)


def load_rectangles(stem: str) -> list[tuple[int, int, int, int]]:
    """Wire-bank boxes (xa, ya, xb, yb) for a stem, from the annotation manifest."""
    entries = json.loads(MANIFEST.read_text())["images"]
    key = stem.replace("-", "_")
    for entry in entries:
        if Path(entry["image"]).stem.replace("-", "_") == key:
            return [tuple(r) for r in entry["rectangles_xyxy"]]
    raise KeyError(f"{stem} not in {MANIFEST}")


def locate_training_crop(raw_gray, train_gray, scale: int = 4):
    """Find the annotated crop inside the raw snap; returns (x, y, match score)."""
    small = lambda a: cv2.resize(
        a, (a.shape[1] // scale, a.shape[0] // scale), interpolation=cv2.INTER_AREA
    )
    result = cv2.matchTemplate(small(raw_gray), small(train_gray), cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    return loc[0] * scale, loc[1] * scale, float(score)


def score(pred: np.ndarray, ref: np.ndarray) -> dict:
    p, r = pred.astype(bool), ref.astype(bool)
    tp, fp, fn = (p & r).sum(), (p & ~r).sum(), (~p & r).sum()
    sp, sr = skeletonize(p), skeletonize(r)
    tprec = float((sp & r).sum() / max(sp.sum(), 1))
    tsens = float((sr & p).sum() / max(sr.sum(), 1))
    return {
        "dice": round(float(2 * tp / max(2 * tp + fp + fn, 1)), 4),
        "precision": round(float(tp / max(tp + fp, 1)), 4),
        "recall": round(float(tp / max(tp + fn, 1)), 4),
        "cldice": round(2 * tprec * tsens / max(tprec + tsens, 1e-9), 4),
        "tsens": round(tsens, 4),
        "tprec": round(tprec, 4),
    }


def manifest_proposal(stem: str, image_path: Path) -> Proposal:
    """Build a Proposal from catalogued rectangles (for snaps with no green pair)."""
    chip = cv2.imread(str(image_path))
    if chip is None:
        raise FileNotFoundError(image_path)
    h, w = chip.shape[:2]
    regions = {
        f"r{i}": ((xa, ya, xb - xa, yb - ya), chip[ya:yb, xa:xb])
        for i, (xa, ya, xb, yb) in enumerate(load_rectangles(stem))
    }
    return Proposal(chip, chip, (0, 0, w, h), (0, 0, 0, 0), (0, 0, 0, 0), regions)


app = typer.Typer(add_completion=False)


@app.command()
def main(
    image_dir: Path = typer.Argument(ROOT / "dataset/0XFT0S", exists=True),
    config_path: Path = typer.Option(ROOT / "config", "--config-path"),
    checkpoint: str = typer.Option("", "--checkpoint", help="Override the config checkpoint"),
    out_json: Path = typer.Option(ROOT / "outputs/plugin_inference/batch.json"),
) -> None:
    """Segment every complete Snap1/Snap2 pair, plus TEST via manifest boxes."""
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")

    pairs = []
    for snap1 in sorted(image_dir.glob("*Snap1*")):
        snap2 = snap1.with_name(snap1.name.replace("Snap1", "Snap2"))
        if snap2.exists():
            pairs.append((snap1, snap2))

    plugin = SegmentationPluginInference(config_path)
    if checkpoint:
        plugin.config.checkpoint = checkpoint
    plugin.model_init()
    typer.echo(f"{len(pairs)} pairs   checkpoint={plugin.config.checkpoint}")
    typer.echo(f"{'stem':24s}{'dice':>8s}{'clDice':>8s}{'Tsens':>8s}{'prec':>7s}{'s':>7s}")

    rows = []
    for snap1, snap2 in pairs:
        stem = snap1.stem
        t0 = time.perf_counter()
        try:
            mask = plugin.run(snap1, snap2)
        except Exception as exc:
            typer.echo(f"{stem:24s} FAILED {type(exc).__name__}: {exc}")
            rows.append({"stem": stem, "mode": "proposal", "error": str(exc)})
            continue
        elapsed = time.perf_counter() - t0
        if mask is None:
            typer.echo(f"{stem:24s} proposal failed")
            rows.append({"stem": stem, "mode": "proposal", "error": "proposal failed"})
            continue

        metrics: dict = {}
        gt, train_img = GT_DIR / f"{stem}.png", TRAIN_IMG_DIR / f"{stem}.png"
        if gt.is_file() and train_img.is_file():
            raw_gray = cv2.imread(str(snap1), cv2.IMREAD_GRAYSCALE)
            train_gray = cv2.imread(str(train_img), cv2.IMREAD_GRAYSCALE)
            tx, ty, match = locate_training_crop(raw_gray, train_gray)
            pred = mask[ty:ty + train_gray.shape[0], tx:tx + train_gray.shape[1]] > 0
            ref = read_binary(gt)
            if pred.shape == ref.shape:
                metrics = {**score(pred, ref), "crop_match": round(match, 4)}
        rows.append({"stem": stem, "mode": "proposal", "s": round(elapsed, 2), **metrics})
        typer.echo(
            f"{stem:24s}{metrics.get('dice', float('nan')):8.4f}"
            f"{metrics.get('cldice', float('nan')):8.4f}{metrics.get('tsens', float('nan')):8.4f}"
            f"{metrics.get('precision', float('nan')):7.4f}{elapsed:7.2f}"
        )

    # TEST: no green pair exists, so use the catalogued rectangles
    if TEST_IMAGE.is_file():
        t0 = time.perf_counter()
        mask = plugin.segment(manifest_proposal(TEST_STEM, TEST_IMAGE))
        elapsed = time.perf_counter() - t0
        metrics = score(mask, read_binary(TEST_GT)) if TEST_GT.is_file() else {}
        rows.append({"stem": TEST_STEM, "mode": "manifest", "s": round(elapsed, 2), **metrics})
        typer.echo(
            f"{TEST_STEM:24s}{metrics.get('dice', float('nan')):8.4f}"
            f"{metrics.get('cldice', float('nan')):8.4f}{metrics.get('tsens', float('nan')):8.4f}"
            f"{metrics.get('precision', float('nan')):7.4f}{elapsed:7.2f}"
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2))
    scored = [r for r in rows if "dice" in r and r["mode"] == "proposal"]
    if scored:
        typer.echo(
            f"\nproposal mode, {len(scored)} scored: "
            f"dice={np.mean([r['dice'] for r in scored]):.4f}  "
            f"clDice={np.mean([r['cldice'] for r in scored]):.4f}  "
            f"Tsens={np.mean([r['tsens'] for r in scored]):.4f}  "
            f"prec={np.mean([r['precision'] for r in scored]):.4f}"
        )
    typer.echo(f"summary -> {out_json}")


if __name__ == "__main__":
    app()
