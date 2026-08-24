"""Pick a checkpoint on HELD-OUT VAL, never on TEST.

Val for fold 0 is R1C3/R2C4/R4C2/R5C3. TEST is reported alongside as a diagnostic
only: with one test snap, selecting on it produces a number that predicts nothing.

Proposals are computed once per snap and reused across checkpoints -- the region
proposal is deterministic and costs more than the segmentation it feeds.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import typer

from wirebond.inference import SegmentationPluginInference

from run_all_inference import (
    GT_DIR, TEST_GT, TEST_IMAGE, TEST_STEM, TRAIN_IMG_DIR,
    locate_training_crop, manifest_proposal, read_binary, score,
)

ROOT = Path(__file__).resolve().parent

VAL_SNAPS = ["0XFT0S_R1C3_Snap1", "0XFT0S_R2C4_Snap1", "0XFT0S_R4C2_Snap1", "0XFT0S_R5C3_Snap1"]
app = typer.Typer(add_completion=False)


@app.command()
def main(
    config_path: Path = typer.Option(ROOT / "config", "--config-path"),
    out_json: Path = typer.Option(ROOT / "outputs/plugin_inference/sweep.json"),
) -> None:
    plugin = SegmentationPluginInference(config_path)
    plugin.model_init()
    fold = ROOT / plugin.config.model_dir / "fold_0"
    chks = sorted(p.name for p in fold.glob("checkpoint_ep*.pth"))
    chks += [c for c in ("checkpoint_best.pth", "checkpoint_final.pth") if (fold / c).is_file()]

    # proposals + alignment, computed once
    cache = {}
    for stem in VAL_SNAPS:
        snap1 = ROOT / "dataset/0XFT0S" / f"{stem}.bmp"
        snap2 = snap1.with_name(snap1.name.replace("Snap1", "Snap2"))
        prop = plugin.proposal.propose(snap1, snap2)
        train_gray = cv2.imread(str(TRAIN_IMG_DIR / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        tx, ty, _ = locate_training_crop(cv2.imread(str(snap1), cv2.IMREAD_GRAYSCALE), train_gray)
        cache[stem] = (prop, (tx, ty, train_gray.shape), read_binary(GT_DIR / f"{stem}.png"))
    test_prop, test_ref = manifest_proposal(TEST_STEM, TEST_IMAGE), read_binary(TEST_GT)
    typer.echo(f"{len(chks)} checkpoints, {len(VAL_SNAPS)} val snaps (proposals cached)\n")
    typer.echo(f"{'checkpoint':24s}{'val dice':>9s}{'val clDice':>11s}{'val Tsens':>10s} | {'TEST dice':>9s}{'TEST clD':>9s}")

    rows = []
    for chk in chks:
        plugin.config.checkpoint = chk
        plugin.model_init()
        per = []
        for stem, (prop, (tx, ty, shape), ref) in cache.items():
            chip = plugin.segment(prop)
            x0, y0, x1, y1 = prop.chip_bbox
            full = np.zeros((7000, 9344), np.uint8)
            full[y0:y1, x0:x1] = chip
            per.append(score(full[ty:ty + shape[0], tx:tx + shape[1]] > 0, ref))
        t = score(plugin.segment(test_prop), test_ref)
        row = {
            "checkpoint": chk,
            "val_dice": round(float(np.mean([m["dice"] for m in per])), 4),
            "val_cldice": round(float(np.mean([m["cldice"] for m in per])), 4),
            "val_tsens": round(float(np.mean([m["tsens"] for m in per])), 4),
            "test_dice": t["dice"], "test_cldice": t["cldice"],
        }
        rows.append(row)
        typer.echo(f"{chk:24s}{row['val_dice']:9.4f}{row['val_cldice']:11.4f}{row['val_tsens']:10.4f} | "
                   f"{row['test_dice']:9.4f}{row['test_cldice']:9.4f}")

    best = max(rows, key=lambda r: r["val_cldice"])
    best_test = max(rows, key=lambda r: r["test_cldice"])
    typer.echo(f"\nSELECTED on val clDice : {best['checkpoint']} ({best['val_cldice']})  -> its TEST dice {best['test_dice']}")
    typer.echo(f"(best TEST clDice would be {best_test['checkpoint']} at {best_test['test_cldice']} -- diagnostic only, not used)")
    vals = [r["val_cldice"] for r in rows]
    tests = [r["test_cldice"] for r in rows]
    typer.echo(f"val clDice spread {max(vals)-min(vals):.4f}   TEST clDice spread {max(tests)-min(tests):.4f}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2))
    typer.echo(f"summary -> {out_json}")


if __name__ == "__main__":
    app()
