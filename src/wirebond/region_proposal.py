"""Region proposal: locate the die, its emitter, and the four wire banks.

Detection runs on the green-channel snap (Snap2) and every box it returns is
applied to the RGB snap (Snap1), so the two crops stay pixel-aligned.

Geometry
--------
The four wire banks are derived from the central emitter ALONE. Left and right
take their vertical extent from the emitter +/-70 px and run out to the chip edge;
up and down span the emitter +/-400 px horizontally and run to the chip edge. On
the die side each bank stops 200 px short of the emitter, which is correct for
this product: the bond pads sit further out than that, so no wire is cut --
measured on the crop masks, foreground in the last 30 px of the die-side edge is
0.0000 in all four banks.

This matches ``wirebond_detection2.py`` exactly (verified crop-for-crop), which
matters because it is the geometry Dataset525 was built from, and therefore the
framing the weights trained on that dataset expect. Region geometry and training
set are coupled: changing the padding here changes the input distribution the
prep scales in ``unet_inference.yaml`` were calibrated for.

An earlier two-emitter geometry was removed. It derived left/right horizontal
bounds from a second, coarser emitter detection, and reached ~1.27x less area --
on one snap it excluded the densest wire strip on the whole die.
"""

import cv2
import typer
import logging
import numpy as np
from dataclasses import dataclass
from pathlib import Path

from wirebond.utils import clamp_box, find_center_covering_contour, otsu_mask, save_image

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("outputs/region_proposal")

#: Emitter mask threshold, as an offset above Otsu's value. Tightens the mask
#: around the bright emitter so it does not bleed into the surrounding die.
EMITTER_THRESHOLD_OFFSET = 15
#: Bank paddings from wirebond_detection2: (x, y) for left/right and for up/down.
PAD_LR = (200, 70)
PAD_UD = (400, 200)

# (x, y, w, h) in the coordinate frame of the image it was measured on.
Rect = tuple[int, int, int, int]


@dataclass
class Proposal:
    """Everything a downstream segmenter needs from one snap pair.

    ``chip_bbox`` is (x_min, y_min, x_max, y_max) in FULL-SNAP coordinates, while
    the boxes inside ``regions`` are in CHIP-CROP coordinates -- that offset is
    what lets a chip-frame mask be pasted back onto the full snap.
    """

    chip_green: np.ndarray
    chip_rgb: np.ndarray
    chip_bbox: tuple[int, int, int, int]
    emitter: Rect
    regions: dict[str, tuple[Rect, np.ndarray]]


class RegionProposal:
    """Detects the die, its central emitter, and the surrounding wire banks."""

    def __init__(
        self,
        output_dir: Path | None = None,
        save_intermediates: bool = True,
    ) -> None:
        self.save_intermediates = save_intermediates
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
        if save_intermediates:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def _save(self, name: str, image: np.ndarray) -> Path | None:
        """Write an intermediate or result image, unless diagnostics are off."""
        if not self.save_intermediates:
            return None
        return save_image(self.output_dir / name, image)

    # ------------------------------------------------------------------- stages

    def chip_detection(
        self, image_path: str | Path, image_green_path: str | Path
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]] | None:
        """Crop both snaps to the die: the region covering the image centre.

        Detection runs on the green-channel snap; the same bounding box is
        applied to the RGB snap so the two crops stay pixel-aligned.

        Returns (green_crop, rgb_crop, bbox) with bbox = (x_min, y_min, x_max,
        y_max) in full-snap coordinates -- needed to place a chip-frame mask back
        on the full snap -- or None if no contour covers the centre or the one
        that does is too small to be the die.
        """
        img_origin = cv2.imread(str(image_path))
        img_green = cv2.imread(str(image_green_path))
        if img_green is None:
            raise FileNotFoundError(f"cannot read image: {image_green_path}")
        if img_origin is None:
            raise FileNotFoundError(f"cannot read image: {image_path}")
        if img_origin.shape[:2] != img_green.shape[:2]:
            raise ValueError(
                f"snap pair size mismatch: {img_origin.shape[:2]} vs {img_green.shape[:2]}"
            )

        h_orig, w_orig = img_green.shape[:2]
        logger.info("read snap pair, size %dx%d", w_orig, h_orig)

        closed_mask = otsu_mask(img_green, close_kernel=40)
        self._save("01_processing_mask.png", closed_mask)

        contours, _ = cv2.findContours(
            closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        target_contour = find_center_covering_contour(contours, w_orig, h_orig)
        if target_contour is None:
            logger.warning("no connected region covers the image centre")
            return None

        x, y, bw, bh = cv2.boundingRect(target_contour)

        # Area filter: reject a centre-covering blob too small to be the die.
        if bw * bh < (w_orig * h_orig * 0.1):
            logger.warning(
                "contour covers the centre but is only %.1f%% of the image; treating as noise",
                100.0 * bw * bh / (w_orig * h_orig),
            )
            return None

        padding = 5
        x_min, y_min = max(0, x - padding), max(0, y - padding)
        x_max = min(w_orig, x + bw + padding)
        y_max = min(h_orig, y + bh + padding)

        cropped_green = img_green[y_min:y_max, x_min:x_max]
        cropped_rgb = img_origin[y_min:y_max, x_min:x_max]
        self._save("center_covering_chip_green.png", cropped_green)
        self._save("center_covering_chip_rgb.png", cropped_rgb)

        logger.info(
            "die cropped to x:%d-%d y:%d-%d (%dx%d)",
            x_min, x_max, y_min, y_max,
            cropped_rgb.shape[1], cropped_rgb.shape[0],
        )
        return cropped_green, cropped_rgb, (x_min, y_min, x_max, y_max)

    def emitter_detection(self, chip_green: np.ndarray) -> Rect | None:
        """Find the central emitter using area, aspect ratio and solidity.

        The mask is thresholded at Otsu + :data:`EMITTER_THRESHOLD_OFFSET`. An
        opening with a large kernel then breaks the thin bridges that can connect
        the emitter to the surrounding ring, so the ring is not picked up as one
        blob with it. Solidity rejects the ring itself: a filled rectangle scores
        near 1.0, a hollow frame scores far lower.
        """
        closed_mask = otsu_mask(chip_green, close_kernel=1,
                                threshold_offset=EMITTER_THRESHOLD_OFFSET)
        self._save("02_processing_mask.png", closed_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 50))
        cleaned_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel)
        self._save("02_processing_mask_open.png", cleaned_mask)

        h, w = cleaned_mask.shape
        contours, _ = cv2.findContours(
            cleaned_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )

        target_contour = None
        max_area = 0.0
        for contour in contours:
            _, _, bw, bh = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)

            # The emitter takes up a large share of the die.
            if area < (w * h * 0.15):
                continue

            # It is a clear landscape rectangle.
            aspect_ratio = float(bw) / bh if bh > 0 else 0.0
            if not 1.8 < aspect_ratio < 5.0:
                continue

            # Solidity = contour area / convex hull area; rejects hollow frames
            # and contours with many fine teeth.
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            solidity = float(area) / hull_area if hull_area > 0 else 0.0
            if solidity < 0.80:
                continue

            if area > max_area:
                max_area = area
                target_contour = contour

        if target_contour is None:
            logger.warning("no solid central emitter matched the filters")
            return None

        rect = cv2.boundingRect(target_contour)
        logger.info("emitter at x:%d y:%d w:%d h:%d", *rect)
        self._save("emitter.png", chip_green[rect[1]:rect[1] + rect[3],
                                             rect[0]:rect[0] + rect[2]])
        return rect

    def wire_regions(
        self,
        chip_rgb: np.ndarray,
        emitter: Rect,
    ) -> dict[str, tuple[Rect, np.ndarray]]:
        """The four wire-bank crops around the emitter. See the module docstring."""
        ex, ey, ew, eh = emitter
        pad_lr_x, pad_lr_y = PAD_LR
        pad_ud_x, pad_ud_y = PAD_UD
        chip_h, chip_w = chip_rgb.shape[:2]

        # Guard style preserved from wirebond_detection2: when padding would run
        # past an edge, fall back to the unpadded value rather than clamping. The
        # crops feed a model trained on exactly these boxes, so the arithmetic is
        # a calibration constant, not something to tidy.
        left_y = ey if (ey - pad_lr_y < 0) else (ey - pad_lr_y)
        left_w = ex if (ex - pad_lr_x < 0) else (ex - pad_lr_x)
        left_h = eh if (eh + 2 * pad_lr_y > chip_h) else (eh + 2 * pad_lr_y)
        right_x = (ex + ew) if (ex + ew + pad_lr_x > chip_w) else (ex + ew + pad_lr_x)
        up_x = ex if (ex - pad_ud_x < 0) else (ex - pad_ud_x)
        up_w = ew if (ew + 2 * pad_ud_x > chip_w) else (ew + 2 * pad_ud_x)
        up_h = ey if (ey - pad_ud_y < 0) else (ey - pad_ud_y)
        down_y = (ey + eh) if (ey + eh + pad_ud_y > chip_h) else (ey + eh + pad_ud_y)

        boxes: dict[str, Rect] = {
            "left": (0, left_y, left_w, left_h),
            "right": (right_x, left_y, chip_w - right_x, left_h),
            "up": (up_x, 0, up_w, up_h),
            "down": (up_x, down_y, up_w, chip_h - down_y),
        }

        regions: dict[str, tuple[Rect, np.ndarray]] = {}
        for name, box in boxes.items():
            # Clamp to the chip so the box and the crop always agree. Numpy
            # silently truncates an out-of-range slice, so an unclamped box
            # reports a width the crop does not have -- downstream that either
            # misplaces the mask or raises a broadcast error at stitch time.
            clamped = clamp_box(box, chip_w, chip_h)
            if clamped != box:
                logger.warning("wire region %r clamped: %s -> %s", name, box, clamped)
            x0, y0, cw, ch = clamped
            crop = chip_rgb[y0:y0 + ch, x0:x0 + cw]
            if crop.size == 0:
                logger.warning("wire region %r is empty after clamping", name)
            regions[name] = (clamped, crop)
        return regions

    # --------------------------------------------------------------------- main

    def propose(self, image_path: Path, image_green_path: Path) -> Proposal | None:
        """Chip crop, emitter and wire-bank regions for one snap pair."""
        chip = self.chip_detection(image_path, image_green_path)
        if chip is None:
            return None
        chip_green, chip_rgb, chip_bbox = chip

        emitter = self.emitter_detection(chip_green)
        if emitter is None:
            logger.error("emitter detection failed; cannot derive wire regions")
            return None

        return Proposal(
            chip_green=chip_green,
            chip_rgb=chip_rgb,
            chip_bbox=chip_bbox,
            emitter=emitter,
            regions=self.wire_regions(chip_rgb, emitter),
        )

    def run(self, image_path: Path, image_green_path: Path) -> dict[str, Rect] | None:
        """Full proposal for one snap pair; saves the crops, returns the boxes."""
        proposal = self.propose(image_path, image_green_path)
        if proposal is None:
            return None
        stem = Path(image_path).stem
        for name, (box, crop) in proposal.regions.items():
            if crop.size:
                self._save(f"{stem}_{name}.png", crop)
        return {name: box for name, (box, _) in proposal.regions.items()}


app = typer.Typer()


@app.command()
def main(
    image: Path = typer.Argument(..., exists=True, help="RGB snap (Snap1)"),
    image_green: Path = typer.Argument(..., exists=True, help="Green snap (Snap2)"),
    output_dir: Path = typer.Option(DEFAULT_OUTPUT_DIR, "--output-dir", "-o"),
    log_level: str = typer.Option("INFO", "--log-level"),
):
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(levelname)s %(message)s",
    )
    proposal = RegionProposal(output_dir=output_dir)
    boxes = proposal.run(image, image_green)
    if boxes is None:
        raise SystemExit("region proposal failed")
    for name, box in boxes.items():
        logger.info("%-5s -> x:%d y:%d w:%d h:%d", name, *box)


if __name__ == "__main__":
    app()
