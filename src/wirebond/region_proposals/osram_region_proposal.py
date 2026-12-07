"""Region proposal: locate the die, its emitter, and the four wire banks.

The die is the green package crop, resized so its long side is 2048 px. That is
the frame Dataset526's bank crops were measured in. The four banks are then the
strips around the central emitter; the pads below were fit so those strips match
the mask-derived training boxes (median overlap about 0.83) without a mask.
"""

import cv2
import typer
import logging
import numpy as np
from pathlib import Path

from wirebond.region_proposals.region_proposal import Proposal, RegionProposal, Rect
from wirebond.utils import save_image

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("outputs/region_proposal")
EMITTER_THRESHOLD_OFFSET = 15
MAX_SIDE = 2048
PAD_LR = (76, 28)
PAD_UD = (128, 78)
OUTER = (42, 48)
WIDTH_PAD = 0.02
MIRROR_TOLERANCE = 64


def otsu_mask(image_bgr: np.ndarray, close_kernel: int, threshold_offset: int = 0) -> np.ndarray:
    """Grayscale, blur, Otsu threshold, then a rectangular close."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_value, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if threshold_offset:
        _, thresh = cv2.threshold(blurred, otsu_value + threshold_offset, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel))
    return cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)


def clamp_box(box: Rect, width: int, height: int) -> Rect:
    """Clamp an (x, y, w, h) box so the crop and the box describe the same pixels."""
    x, y, bw, bh = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + bw), min(height, y + bh)
    return x0, y0, x1 - x0, y1 - y0


def green_die_bbox(image: np.ndarray) -> tuple[int, int, int, int]:
    """Dataset524 die box: downsample by 4, green threshold, pad by 8 small pixels."""
    small = cv2.resize(image, (image.shape[1] // 4, image.shape[0] // 4), interpolation=cv2.INTER_AREA)
    blue, green, red = (small[:, :, channel].astype(np.int16) for channel in range(3))
    die = (green > 80) & (green > red + 20) & (green > blue)
    ys, xs = np.where(die)
    if len(xs) == 0:
        return 0, 0, image.shape[1], image.shape[0]
    pad = 8
    x0 = max(0, int(xs.min()) - pad) * 4
    y0 = max(0, int(ys.min()) - pad) * 4
    x1 = min(image.shape[1], min(small.shape[1], int(xs.max()) + pad + 1) * 4)
    y1 = min(image.shape[0], min(small.shape[0], int(ys.max()) + pad + 1) * 4)
    return x0, y0, x1, y1


class OsramRegionProposal(RegionProposal):
    """Detects the die, its central emitter, and the surrounding wire banks."""

    def __init__(
        self,
        output_dir: Path | None = None,
        save_intermediates: bool = False,
        emitter_threshold_offset: int = EMITTER_THRESHOLD_OFFSET,
        max_side: int = MAX_SIDE,
        pad_lr: tuple[int, int] = PAD_LR,
        pad_ud: tuple[int, int] = PAD_UD,
        outer: tuple[int, int] = OUTER,
        width_pad: float = WIDTH_PAD,
        mirror_tolerance: int = MIRROR_TOLERANCE,
    ) -> None:
        self.save_intermediates = save_intermediates
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
        self.emitter_threshold_offset = emitter_threshold_offset
        self.max_side = max_side
        self.pad_lr = tuple(pad_lr)
        self.pad_ud = tuple(pad_ud)
        self.outer = tuple(outer)
        self.width_pad = width_pad
        self.mirror_tolerance = mirror_tolerance
        if save_intermediates:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def _save(self, name: str, image: np.ndarray) -> Path | None:
        """Write an intermediate or result image, unless diagnostics are off."""
        if not self.save_intermediates:
            return None
        return save_image(self.output_dir / name, image)

    def chip_detection(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        """Crop one Snap2 to the die.

        The die box comes from the green channel of that photo. The returned
        crop is the same photo, cut to that box.

        Returns (crop, bbox) with bbox = (x_min, y_min, x_max, y_max) in
        full-snap coordinates -- needed to place a chip-frame mask back on the
        full snap -- or None if the die is missing or too small.
        """
        h_orig, w_orig = image.shape[:2]
        bbox = green_die_bbox(image)
        x_min, y_min, x_max, y_max = bbox
        if (x_max - x_min) * (y_max - y_min) < (w_orig * h_orig * 0.1):
            logger.warning("green die is too small to be the package")
            return None
        return self.crop_die(image, bbox), bbox

    def crop_die(
        self, image: np.ndarray, bbox: tuple[int, int, int, int], scale: float | None = None
    ) -> np.ndarray:
        """Cut the snap to ``bbox`` and shrink it so the long side is ``max_side``.

        Pass ``scale`` to resize by that factor instead, keeping the pixel size of
        an earlier crop.
        """
        x_min, y_min, x_max, y_max = bbox
        crop = image[y_min:y_max, x_min:x_max]
        if scale is None:
            scale = min(1.0, self.max_side / max(crop.shape[:2]))
        if scale < 1.0:
            size = (round(crop.shape[1] * scale), round(crop.shape[0] * scale))
            crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        self._save("center_covering_chip.png", crop)

        logger.info(
            "die cropped to x:%d-%d y:%d-%d (%dx%d)",
            x_min, x_max, y_min, y_max,
            crop.shape[1], crop.shape[0],
        )
        return crop

    def centre_die_on_emitter(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int],
        crop: np.ndarray,
        emitter: Rect,
    ) -> tuple[int, int, int, int] | None:
        """Widen the die box so the emitter sits in its horizontal middle.

        The left and right banks end a fixed margin inside the die box. On some
        photos the green threshold stops short on one side of the package, which
        cuts that side's outer bonds out of its bank. The emitter is centred on
        the package, so the short side is extended to match the long one.

        Returns the widened box, or None when both sides already agree within
        ``mirror_tolerance`` full-snap pixels.
        """
        x_min, y_min, x_max, y_max = bbox
        ex, _, ew, _ = emitter
        centre = x_min + (ex + ew / 2) * (x_max - x_min) / crop.shape[1]
        left, right = centre - x_min, x_max - centre
        if abs(left - right) <= self.mirror_tolerance:
            return None
        half = max(left, right)
        widened = (
            max(0, round(centre - half)), y_min,
            min(image.shape[1], round(centre + half)), y_max,
        )
        logger.info(
            "die off-centre on the emitter (left %.0f, right %.0f px); widened x:%d-%d -> x:%d-%d",
            left, right, x_min, x_max, widened[0], widened[2],
        )
        return widened

    def emitter_detection(self, chip_green: np.ndarray) -> Rect | None:
        """Find the central emitter using area, aspect ratio and solidity.

        The mask is thresholded at Otsu + :data:`EMITTER_THRESHOLD_OFFSET`. An
        opening with a large kernel then breaks the thin bridges that can connect
        the emitter to the surrounding ring, so the ring is not picked up as one
        blob with it. Solidity rejects the ring itself: a filled rectangle scores
        near 1.0, a hollow frame scores far lower.
        """
        closed_mask = otsu_mask(chip_green, close_kernel=1,
                                threshold_offset=self.emitter_threshold_offset)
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
        pad_lr_x, pad_lr_y = self.pad_lr
        pad_ud_x, pad_ud_y = self.pad_ud
        outer_x, outer_y = self.outer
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
            "left": (outer_x, left_y, left_w - outer_x, left_h),
            "right": (right_x, left_y, chip_w - outer_x - right_x, left_h),
            "up": (up_x, outer_y, up_w, up_h - outer_y),
            "down": (up_x, down_y, up_w, chip_h - outer_y - down_y),
        }

        regions: dict[str, tuple[Rect, np.ndarray]] = {}
        for name, box in boxes.items():
            # Grow the crop sideways by WIDTH_PAD, split across both edges.
            x, y, bw, bh = box
            extra = bw * self.width_pad
            box = (round(x - extra / 2), y, round(bw + extra), bh)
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

    def propose(self, image_path: Path) -> Proposal | None:
        """Chip crop, emitter and wire-bank regions for one Snap2."""
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"cannot read image: {image_path}")
        logger.info("read snap, size %dx%d", image.shape[1], image.shape[0])

        chip = self.chip_detection(image)
        if chip is None:
            return None
        crop, chip_bbox = chip

        emitter = self.emitter_detection(crop)
        if emitter is None:
            logger.error("emitter detection failed; cannot derive wire regions")
            return None

        widened = self.centre_die_on_emitter(image, chip_bbox, crop, emitter)
        if widened is not None:
            # Keep the pixel size the banks were calibrated at, and move the
            # emitter already found rather than detecting it again.
            scale = crop.shape[1] / (chip_bbox[2] - chip_bbox[0])
            ex, ey, ew, eh = emitter
            emitter = (round(ex + (chip_bbox[0] - widened[0]) * scale), ey, ew, eh)
            chip_bbox = widened
            crop = self.crop_die(image, chip_bbox, scale)

        full_h, full_w = crop.shape[:2]
        die_w, die_h = chip_bbox[2] - chip_bbox[0], chip_bbox[3] - chip_bbox[1]
        return Proposal(
            image=crop,
            bbox=chip_bbox,
            emitter=emitter,
            regions=self.wire_regions(crop, emitter),
            scale_to_full=(die_w / full_w, die_h / full_h),
        )

    def run(self, image_path: Path) -> dict[str, Rect] | None:
        """Full proposal for one Snap2; saves the crops, returns the boxes."""
        proposal = self.propose(image_path)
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
    image: Path = typer.Argument(..., exists=True, help="Green Snap2 photo"),
    output_dir: Path = typer.Option(DEFAULT_OUTPUT_DIR, "--output-dir", "-o"),
    log_level: str = typer.Option("INFO", "--log-level"),
):
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(levelname)s %(message)s",
    )
    proposal = OsramRegionProposal(output_dir=output_dir)
    boxes = proposal.run(image)
    if boxes is None:
        raise SystemExit("region proposal failed")
    for name, box in boxes.items():
        logger.info("%-5s -> x:%d y:%d w:%d h:%d", name, *box)


if __name__ == "__main__":
    app()