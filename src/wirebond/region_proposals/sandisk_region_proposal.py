import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from wirebond.region_proposal import Proposal
from wirebond.utils import save_image

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("outputs/region_proposal")


@dataclass
class SandiskRegionProposal:
    pad_width: int = 400
    min_area: int = 5e6
    kernel_size: tuple[int, int] = (50, 50)
    threshold: int = 50


class SanDiskRegionProposal:
    """Right edge, full height, of the two largest bright blocks on a Snap1 photo.

    Unlike the HRJ/Osram die, nothing here is resized: ``propose`` returns a
    Proposal whose "chip" is the whole original photo, so region boxes are
    already in full-image coordinates and ``scale_to_full`` is 1:1.
    """

    def __init__(
        self,
        config: SandiskRegionProposal = SandiskRegionProposal(),
        output_dir: Path | None = None,
        save_intermediates: bool = True,
    ):
        self.config = config
        self.save_intermediates = save_intermediates
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
        if save_intermediates:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def preprocess(self, image: np.ndarray) -> list[np.ndarray] | None:
        binary_img = np.any(image > self.config.threshold, axis=2).astype(np.uint8) * 255
        kernel = np.ones(self.config.kernel_size, np.uint8)
        binary_img = cv2.dilate(binary_img, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary_img, 8)
        areas = stats[1:, cv2.CC_STAT_AREA]  # ignore the background
        order = np.argsort(areas)[::-1]
        crops = []
        # extract the largest two regions, ignoring the background
        for rank, area_index in enumerate(order[:2], start=1):
            if areas[area_index] <= self.config.min_area:
                continue
            label = int(area_index) + 1
            x, y, w, h = map(int, stats[label, :4])
            width = min(self.config.pad_width, w)
            crop = image[y:y + h, x + w - width:x + w]
            if crop.size == 0:
                return None
            crops.append(crop)
        return crops

    def propose(self, image_path: Path) -> Proposal | None:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"cannot read image: {image_path}")

        binary_img = np.any(image > self.config.threshold, axis=2).astype(np.uint8) * 255
        kernel = np.ones(self.config.kernel_size, np.uint8)
        binary_img = cv2.dilate(binary_img, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary_img, 8)
        areas = stats[1:, cv2.CC_STAT_AREA]  # ignore the background
        order = np.argsort(areas)[::-1]
        regions: dict[str, tuple[tuple[int, int, int, int], np.ndarray]] = {}
        stem = Path(image_path).stem
        # extract the largest two regions, ignoring the background
        for rank, area_index in enumerate(order[:2], start=1):
            if areas[area_index] <= self.config.min_area:
                continue
            label = int(area_index) + 1
            x, y, w, h = map(int, stats[label, :4])
            width = min(self.config.pad_width, w)
            box = (x + w - width, y, width, h)
            crop = image[y:y + h, x + w - width:x + w]
            if crop.size == 0:
                continue
            regions[f"crop{rank}"] = (box, crop)
            if self.save_intermediates:
                save_image(self.output_dir / f"{stem}_crop{rank}.png", crop)

        if not regions:
            logger.warning("no wire-bank regions found in %s", image_path)
            return None

        full_h, full_w = image.shape[:2]
        return Proposal(
            chip_green=image,
            chip_rgb=image,
            chip_bbox=(0, 0, full_w, full_h),
            emitter=(0, 0, 0, 0),
            regions=regions,
            scale_to_full=(1.0, 1.0),
        )
