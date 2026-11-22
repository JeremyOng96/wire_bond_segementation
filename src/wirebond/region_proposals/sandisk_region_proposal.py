import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from wirebond.region_proposals.region_proposal import Proposal, Rect, RegionProposal
from wirebond.utils import save_image

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("outputs/region_proposal")


@dataclass
class SandiskRegionProposalConfig:
    """Thresholds tuned on the 1026-FULL-NOP5 Snap1 photos (9344x7786).

    Defaults match dataset/extract_wire_region.ipynb, which cut the crops that
    nnU-Net Dataset533 was trained on, so proposal crops look like training crops.
    """

    threshold: int = 10  # a pixel is foreground if any channel exceeds this
    kernel_size: tuple[int, int] = (3, 3)  # dilation that joins wires to their die
    pad_width: int = 400  # width of the right-edge strip cut from each large die
    large_min_area: float = 6e6  # large NAND dies: ~7-14M px (7M when cut off by the frame)
    small_min_area: float = 1.5e6  # small controller dies + their wire ring: ~2M px
    # Small dies are ~1500x2265 (short/long side ~0.66); rejects the long thin rails
    # at the photo edge (~810x5000+, ~0.15) that have a similar area.
    small_min_aspect: float = 0.4
    max_large: int = 2
    max_small: int = 2
    # Only search columns [crop_start_x, crop_end_x); boxes stay in full-photo coordinates.
    crop_start_x: int = 0
    crop_end_x: int | None = None


# Backwards-compatible name used by older callers.
SandiskRegionProposal = SandiskRegionProposalConfig


class SanDiskRegionProposal(RegionProposal):
    """Up to four wire regions on a Sandisk Snap1 photo.

    - ``crop1``/``crop2``: right edge (``pad_width`` wide, full height) of the two
      large dies, where their wire bank is.
    - ``crop3``/``crop4``: full bounding box of the two small dies, including the
      ring of wires around them.

    Components are sorted into large/small by area, so a photo with only one large
    die in frame still gets its small dies as crop3/crop4 (not cut as a strip).
    Nothing is resized: boxes are in full-image coordinates and ``scale_to_full``
    is 1:1.
    """

    def __init__(
        self,
        config: SandiskRegionProposalConfig = SandiskRegionProposalConfig(),
        output_dir: Path | None = None,
        save_intermediates: bool = True,
    ):
        self.config = config
        self.save_intermediates = save_intermediates
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
        if save_intermediates:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def find_boxes(self, image: np.ndarray) -> dict[str, Rect]:
        """Return ``{"crop1": (x, y, w, h), ...}`` for the regions found in ``image``."""
        cfg = self.config

        # Search only a column window of the photo; shift boxes back by x0 below.
        x0 = cfg.crop_start_x
        image = image[:, x0:cfg.crop_end_x]
        if image.size == 0 or image.ndim != 3 or image.shape[2] < 3:
            return {}
        channel_max = cv2.max(cv2.max(image[..., 0], image[..., 1]), image[..., 2])
        _, binary = cv2.threshold(channel_max, cfg.threshold, 255, cv2.THRESH_BINARY)
        binary = cv2.dilate(binary, np.ones(cfg.kernel_size, np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        stats = stats[1:]  # drop the background
        stats = stats[np.argsort(stats[:, cv2.CC_STAT_AREA])[::-1]]

        large = [s for s in stats if s[cv2.CC_STAT_AREA] >= cfg.large_min_area]
        small = [
            s for s in stats
            if cfg.small_min_area <= s[cv2.CC_STAT_AREA] < cfg.large_min_area
            and min(s[2], s[3]) / max(s[2], s[3]) >= cfg.small_min_aspect
        ]

        boxes: dict[str, Rect] = {}
        for i, s in enumerate(large[: cfg.max_large], start=1):
            x, y, w, h = map(int, s[:4])
            width = min(cfg.pad_width, w)
            boxes[f"crop{i}"] = (x0 + x + w - width, y, width, h)
        for i, s in enumerate(small[: cfg.max_small], start=cfg.max_large + 1):
            x, y, w, h = map(int, s[:4])
            boxes[f"crop{i}"] = (x0 + x, y, w, h)
        return boxes

    def propose(self, image_path: Path) -> Proposal | None:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"cannot read image: {image_path}")

        stem = Path(image_path).stem
        regions: dict[str, tuple[Rect, np.ndarray]] = {}
        for name, box in self.find_boxes(image).items():
            x, y, w, h = box
            crop = image[y:y + h, x:x + w]
            if crop.size == 0:
                continue
            regions[name] = (box, crop)
            if self.save_intermediates:
                save_image(self.output_dir / f"{stem}_{name}.png", crop)

        if not regions:
            logger.warning("no wire regions found in %s", image_path)
            return None
        missing = [
            f"crop{i}"
            for i in range(1, self.config.max_large + self.config.max_small + 1)
            if f"crop{i}" not in regions
        ]
        if missing:
            logger.info("%s: no region for %s", stem, ", ".join(missing))

        full_h, full_w = image.shape[:2]
        return Proposal(
            image=image,
            bbox=(0, 0, full_w, full_h),
            regions=regions,
            scale_to_full=(1.0, 1.0),
        )
