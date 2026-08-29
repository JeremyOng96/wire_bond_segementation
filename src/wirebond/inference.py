import gc
import json
import os

import cv2
import torch
import hydra
import typer
import logging
import numpy as np
from PIL import Image
from pathlib import Path
from wirebond import DEFAULT_CONFIG_DIR
from wirebond.annotations import annotate
from wirebond.region_proposal import Proposal, RegionProposal
from wirebond.utils import (
    infer_precrop_aspect_fit_gpu, make_predictor, wants_second_snap)

logger = logging.getLogger(__name__)

class SegmentationPluginInference:
    """Plugin wrapper for wire-bond segmentation."""

    def __init__(self, config_path: Path | None = None, config_name: str = "unet_inference") -> None:
        assert torch.cuda.is_available(), "CUDA is not available, stopping inference"
        config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_DIR
        with hydra.initialize_config_dir(
            config_dir=str(config_path.resolve()), version_base=None
        ):
            self.config = hydra.compose(config_name=config_name)

        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.proposal = RegionProposal(
            output_dir=self.output_dir / "regions", save_intermediates=False
        )
        self.predictor = None
        self.last_annotations: dict | None = None

    @property
    def model_dir(self) -> Path:
        """Trained-model folder. WIREBOND_MODEL_DIR wins; relative paths are cwd-relative."""
        return Path(os.environ.get("WIREBOND_MODEL_DIR", self.config.model_dir)).expanduser()

    def model_init(self) -> None:
        """Load the predictor and warm the sliding window (first call is 2-8s otherwise).

        Safe to call again to reload: the previous predictor is released first, so
        two copies of the weights are never resident at once.
        """
        if self.predictor is not None:
            self.model_stop()
        self.predictor = make_predictor(
            self.model_dir,
            self.config.checkpoint,
            tile_step_size=self.config.tile_step_size,
            use_mirroring=self.config.use_mirroring,
            use_gaussian=self.config.use_gaussian,
            use_compile=self.config.use_compile,
        )
        patch = tuple(self.predictor.configuration_manager.patch_size)
        for size in ((patch[1] // 2, patch[0] * 2), (patch[1] * 3, patch[0])):
            blank = Image.new("RGB", size, (128, 128, 128))
            self._infer(
                [blank], [(0, 0, *size)], size,
                green_crops=[blank] if wants_second_snap(self.predictor) else None,
            )
        torch.cuda.synchronize()

    def model_stop(self) -> None:
        """Release the predictor and its GPU memory. The plugin stays reusable.

        :meth:`run` lazy-initialises, so a stopped plugin restarts itself on the
        next call -- that reloads 1.1GB, so only stop when you are done for a
        while. Idempotent: stopping an already-stopped plugin is a no-op.
        """
        if self.predictor is None:
            return
        self.predictor = None
        # The predictor holds the network, which holds the CUDA tensors. Collect
        # before emptying the cache, or the freed blocks are still referenced and
        # empty_cache() returns them to the pool instead of to the driver.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        logger.info("model stopped; GPU memory released")

    def _infer(self, crops, boxes_xyxy, canvas_size, green_crops=None) -> np.ndarray:
        return infer_precrop_aspect_fit_gpu(
            crops,
            boxes_xyxy,
            canvas_size,
            self.predictor,
            green_precrops=green_crops,
            tall_scale=self.config.tall_scale,
            wide_scale=self.config.wide_scale,
            tile_batch_size=self.config.tile_batch_size,
            use_gaussian=self.config.use_gaussian,
            amp=self.config.amp,
            # None -> nnU-Net's argmax (p > 0.5). Raise it to thin the mask.
            prob_threshold=self.config.get("prob_threshold", None),
        )

    def segment(self, proposal: Proposal) -> np.ndarray:
        """Segment the proposed wire banks; returns a mask in the CHIP frame."""
        # Checkpoints trained on both snaps need Snap2's pixels too; the proposal
        # already carries the green chip crop, so the same boxes cut both views.
        need_green = wants_second_snap(self.predictor)
        crops, greens, boxes = [], [], []
        for name, (box, crop) in proposal.regions.items():
            if crop.size == 0:
                logger.warning("skipping empty region %r", name)
                continue
            x, y, bw, bh = box
            crops.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            if need_green:
                gcrop = proposal.chip_green[y:y + bh, x:x + bw]
                greens.append(Image.fromarray(cv2.cvtColor(gcrop, cv2.COLOR_BGR2RGB)))
            boxes.append((x, y, x + bw, y + bh))
        if not crops:
            raise RuntimeError("no usable wire-bank regions to segment")
        chip_h, chip_w = proposal.chip_rgb.shape[:2]
        return self._infer(crops, boxes, (chip_w, chip_h),
                           green_crops=greens if need_green else None)

    def run(
        self,
        image: Path,
        image_green: Path,
        write_annotations: bool = True,
        min_area: int = 0,
    ) -> np.ndarray | None:
        """Propose, segment, save. Returns the full-snap mask.

        Also writes ``<stem>_annotations.json`` (RLE + xyxy boxes in ORIGINAL-image
        coordinates) unless ``write_annotations`` is off. The return value stays the
        mask array; grab the record itself from :attr:`last_annotations` or by
        calling :meth:`annotate` directly.
        """
        if self.predictor is None:
            self.model_init()

        proposal = self.proposal.propose(image, image_green)
        if proposal is None:
            logger.error("region proposal failed for %s", image)
            return None
        chip_mask = self.segment(proposal)

        full_w, full_h = Image.open(image).size
        full_mask = np.zeros((full_h, full_w), dtype=np.uint8)
        x_min, y_min, x_max, y_max = proposal.chip_bbox
        full_mask[y_min:y_max, x_min:x_max] = chip_mask

        out = self.output_dir / f"{Path(image).stem}_mask.png"
        cv2.imwrite(str(out), full_mask * 255)
        logger.info("%s -> %s (%d wire pixels)", Path(image).stem, out, full_mask.sum())

        self.last_annotations = self.annotate(full_mask, image, proposal, min_area=min_area)
        if write_annotations:
            ann_out = self.output_dir / f"{Path(image).stem}_annotations.json"
            ann_out.write_text(json.dumps(self.last_annotations))
            logger.info(
                "%s -> %s (%d instances)",
                Path(image).stem, ann_out, self.last_annotations["num_instances"],
            )
        return full_mask

    def annotate(
        self,
        full_mask: np.ndarray,
        image: Path | None = None,
        proposal: Proposal | None = None,
        min_area: int = 0,
    ) -> dict:
        """RLE + xyxy annotations for a FULL-FRAME mask, in original-image coordinates.

        When a proposal is supplied its chip box and wire-bank regions are carried
        through too, lifted out of chip-crop coordinates into the original frame.
        """
        record = annotate(
            full_mask, image=str(image) if image is not None else None,
            min_area=min_area,
            # off by default: it costs ~20 s/snap and over-splits on some masks
            split_merged=bool(self.config.get("split_merged", False)),
        )
        if proposal is not None:
            cx, cy, cx2, cy2 = proposal.chip_bbox
            record["chip_bbox_xyxy"] = [int(cx), int(cy), int(cx2), int(cy2)]
            record["regions"] = [
                {
                    "name": name,
                    # region boxes are chip-relative; shift them into the original frame
                    "bbox_xyxy": [int(cx + rx), int(cy + ry),
                                  int(cx + rx + rw), int(cy + ry + rh)],
                }
                for name, ((rx, ry, rw, rh), _crop) in proposal.regions.items()
            ]
        return record


# --------------------------------------------------------------- plugin hooks
#
# The three callables below are what a host loads from the "wirebond.plugin"
# entry-point group. They wrap one module-level plugin so the weights stay
# resident between init and stop -- which is the whole reason the two exist.
# Import SegmentationPluginInference directly if you want to manage the
# lifetime yourself (e.g. two models side by side).

_PLUGIN: SegmentationPluginInference | None = None


def model_init(config_path: Path | None = None) -> SegmentationPluginInference:
    """Construct (once) and load the shared plugin. Returns it for direct use."""
    global _PLUGIN
    if _PLUGIN is None:
        _PLUGIN = SegmentationPluginInference(config_path)
    _PLUGIN.model_init()
    return _PLUGIN


def model_infer(
    image: Path,
    image_green: Path,
    write_annotations: bool = True,
    min_area: int = 0,
) -> np.ndarray | None:
    """Segment one snap pair, initialising the shared plugin if needed.

    Returns the full-snap mask, or None if region proposal found no die.
    """
    if _PLUGIN is None or _PLUGIN.predictor is None:
        model_init()
    return _PLUGIN.run(
        image, image_green, write_annotations=write_annotations, min_area=min_area
    )


def model_stop() -> None:
    """Release the shared plugin's GPU memory. The next init/infer reloads it."""
    if _PLUGIN is not None:
        _PLUGIN.model_stop()


app = typer.Typer(add_completion=False)


@app.command()
def main(
    image: Path = typer.Argument(..., exists=True, help="RGB snap (Snap1)"),
    image_green: Path = typer.Argument(..., exists=True, help="Green snap (Snap2)"),
    config_path: Path = typer.Option(DEFAULT_CONFIG_DIR, "--config-path"),
    log_level: str = typer.Option("INFO", "--log-level"),
    annotations: bool = typer.Option(
        True, "--annotations/--no-annotations",
        help="Write <stem>_annotations.json (RLE + xyxy boxes, original-image coords)",
    ),
    min_area: int = typer.Option(
        0, "--min-area", help="Drop instances smaller than this many pixels"
    ),
) -> None:
    """Segment wire bonds in one snap pair."""
    logging.basicConfig(level=log_level.upper(), format="%(levelname)s %(message)s")
    try:
        plugin = SegmentationPluginInference(config_path)
        mask = plugin.run(
            image, image_green, write_annotations=annotations, min_area=min_area
        )
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        # Operator error (bad model dir, mismatched snap pair, no GPU) -- report it
        # as a message rather than a traceback; real bugs still propagate.
        logger.error("%s", exc)
        raise typer.Exit(code=1)
    if mask is None:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
