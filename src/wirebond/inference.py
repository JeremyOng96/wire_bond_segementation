import gc
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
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
from wirebond.region_proposals.region_proposal import Proposal
from wirebond.region_proposals.sandisk_region_proposal import (
    SanDiskRegionProposal, SandiskRegionProposalConfig)
from wirebond.region_proposals.osram_region_proposal import OsramRegionProposal
from wirebond.utils import (
    inference_precrop, make_predictor)

logger = logging.getLogger(__name__)
from torch.profiler import profile, record_function, ProfilerActivity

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

        region_output_dir = self.config.get("region_output_dir", self.output_dir / "regions")
        save_regions = bool(self.config.get("save_regions", False))
        if self.config.get("osram_region_proposal", False):
            self.proposal = OsramRegionProposal(
                output_dir=region_output_dir,
                save_intermediates=save_regions,
                emitter_threshold_offset=self.config.emitter_threshold_offset,
                max_side=self.config.max_side,
                pad_lr=tuple(self.config.pad_lr),
                pad_ud=tuple(self.config.pad_ud),
                outer=tuple(self.config.outer),
                width_pad=self.config.width_pad,
            )
        else:
            self.proposal = SanDiskRegionProposal(
                config=SandiskRegionProposalConfig(
                    crop_start_x=int(self.config.get("crop_start_x", 0)),
                    crop_end_x=self.config.get("crop_end_x", None),
                ),
                output_dir=region_output_dir,
                save_intermediates=save_regions,
            )
        self.queue = deque(maxlen=10)
        self.predictor = None
        self.small_predictor = None
        self.last_annotations: dict | None = None

    @property
    def batch_size(self) -> int:
        """Sliding-window patches per forward pass (1 = stock nnU-Net path)."""
        return int(self.config.get("batch_size", 1))

    @property
    def probability_threshold(self) -> float:
        """Keep a pixel where P(wire) exceeds this. 0.5 matches nnU-Net argmax."""
        return float(self.config.get("probability_threshold", 0.5))

    @property
    def model_dir(self) -> Path:
        """Trained-model folder. WIREBOND_MODEL_DIR wins; relative paths are cwd-relative."""
        return Path(os.environ.get("WIREBOND_MODEL_DIR", self.config.model_dir)).expanduser()

    def _make(self, model_dir: Path, checkpoint: str) -> object:
        return make_predictor(
            model_dir,
            checkpoint,
            tile_step_size=self.config.tile_step_size,
            use_mirroring=self.config.use_mirroring,
            use_gaussian=self.config.use_gaussian,
            use_compile=self.config.use_compile,
        )

    def _warm(self, predictor) -> None:
        patch = tuple(predictor.configuration_manager.patch_size)
        for size in ((patch[1] // 2, patch[0] * 2), (patch[1] * 3, patch[0])):
            blank = Image.new("RGB", size, (128, 128, 128))
            inference_precrop(
                [blank], [(0, 0, *size)], size, predictor,
                batch_size=self.batch_size,
                probability_threshold=self.probability_threshold,
            )

    def model_init(self) -> None:
        """Load the predictor and warm the sliding window (first call is 2-8s otherwise).

        Safe to call again to reload: the previous predictor is released first, so
        two copies of the weights are never resident at once. When the config names
        a small-die model, that predictor is loaded beside the large-die one.
        """
        if self.predictor is not None or self.small_predictor is not None:
            self.model_stop()
        self.predictor = self._make(self.model_dir, self.config.checkpoint)
        self._warm(self.predictor)
        small_dir = self.config.get("small_model_dir")
        if small_dir:
            self.small_predictor = self._make(
                Path(small_dir).expanduser(),
                self.config.get("small_checkpoint", "checkpoint_final.pth"),
            )
            self._warm(self.small_predictor)
            logger.info("small-die model %s", small_dir)
        torch.cuda.synchronize()

    def model_stop(self) -> None:
        if self.predictor is None and self.small_predictor is None:
            return
        self.predictor = None
        self.small_predictor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        logger.info("model stopped; GPU memory released")

    def _write_overlay(self, image: Path, full_mask: np.ndarray) -> Path:
        """Blend wire pixels in red onto the original photo and save it."""
        photo = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if photo is None:
            raise RuntimeError(f"could not read {image} for the overlay")
        if photo.shape[:2] != full_mask.shape:
            raise RuntimeError(
                f"overlay size {photo.shape[:2]} does not match mask {full_mask.shape}"
            )
        overlay = photo.copy()
        wire = full_mask > 0
        red = np.array([40, 40, 255], dtype=np.float32)
        overlay[wire] = (
            0.35 * photo[wire].astype(np.float32) + 0.65 * red
        ).astype(np.uint8)
        out = self.output_dir / f"{Path(image).stem}_overlay.jpg"
        cv2.imwrite(str(out), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return out

    def _predictor_for(self, region_name: str):
        small_regions = set(self.config.get("small_regions", []) or [])
        if region_name in small_regions and self.small_predictor is not None:
            return self.small_predictor
        return self.predictor

    def segment(self, proposal) -> np.ndarray:
        groups: dict[int, tuple] = {}
        for name, (box, crop) in proposal.regions.items():
            if crop.size == 0:
                logger.warning("skipping empty region %r", name)
                continue
            predictor = self._predictor_for(name)
            _predictor, crops, boxes = groups.setdefault(id(predictor), (predictor, [], []))
            x, y, bw, bh = box
            crops.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            boxes.append((x, y, x + bw, y + bh))
            logger.info(
                "region %s -> %s",
                name,
                "small die" if predictor is self.small_predictor else "large die",
            )
        if not groups:
            raise RuntimeError("no usable wire-bank regions to segment")

        chip_h, chip_w = proposal.image.shape[:2]
        canvas = np.zeros((chip_h, chip_w), dtype=np.uint8)
        for predictor, crops, boxes in groups.values():
            piece = inference_precrop(
                crops, boxes, (chip_w, chip_h), predictor,
                batch_size=self.batch_size,
                probability_threshold=self.probability_threshold,
            )
            np.maximum(canvas, piece, out=canvas)
        return canvas

    def run(
        self,
        image: Path,
        write_annotations: bool = True,
        min_area: int = 0,
        mask_overlay: bool = False,
    ) -> np.ndarray | None:

        if self.predictor is None:
            self.model_init()

        proposal = self.proposal.propose(image)
        if proposal is None:
            logger.error("region proposal failed for %s", image)
            return None
        chip_mask = self.segment(proposal)

        full_w, full_h = Image.open(image).size
        full_mask = np.zeros((full_h, full_w), dtype=np.uint8)
        x_min, y_min, x_max, y_max = proposal.bbox
        target_size = (x_max - x_min, y_max - y_min)
        if chip_mask.shape != (target_size[1], target_size[0]):
            chip_mask = cv2.resize(
                chip_mask, target_size, interpolation=cv2.INTER_NEAREST
            )
        full_mask[y_min:y_max, x_min:x_max] = chip_mask

        stem = Path(image).stem
        out = self.output_dir / f"{stem}_mask.png"

        # Mask PNG, overlay and annotations are independent and mostly OpenCV/NumPy
        # (which release the GIL), so run them side by side. The ``with`` block
        # waits for all three before run() returns, so outputs are complete and
        # last_annotations is this photo's.
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=3) as executor:
            mask_future = executor.submit(cv2.imwrite, str(out), full_mask * 255)
            overlay_future = (
                executor.submit(self._write_overlay, image, full_mask) if mask_overlay else None
            )
            ann_future = executor.submit(
                self.annotate, full_mask, image, proposal, min_area=min_area
            )
            if not mask_future.result():  # .result() re-raises any thread exception
                raise RuntimeError(f"could not write {out}")
            logger.info("%s -> %s (%d wire pixels)", stem, out, full_mask.sum())
            if overlay_future is not None:
                logger.info("%s -> %s", stem, overlay_future.result())
            self.last_annotations = ann_future.result()
        logger.info("%s: mask/overlay/annotations in %.2fs", stem, time.perf_counter() - t0)

        if write_annotations:
            ann_out = self.output_dir / f"{Path(image).stem}_annotations.json"
            ann_out.write_text(json.dumps(self.last_annotations))
            logger.info(
                "%s -> %s (%d instances)",
                stem, ann_out, self.last_annotations["num_instances"],
            )
        return full_mask

    @staticmethod
    def _mask_regions(proposal: Proposal) -> list[tuple[int, int, int, int]]:
        """Full-frame xyxy boxes that hold every segmented pixel.

        Region boxes are in chip-crop coordinates; the chip mask is resized onto
        ``proposal.bbox`` with nearest-neighbour, so each mapped box is padded by
        a couple of source pixels to cover rounding. ``annotate`` checks the
        boxes really hold the whole mask and falls back to the full frame if not.
        """
        cx, cy, _, _ = proposal.bbox
        sx, sy = getattr(proposal, "scale_to_full", (1.0, 1.0))
        pad_x, pad_y = int(np.ceil(sx)) + 1, int(np.ceil(sy)) + 1
        return [
            (
                int(np.floor(cx + rx * sx)) - pad_x,
                int(np.floor(cy + ry * sy)) - pad_y,
                int(np.ceil(cx + (rx + rw) * sx)) + pad_x,
                int(np.ceil(cy + (ry + rh) * sy)) + pad_y,
            )
            for (rx, ry, rw, rh), _crop in proposal.regions.values()
        ]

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
            regions=self._mask_regions(proposal) if proposal is not None else None,
        )
        if proposal is not None:
            cx, cy, cx2, cy2 = proposal.bbox
            scale_x, scale_y = getattr(proposal, "scale_to_full", (1.0, 1.0))
            record["chip_bbox_xyxy"] = [int(cx), int(cy), int(cx2), int(cy2)]
            record["regions"] = [
                {
                    "name": name,
                    # region boxes are chip-relative; shift them into the original frame
                    "bbox_xyxy": [
                        int(round(cx + rx * scale_x)),
                        int(round(cy + ry * scale_y)),
                        int(round(cx + (rx + rw) * scale_x)),
                        int(round(cy + (ry + rh) * scale_y)),
                    ],
                }
                for name, ((rx, ry, rw, rh), _crop) in proposal.regions.items()
            ]
        return record

_PLUGIN: SegmentationPluginInference | None = None


def model_init(
    config_path: Path | None = None, config_name: str = "unet_inference"
) -> SegmentationPluginInference:
    """Construct (once) and load the shared plugin. Returns it for direct use."""
    global _PLUGIN
    if _PLUGIN is None:
        _PLUGIN = SegmentationPluginInference(config_path, config_name)
    _PLUGIN.model_init()
    return _PLUGIN


def model_infer(
    image: Path,
    write_annotations: bool = True,
    min_area: int = 0,
    mask_overlay: bool = False,
) -> np.ndarray | None:
    """Segment one photo, initialising the shared plugin if needed.

    Returns the full-photo mask, or None if region proposal found nothing.
    """
    if _PLUGIN is None or _PLUGIN.predictor is None:
        model_init()
    return _PLUGIN.run(
        image, write_annotations=write_annotations, min_area=min_area, mask_overlay=mask_overlay
    )


def model_stop() -> None:
    """Release the shared plugin's GPU memory. The next init/infer reloads it."""
    if _PLUGIN is not None:
        _PLUGIN.model_stop()


app = typer.Typer(add_completion=False)


@app.command()
def main(
    image_path: Path = typer.Argument(
        ..., exists=True,
    ),
    config_path: Path = typer.Option(DEFAULT_CONFIG_DIR, "--config-path"),
    config_name: str = typer.Option(
        "unet_inference", "--config-name",
        help="Yaml stem inside --config-path, e.g. sandisk_inference or osram_inference",
    ),
    mask_overlay: bool = typer.Option(False, "--mask-overlay", help="Overlay the mask on the image"),
    log_level: str = typer.Option("INFO", "--log-level"),
    annotations: bool = typer.Option(
        True, "--annotations/--no-annotations",
        help="Write <stem>_annotations.json (RLE + xyxy boxes, original-image coords)",
    ),
    min_area: int = typer.Option(
        0, "--min-area", help="Drop instances smaller than this many pixels"
    ),
    profiler: bool = typer.Option(
        True, "--profiler/--no-profiler",
        help="Record a PyTorch profiler trace under output_dir/trace. Off is faster.",
    ),
) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(levelname)s %(message)s",
    )

    plugin = SegmentationPluginInference(config_path, config_name)
    plugin.model_init()

    def infer() -> None:
        plugin.run(
            image_path,
            write_annotations=annotations,
            min_area=min_area,
            mask_overlay=mask_overlay,
        )

    if not profiler:
        infer()
        return

    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with profile(activities=activities, profile_memory=True) as prof:
        with record_function("model_inference"):
            infer()

    for sort_by in ("cpu_memory_usage", "cuda_memory_usage"):
        table = prof.key_averages().table(sort_by=sort_by, row_limit=10)
        logger.info("profiler %s\n%s", sort_by, table)
    trace_dir = plugin.output_dir / "trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"{image_path.stem}_profiler_trace.json"
    prof.export_chrome_trace(str(trace_path))
    logger.info("profiler trace -> %s", trace_path)



if __name__ == "__main__":
    app()
