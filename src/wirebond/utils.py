import os
import cv2
import torch
import logging
import numpy as np
from PIL import Image
from pathlib import Path
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.inference.export_prediction import (
    convert_predicted_logits_to_segmentation_with_correct_shape,
)
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian

logger = logging.getLogger(__name__)

DEFAULT_SPACING = (999, 1, 1) 
DEFAULT_TALL_SCALE = 0.75
DEFAULT_WIDE_SCALE_NORM = 0.90
DEFAULT_LABEL_THRESHOLD = 50
DEFAULT_MAX_SIDE = 1536

_AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


# ----------------------------------------------------------- image helpers

def otsu_mask(image_bgr: np.ndarray, close_kernel: int,
              threshold_offset: int = 0) -> np.ndarray:
    """Grayscale -> blur -> Otsu threshold -> morphological close.

    ``threshold_offset`` re-thresholds at Otsu's value plus the offset. The
    wirebond_detection2 emitter detector uses +15, which tightens the mask around
    the bright emitter and stops it bleeding into the surrounding die.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_value, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if threshold_offset:
        _, thresh = cv2.threshold(
            blurred, otsu_value + threshold_offset, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel))
    return cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)


def find_center_covering_contour(
    contours: list[np.ndarray], img_w: int, img_h: int
) -> np.ndarray | None:
    """Return the first contour that actually contains the image centre.

    The bounding-box check is only a cheap pre-filter; ``pointPolygonTest``
    decides, so a contour whose bbox spans the centre but whose shape does not
    enclose it is rejected.
    """
    center = (img_w // 2, img_h // 2)
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (x <= center[0] <= x + bw and y <= center[1] <= y + bh):
            continue
        if cv2.pointPolygonTest(contour, center, False) >= 0:
            return contour
    return None


def clamp_box(
    box: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    """Clamp an (x, y, w, h) box to an image, so box and crop always agree.

    Numpy silently truncates an out-of-range slice, so an unclamped box reports a
    width the crop does not have -- downstream that either misplaces the mask or
    raises a broadcast error at stitch time.
    """
    x, y, bw, bh = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + bw), min(height, y + bh)
    return x0, y0, x1 - x0, y1 - y0


def save_image(path: Path, image: np.ndarray) -> Path:
    """Write an image, creating the parent directory if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    logger.debug("wrote %s", path)
    return path


def pil_rgb_to_nnunet_npy(image: Image.Image) -> tuple[np.ndarray, dict]:
    """PIL RGB -> nnU-Net array (C, 1, H, W) float32 + properties dict."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    data = arr.transpose(2, 0, 1)[:, None]
    return data, {"spacing": DEFAULT_SPACING}

def preprocess_crop(
    predictor: nnUNetPredictor,
    image: Image.Image,
) -> tuple[torch.Tensor, dict]:
    """Run nnU-Net preprocessor in-process (no subprocess / disk)."""
    npy, props = pil_rgb_to_nnunet_npy(image)
    preprocessor = predictor.configuration_manager.preprocessor_class(verbose=False)
    data, _, props = preprocessor.run_case_npy(
        npy,
        None,
        props,
        predictor.plans_manager,
        predictor.configuration_manager,
        predictor.dataset_json,
    )
    tensor = torch.from_numpy(data).to(
        device=predictor.device, dtype=torch.float32, non_blocking=True
    )
    return tensor, props

def _scale_for(width: int, height: int, tall_scale: float, wide_scale: float) -> float:
    return wide_scale if width > height else tall_scale

@torch.inference_mode()
def predict_sliding_window_logits_batched(
    predictor: nnUNetPredictor,
    data: torch.Tensor,
    *,
    forward_fn=None,
    tile_batch_size: int = 8,
    use_gaussian: bool | None = None,
    amp: str | None = None,
) -> torch.Tensor:
    """Batched sliding-window logits, optionally under autocast.

    Routed through nnU-Net's mirror helper so predictor.use_mirroring is honoured;
    calling predictor.network directly here silently drops TTA.
    """
    if amp is not None and amp not in _AMP_DTYPES:
        raise ValueError(f"amp must be one of {sorted(_AMP_DTYPES)} or None, got {amp!r}")

    if forward_fn is None:
        _net = predictor._internal_maybe_mirror_and_predict
        if amp is None:
            def forward_fn(batch: torch.Tensor) -> torch.Tensor:
                return _net(batch.float())
        else:
            _dtype = _AMP_DTYPES[amp]

            def forward_fn(batch: torch.Tensor) -> torch.Tensor:
                with torch.autocast("cuda", dtype=_dtype):
                    return _net(batch.float())

    if use_gaussian is None:
        use_gaussian = predictor.use_gaussian

    patch_size = tuple(predictor.configuration_manager.patch_size)
    device = predictor.device
    predictor.network = predictor.network.to(device)
    data, slicer_revert_padding = pad_nd_image(
        data, patch_size, "constant", {"value": 0}, True, None
    )
    data = data.to(device)
    slicers = predictor._internal_get_sliding_window_slicers(data.shape[1:])

    predicted_logits = torch.zeros(
        (predictor.label_manager.num_segmentation_heads, *data.shape[1:]),
        dtype=torch.half,
        device=device,
    )
    n_predictions = torch.zeros(data.shape[1:], dtype=torch.half, device=device)
    gaussian = compute_gaussian(patch_size, device=device) if use_gaussian else 1

    for start in range(0, len(slicers), tile_batch_size):
        batch_slicers = slicers[start : start + tile_batch_size]
        patches = torch.cat([data[sl][None] for sl in batch_slicers], dim=0)
        preds = forward_fn(patches)
        for pred, sl in zip(preds, batch_slicers):
            piece = pred.to(device=device, dtype=torch.half)
            if use_gaussian:
                piece = piece * gaussian
            predicted_logits[sl] += piece
            n_predictions[sl[1:]] += gaussian

    torch.div(predicted_logits, n_predictions, out=predicted_logits)
    return predicted_logits[(slice(None), *slicer_revert_padding[1:])]


@torch.inference_mode()
def predict_mask_from_preprocessed(
    predictor: nnUNetPredictor,
    data: torch.Tensor,
    props: dict,
    *,
    forward_fn=None,
    tile_batch_size: int = 1,
    use_gaussian: bool | None = None,
    amp: str | None = None,
) -> np.ndarray:
    """Sliding-window logits on GPU, then resample + argmax in-process."""
    if forward_fn is None and tile_batch_size <= 1 and amp is None:
        logits = predictor.predict_logits_from_preprocessed_data(data)
    else:
        logits = predict_sliding_window_logits_batched(
            predictor,
            data,
            forward_fn=forward_fn,
            tile_batch_size=max(tile_batch_size, 1),
            use_gaussian=use_gaussian,
            amp=amp,
        ).cpu()

    seg = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits,
        predictor.plans_manager,
        predictor.configuration_manager,
        predictor.label_manager,
        props,
    )
    if seg.ndim == 3:
        seg = seg[0]
    return (seg > 0).astype(np.uint8)


def predict_crop_mask_gpu(
    predictor: nnUNetPredictor,
    image: Image.Image,
    *,
    forward_fn=None,
    tile_batch_size: int = 1,
    use_gaussian: bool | None = None,
    amp: str | None = None,
) -> np.ndarray:
    """Full crop path: PIL -> preprocess -> GPU infer -> binary mask (H, W)."""
    data, props = preprocess_crop(predictor, image)
    return predict_mask_from_preprocessed(
        predictor,
        data,
        props,
        forward_fn=forward_fn,
        tile_batch_size=tile_batch_size,
        use_gaussian=use_gaussian,
        amp=amp,
    )

def fit_precrop_norm_rgb(
    image: Image.Image,
    tall_scale: float = DEFAULT_TALL_SCALE,
    wide_scale: float = DEFAULT_WIDE_SCALE_NORM,
) -> Image.Image:
    """Width-normalizing prep: per-bank-shape scale so wire width is uniform."""
    w, h = image.size
    scale = _scale_for(w, h, tall_scale, wide_scale)
    if scale == 1.0:
        return image.convert("RGB")
    target = (max(1, round(w * scale)), max(1, round(h * scale)))
    return image.convert("RGB").resize(target, Image.LANCZOS)


def infer_precrop_aspect_fit_gpu(
    precrops: list[Image.Image],
    rectangles: list[tuple[int, int, int, int]],
    canvas_size: tuple[int, int],
    predictor: nnUNetPredictor,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    wide_scale: float = DEFAULT_WIDE_SCALE_NORM,
    tall_scale: float = DEFAULT_TALL_SCALE,
    forward_fn=None,
    tile_batch_size: int = 1,
    use_gaussian: bool | None = None,
    amp: str | None = None,
) -> np.ndarray:
    """Aspect-fit precrops, infer in GPU memory, stitch to native canvas."""
    width, height = canvas_size
    canvas = np.zeros((height, width), dtype=np.uint8)

    for base_crop, (xa, ya, xb, yb) in zip(precrops, rectangles):
        prepared = fit_precrop_norm_rgb(
            base_crop, tall_scale=tall_scale, wide_scale=wide_scale
        )
        piece = predict_crop_mask_gpu(
            predictor,
            prepared,
            forward_fn=forward_fn,
            tile_batch_size=tile_batch_size,
            use_gaussian=use_gaussian,
            amp=amp,
        )

        target_h, target_w = yb - ya, xb - xa
        native_w, native_h = base_crop.size
        infer_w, infer_h = prepared.size
        if piece.shape != (infer_h, infer_w):
            piece = cv2.resize(piece, (infer_w, infer_h), interpolation=cv2.INTER_NEAREST)
        if (native_w, native_h) != (infer_w, infer_h):
            piece = cv2.resize(piece, (native_w, native_h), interpolation=cv2.INTER_NEAREST)
        if piece.shape != (target_h, target_w):
            piece = cv2.resize(piece, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        np.maximum(canvas[ya:yb, xa:xb], piece, out=canvas[ya:yb, xa:xb])

    return canvas


def _install_trainer_fallback() -> None:
    """Let a checkpoint load when its training class is not importable.

    nnU-Net records the training class name in the checkpoint and looks it up for
    exactly one purpose: calling ``build_network_architecture``. These checkpoints
    were trained with custom trainers that never shipped inside ``nnunetv2``, so
    the lookup raises and tells you to point ``nnUNet_extTrainer`` at their source.

    Those trainers override only training concerns -- ``_build_loss``,
    ``get_training_transforms``, epoch hooks -- and inherit
    ``build_network_architecture`` unchanged from ``nnUNetTrainer``, which derives
    the architecture from plans.json. The base class therefore builds an identical
    network, and inference does not need the training code at all.

    The real lookup runs first, so ``nnUNet_extTrainer`` still wins when it is set.
    A trainer that *does* override ``build_network_architecture`` would genuinely
    need its source; the warning exists so that case is visible rather than silent.
    """
    import nnunetv2.inference.predict_from_raw_data as _pfrd
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    original = _pfrd.recursive_find_trainer_class_by_name
    if getattr(original, "_wirebond_fallback", False):
        return

    def find_trainer_class(trainer_name: str, *args, **kwargs):
        try:
            return original(trainer_name, *args, **kwargs)
        except Exception as exc:
            # Broad on purpose: the lookup imports EVERY module under
            # nnunetv2/training/nnUNetTrainer to scan for the class, so an
            # unrelated sibling can abort it. primus_trainers.py, for one, pulls
            # in timm -> torchvision, which raises if torchvision's build does
            # not match torch. Log the real exception so an environment fault is
            # diagnosable rather than silently reported as a missing trainer.
            logger.warning(
                "trainer lookup for %r failed (%s: %s); falling back to "
                "nnUNetTrainer. The trainer only affects "
                "build_network_architecture, which the checkpoint's trainer does "
                "not override, so the network is unchanged. Set nnUNet_extTrainer "
                "to the trainer source if you need the real class.",
                trainer_name, type(exc).__name__, exc,
            )
            return nnUNetTrainer

    find_trainer_class._wirebond_fallback = True
    _pfrd.recursive_find_trainer_class_by_name = find_trainer_class


def make_predictor(
    model_dir: Path,
    checkpoint_name: str = "checkpoint_best.pth",
    tile_step_size: float = 0.5,
    use_mirroring: bool = True,
    use_gaussian: bool = True,
    use_compile: bool = False,
) -> nnUNetPredictor:

    _install_trainer_fallback()

    if use_compile:
        os.environ["nnUNet_compile"] = "true"
    else:
        os.environ.pop("nnUNet_compile", None)

    # nnU-Net would otherwise fail deep inside its loader with a bare
    # FileNotFoundError on plans.json/dataset.json; say which path was wrong.
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"model_dir does not exist: {model_dir}\n"
            "Set WIREBOND_MODEL_DIR to the trained-model folder, or fix "
            "model_dir in the config (relative paths resolve against the cwd)."
        )
    missing = [n for n in ("plans.json", "dataset.json") if not (model_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{model_dir} is not an nnU-Net model folder (missing {', '.join(missing)})"
        )
    if not (model_dir / "fold_0" / checkpoint_name).is_file():
        raise FileNotFoundError(
            f"checkpoint not found: {model_dir / 'fold_0' / checkpoint_name}"
        )

    predictor = nnUNetPredictor(
        tile_step_size=tile_step_size,
        use_gaussian=use_gaussian,
        use_mirroring=use_mirroring,
        perform_everything_on_device=True,
        device=torch.device("cuda"),
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_dir), use_folds=(0,), checkpoint_name=checkpoint_name
    )
    return predictor

