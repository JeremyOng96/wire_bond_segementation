import math
import os
import cv2
import torch
import logging
import numpy as np
from PIL import Image
from pathlib import Path
from nnunetv2.inference.export_prediction import (
    convert_predicted_logits_to_segmentation_with_correct_shape,
)
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

logger = logging.getLogger(__name__)

DEFAULT_SPACING = (999, 1, 1)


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

def shift_background_logit(logits: torch.Tensor, threshold: float) -> torch.Tensor:
    """Move the background logit so a later argmax keeps wire only when P(wire) > threshold.

    For two classes, P(wire) > t exactly when logit_wire > logit_bg + log(t / (1-t)).
    t == 0.5 is the nnU-Net argmax and leaves the logits unchanged.
    """
    if threshold == 0.5:
        return logits
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"probability_threshold must be between 0 and 1, got {threshold}")
    margin = math.log(threshold / (1.0 - threshold))
    shifted = logits.clone()
    shifted[0] = shifted[0] + margin
    return shifted


@torch.inference_mode()
def predict_mask_from_preprocessed(
    predictor: nnUNetPredictor,
    data: torch.Tensor,
    props: dict,
    probability_threshold: float = 0.5,
) -> np.ndarray:
    """Sliding-window logits on GPU, then argmax at ``probability_threshold``."""
    logits = predictor.predict_logits_from_preprocessed_data(data)
    logits = shift_background_logit(logits, probability_threshold)
    seg = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits,
        predictor.plans_manager,
        predictor.configuration_manager,
        predictor.label_manager,
        props,
        return_probabilities=False,
    )
    if seg.ndim == 3:
        seg = seg[0]
    return (seg > 0).astype(np.uint8)


def predict_crop_mask_gpu(
    predictor: nnUNetPredictor,
    image: Image.Image,
    probability_threshold: float = 0.5,
) -> np.ndarray:
    """Full crop path: PIL -> preprocess -> GPU infer -> binary mask (H, W)."""
    data, props = preprocess_crop(predictor, image)
    return predict_mask_from_preprocessed(
        predictor, data, props, probability_threshold=probability_threshold
    )


def _gpu_preprocessable(predictor: nnUNetPredictor) -> bool:
    """True if nnU-Net preprocessing for this model is z-score + crop-to-nonzero only.

    That holds for our natural-image 2D plans: per-crop z-score without mask,
    identity transpose, and target spacing 1:1 (no resampling).
    """
    cm, pm = predictor.configuration_manager, predictor.plans_manager
    return (
        all(s == "ZScoreNormalization" for s in cm.normalization_schemes)
        and not any(cm.use_mask_for_norm)
        and list(pm.transpose_forward) == list(range(len(pm.transpose_forward)))
        and list(cm.spacing) == [1.0] * len(cm.spacing)
    )


@torch.inference_mode()
def preprocess_crop_gpu(
    predictor: nnUNetPredictor, image: Image.Image
) -> tuple[torch.Tensor, tuple[int, int, int, int], tuple[int, int]]:
    """GPU version of ``preprocess_crop`` for z-score models (see ``_gpu_preprocessable``).

    Same steps as nnU-Net's DefaultPreprocessor: crop to the bounding box of
    non-zero pixels, then per-channel z-score over that box. Returns the
    (C, 1, h, w) float32 tensor, the crop box (y0, y1, x0, x1) and the full (H, W).
    """
    rgb = torch.from_numpy(np.array(image.convert("RGB"))).to(predictor.device, non_blocking=True)
    full_hw = (rgb.shape[0], rgb.shape[1])
    nonzero = (rgb != 0).any(dim=2)
    rows = torch.nonzero(nonzero.any(dim=1)).flatten()
    cols = torch.nonzero(nonzero.any(dim=0)).flatten()
    if rows.numel() == 0:
        y0, y1, x0, x1 = 0, full_hw[0], 0, full_hw[1]
    else:
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
    data = rgb[y0:y1, x0:x1].permute(2, 0, 1).float()  # (C, h, w)
    mean = data.mean(dim=(1, 2), keepdim=True)
    std = data.std(dim=(1, 2), unbiased=False, keepdim=True).clamp_min(1e-8)
    data = ((data - mean) / std)[:, None]  # (C, 1, h, w)
    return data, (y0, y1, x0, x1), full_hw


@torch.inference_mode()
def predict_crop_masks_batched(
    predictor: nnUNetPredictor,
    images: list[Image.Image],
    batch_size: int,
    probability_threshold: float = 0.5,
) -> list[np.ndarray]:
    """Like ``predict_crop_mask_gpu`` for several crops, but ``batch_size`` patches per forward.

    nnU-Net's sliding window runs one patch per forward pass. This pools the
    sliding-window patches of *all* crops (they differ in size, so the crops
    themselves cannot be stacked) and runs them in batches, then accumulates
    Gaussian-weighted logits per crop exactly as
    ``nnUNetPredictor.predict_sliding_window_return_logits`` does: same padding,
    patch positions, Gaussian, fp16 accumulators, autocast and padding revert.
    Supports a single fold without test-time mirroring (our inference config).
    """
    if len(predictor.list_of_parameters) != 1 or predictor.use_mirroring:
        return [
            predict_crop_mask_gpu(predictor, image, probability_threshold=probability_threshold)
            for image in images
        ]

    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian

    device = predictor.device
    patch_size = tuple(predictor.configuration_manager.patch_size)
    network = predictor.network.to(device).eval()
    heads = predictor.label_manager.num_segmentation_heads
    gaussian = (
        compute_gaussian(patch_size, sigma_scale=1.0 / 8, value_scaling_factor=10, device=device)
        if predictor.use_gaussian
        else 1
    )

    # Pre/post-processing on the GPU when the model's preprocessing is plain
    # z-score + crop-to-nonzero (saves ~0.5 s CPU preprocessing + ~0.2 s CPU argmax
    # per photo); otherwise fall back to nnU-Net's own CPU code.
    on_gpu = _gpu_preprocessable(predictor) and not predictor.label_manager.has_regions

    crops = []  # per crop: padded data, revert slicer, props/box, logits, weights, slicers
    for image in images:
        if on_gpu:
            data, box, full_hw = preprocess_crop_gpu(predictor, image)
            props = {"box": box, "full_hw": full_hw}
        else:
            data, props = preprocess_crop(predictor, image)
        data, revert = pad_nd_image(data, patch_size, "constant", {"value": 0}, True, None)
        slicers = predictor._internal_get_sliding_window_slicers(data.shape[1:])
        crops.append({
            "data": data,
            "revert": revert,
            "props": props,
            "slicers": slicers,
            "logits": torch.zeros((heads, *data.shape[1:]), dtype=torch.half, device=device),
            "weights": torch.zeros(data.shape[1:], dtype=torch.half, device=device),
        })

    jobs = [(i, sl) for i, crop in enumerate(crops) for sl in crop["slicers"]]
    autocast = torch.autocast(device.type, enabled=True) if device.type == "cuda" else _null()
    with autocast:
        for start in range(0, len(jobs), batch_size):
            chunk = jobs[start:start + batch_size]
            batch = torch.stack([crops[i]["data"][sl] for i, sl in chunk])
            if len(chunk) < batch_size:
                # pad the last batch to a fixed shape so a compiled network never recompiles
                pad = batch.new_zeros((batch_size - len(chunk), *batch.shape[1:]))
                batch = torch.cat([batch, pad])
            out = network(batch)[: len(chunk)]
            for (i, sl), pred in zip(chunk, out):
                if predictor.use_gaussian:
                    pred = pred * gaussian
                crops[i]["logits"][sl] += pred
                crops[i]["weights"][sl[1:]] += gaussian

    masks = []
    for crop in crops:
        logits = torch.div(crop["logits"], crop["weights"])
        if torch.any(torch.isinf(logits)):
            raise RuntimeError("inf in predicted logits")
        logits = shift_background_logit(logits, probability_threshold)
        logits = logits[(slice(None), *crop["revert"][1:])]
        if on_gpu:
            # argmax over classes, after the background logit was shifted to the
            # requested probability threshold, then undo crop-to-nonzero
            (y0, y1, x0, x1), (full_h, full_w) = crop["props"]["box"], crop["props"]["full_hw"]
            mask = torch.zeros((full_h, full_w), dtype=torch.uint8, device=device)
            mask[y0:y1, x0:x1] = (logits.argmax(dim=0)[0] > 0).to(torch.uint8)
            masks.append(mask.cpu().numpy())
            continue
        seg = convert_predicted_logits_to_segmentation_with_correct_shape(
            logits.to("cpu"),
            predictor.plans_manager,
            predictor.configuration_manager,
            predictor.label_manager,
            crop["props"],
            return_probabilities=False,
        )
        if seg.ndim == 3:
            seg = seg[0]
        masks.append((seg > 0).astype(np.uint8))
    return masks


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def inference_precrop(
    precrops: list[Image.Image],
    rectangles: list[tuple[int, int, int, int]],
    canvas_size: tuple[int, int],
    predictor: nnUNetPredictor,
    batch_size: int = 1,
    probability_threshold: float = 0.5,
) -> np.ndarray:
    """Infer each bank crop and stitch the masks onto the chip canvas.

    ``batch_size`` > 1 runs the sliding-window patches of all crops together,
    that many per forward pass (see ``predict_crop_masks_batched``).
    """
    width, height = canvas_size
    canvas = np.zeros((height, width), dtype=np.uint8)

    if batch_size > 1:
        pieces = predict_crop_masks_batched(
            predictor, precrops, batch_size, probability_threshold=probability_threshold
        )
    else:
        pieces = [
            predict_crop_mask_gpu(predictor, crop, probability_threshold=probability_threshold)
            for crop in precrops
        ]

    for crop, piece, (xa, ya, xb, yb) in zip(precrops, pieces, rectangles):
        target_h, target_w = yb - ya, xb - xa
        native_w, native_h = crop.size
        if piece.shape != (native_h, native_w):
            piece = cv2.resize(piece, (native_w, native_h), interpolation=cv2.INTER_NEAREST)
        if piece.shape != (target_h, target_w):
            piece = cv2.resize(piece, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        np.maximum(canvas[ya:yb, xa:xb], piece, out=canvas[ya:yb, xa:xb])

    return canvas


def _warn_trainer_fallback(trainer_name: str, exc: BaseException) -> None:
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

    # Older nnU-Net exposed recursive_find_trainer_class_by_name. Current nnU-Net
    # calls recursive_find_python_class and raises if that returns None.
    if hasattr(_pfrd, "recursive_find_trainer_class_by_name"):
        original = _pfrd.recursive_find_trainer_class_by_name
        if getattr(original, "_wirebond_fallback", False):
            return

        def find_trainer_class(trainer_name: str, *args, **kwargs):
            try:
                return original(trainer_name, *args, **kwargs)
            except Exception as exc:
                _warn_trainer_fallback(trainer_name, exc)
                return nnUNetTrainer

        find_trainer_class._wirebond_fallback = True
        _pfrd.recursive_find_trainer_class_by_name = find_trainer_class
        return

    original = _pfrd.recursive_find_python_class
    if getattr(original, "_wirebond_fallback", False):
        return

    def find_python_class(folder, class_name, current_module, *args, **kwargs):
        trainer_lookup = "nnUNetTrainer" in str(current_module)
        try:
            found = original(folder, class_name, current_module, *args, **kwargs)
        except Exception as exc:
            if not trainer_lookup:
                raise
            _warn_trainer_fallback(class_name, exc)
            return nnUNetTrainer
        if found is None and trainer_lookup:
            _warn_trainer_fallback(class_name, RuntimeError("trainer class was not found"))
            return nnUNetTrainer
        return found

    find_python_class._wirebond_fallback = True
    _pfrd.recursive_find_python_class = find_python_class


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

