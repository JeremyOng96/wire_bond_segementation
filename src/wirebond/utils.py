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

@torch.inference_mode()
def predict_mask_from_preprocessed(
    predictor: nnUNetPredictor,
    data: torch.Tensor,
    props: dict,
) -> np.ndarray:
    """Sliding-window logits on GPU, then nnU-Net argmax (wire probability > 0.5)."""
    logits = predictor.predict_logits_from_preprocessed_data(data)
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
) -> np.ndarray:
    """Full crop path: PIL -> preprocess -> GPU infer -> binary mask (H, W)."""
    data, props = preprocess_crop(predictor, image)
    return predict_mask_from_preprocessed(predictor, data, props)


def inference_precrop(
    precrops: list[Image.Image],
    rectangles: list[tuple[int, int, int, int]],
    canvas_size: tuple[int, int],
    predictor: nnUNetPredictor,
) -> np.ndarray:
    """Infer each bank crop and stitch the masks onto the chip canvas."""
    width, height = canvas_size
    canvas = np.zeros((height, width), dtype=np.uint8)

    for crop, (xa, ya, xb, yb) in zip(precrops, rectangles):
        piece = predict_crop_mask_gpu(predictor, crop)
        target_h, target_w = yb - ya, xb - xa
        native_w, native_h = crop.size
        if piece.shape != (native_h, native_w):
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

