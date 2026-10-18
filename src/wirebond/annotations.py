"""RLE + bbox annotations for a segmentation mask, in ORIGINAL-IMAGE coordinates.

Everything here is expressed in the frame of the image handed to the pipeline --
the full 9344x7000 snap, not the chip crop or the wire-bank region the network
actually saw. ``SegmentationPluginInference.run`` pastes the chip-frame mask onto
a full-snap canvas before annotating, so the coordinates need no further offset.

RLE is COCO-compatible *uncompressed* RLE: counts are run lengths over the mask
flattened in COLUMN-MAJOR (Fortran) order, alternating background-first, so a
mask whose very first pixel is foreground starts with a 0. That is the layout
``pycocotools.mask.frPyObjects`` expects, which is why column-major is worth the
mild surprise -- it makes these annotations loadable by standard COCO tooling
without a conversion step.

Boxes are (x_min, y_min, x_max, y_max) with **max exclusive**, matching the
``chip_bbox`` convention already used in this codebase (it indexes directly as
``mask[y_min:y_max, x_min:x_max]``).
"""

from __future__ import annotations

import numpy as np

__all__ = ["rle_encode", "rle_decode", "bbox_xyxy", "instance_annotations", "annotate"]


def rle_encode(mask: np.ndarray) -> dict:
    """COCO-compatible uncompressed RLE for a binary mask.

    Returns ``{"size": [h, w], "counts": [...]}``; counts alternate
    background/foreground run lengths in column-major order and always begin
    with a background run (0 when the first pixel is foreground).
    """
    binary = np.asarray(mask).astype(bool)
    if binary.ndim != 2:
        raise ValueError(f"expected a 2-D mask, got shape {binary.shape}")
    h, w = binary.shape

    flat = binary.ravel(order="F")
    if flat.size == 0:
        return {"size": [h, w], "counts": []}

    # Run boundaries, then lengths between them.
    changes = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate(([0], changes, [flat.size]))
    counts = np.diff(bounds).astype(np.int64)

    # COCO always starts the alternation on background.
    if flat[0]:
        counts = np.concatenate(([0], counts))
    return {"size": [h, w], "counts": [int(c) for c in counts]}


def rle_decode(rle: dict) -> np.ndarray:
    """Inverse of :func:`rle_encode`; returns a uint8 mask of 0/1."""
    h, w = rle["size"]
    counts = np.asarray(rle["counts"], dtype=np.int64)
    total = int(counts.sum())
    if total != h * w:
        raise ValueError(f"RLE counts sum to {total}, expected {h * w} for {h}x{w}")

    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    # counts alternate background, foreground, background, ...
    for i, run in enumerate(counts):
        if i % 2:
            flat[pos:pos + run] = 1
        pos += int(run)
    return flat.reshape((h, w), order="F")


def _counts_from_flat_runs(starts: np.ndarray, lengths: np.ndarray, total: int) -> list[int]:
    """COCO alternating counts from sorted, disjoint foreground runs.

    ``starts``/``lengths`` index the mask flattened in column-major order.
    Mirrors :func:`rle_encode` exactly: the alternation begins on background (so a
    run at position 0 emits a leading ``0``) and the counts sum to ``total`` with
    no trailing zero.
    """
    counts: list[int] = []
    pos = 0
    for start, length in zip(starts.tolist(), lengths.tolist()):
        counts.append(start - pos)
        counts.append(length)
        pos = start + length
    if pos < total:
        counts.append(total - pos)
    return counts


def _rle_encode_component(
    labels: np.ndarray, label: int, bbox: tuple[int, int, int, int]
) -> dict:
    """Full-image RLE for one connected component, working only inside its bbox.

    Encoding ``labels == label`` over the whole frame costs a 65-megapixel compare
    plus a column-major ravel per instance, which dominates runtime once there are
    a few hundred wires. The component lives entirely inside its bounding box, so
    the runs are found there and then shifted into full-image flat coordinates --
    the emitted RLE is byte-identical to the whole-frame encoding.
    """
    h, w = labels.shape
    x0, y0, x1, y1 = bbox
    sub = labels[y0:y1, x0:x1] == label
    sub_h = y1 - y0

    # Column-major positions inside the sub-array -> (row, col) -> full-image flat.
    sub_flat = np.flatnonzero(sub.ravel(order="F"))
    cols, rows = np.divmod(sub_flat, sub_h)
    flat = (cols + x0) * h + (rows + y0)

    # flat is already sorted ascending (column-major within a column-major crop).
    breaks = np.flatnonzero(np.diff(flat) != 1)
    starts = np.concatenate(([flat[0]], flat[breaks + 1]))
    ends = np.concatenate((flat[breaks], [flat[-1]]))
    return {"size": [h, w], "counts": _counts_from_flat_runs(starts, ends - starts + 1, h * w)}


def bbox_xyxy(mask: np.ndarray) -> list[int] | None:
    """Tight (x_min, y_min, x_max, y_max) box, max EXCLUSIVE. None if mask is empty."""
    binary = np.asarray(mask).astype(bool)
    cols = np.flatnonzero(binary.any(axis=0))
    rows = np.flatnonzero(binary.any(axis=1))
    if cols.size == 0 or rows.size == 0:
        return None
    return [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1]


def instance_annotations(
    mask: np.ndarray,
    min_area: int = 0,
    connectivity: int = 8,
    with_rle: bool = True,
) -> list[dict]:
    """One entry per connected component (i.e. per wire), largest area first.

    Each instance's RLE is full-image sized so it stays COCO-loadable; a thin
    wire costs only a couple of runs per column it crosses, so this is far
    cheaper than the image dimensions suggest. The encoding itself only ever
    touches the instance's bounding box -- see :func:`_rle_encode_component`.
    """
    import cv2  # local: keeps the module importable without OpenCV for pure RLE use

    binary = np.asarray(mask).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=connectivity
    )

    out = []
    for label in range(1, count):  # 0 is background
        x, y, w, h, area = stats[label]
        if area < min_area:
            continue
        entry = {
            "id": int(label),
            "bbox_xyxy": [int(x), int(y), int(x + w), int(y + h)],
            "area": int(area),
            "centroid_xy": [round(float(centroids[label][0]), 2),
                            round(float(centroids[label][1]), 2)],
        }
        if with_rle:
            entry["segmentation"] = _rle_encode_component(
                labels, label, (x, y, x + w, y + h)
            )
        out.append(entry)

    out.sort(key=lambda e: e["area"], reverse=True)
    return out


def annotate(
    mask: np.ndarray,
    image: str | None = None,
    min_area: int = 0,
    instances: bool = True,
    instance_rle: bool = True,
) -> dict:
    """Full annotation record for a full-frame mask, in original-image coordinates.

    The top-level ``segmentation``/``bbox_xyxy`` describe every wire pixel at
    once; ``instances`` splits the same mask into connected components.
    """
    binary = np.asarray(mask).astype(bool)
    h, w = binary.shape
    record = {
        "image": image,
        "image_size": {"width": int(w), "height": int(h)},
        "coordinate_frame": "original_image",
        "bbox_format": "xyxy_max_exclusive",
        "rle_format": "coco_uncompressed_column_major",
        "area": int(binary.sum()),
        "bbox_xyxy": bbox_xyxy(binary),
        "segmentation": rle_encode(binary),
    }
    if instances:
        record["instances"] = instance_annotations(
            binary, min_area=min_area, with_rle=instance_rle,
        )
        record["num_instances"] = len(record["instances"])
    return record
