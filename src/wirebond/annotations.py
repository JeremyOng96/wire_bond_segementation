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


def _split_merged_labels(
    labels: np.ndarray,
    stats: np.ndarray,
    count: int,
    merge_factor: float = 1.8,
    min_piece_frac: float = 0.45,
    max_piece_frac: float = 2.0,
) -> tuple[np.ndarray, int, int]:
    """Split components that are several wires fused together.

    Wires converge near the bond pads, and where two or three run close enough the
    mask joins them into one blob -- so they are counted once instead of three.
    On one snap this undercounted by 8 wires out of ~246.

    The neck where two wires touch is thinner than either wire, so it shows up as
    a local minimum in the distance transform; seeding above a fraction of the
    component's own maximum distance therefore lands one seed per wire, and
    watershed grows them back to the original boundary. Several seed fractions are
    tried and the one whose pieces most look like single wires is kept, judged
    against the median component area.

    Pieces below ``min_piece_frac`` of the median are slivers, not wires -- an
    over-split rather than a real separation -- and are absorbed into whichever
    neighbour they share the most boundary with.

    Returns (labels, new_count, merges_split). Pixel membership is unchanged;
    only the labelling is.
    """
    import cv2
    from skimage.segmentation import watershed

    real = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 300]
    if len(real) < 3:
        return labels, count, 0
    median_area = float(np.median([stats[i, cv2.CC_STAT_AREA] for i in real]))

    out = labels.copy()
    next_label = count
    merges = 0

    for i in real:
        if stats[i, cv2.CC_STAT_AREA] < merge_factor * median_area:
            continue
        x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                      stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        window = labels[y:y + h, x:x + w]
        comp = window == i
        dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)

        best_score, best_ws = -1.0, None
        for frac in np.arange(0.30, 0.85, 0.05):
            seeds = (dist > frac * dist.max()).astype(np.uint8)
            n_seeds, markers = cv2.connectedComponents(seeds)
            if n_seeds - 1 < 2:
                continue
            ws = watershed(-dist, markers, mask=comp)
            sizes = np.array([int((ws == k).sum()) for k in range(1, ws.max() + 1)])
            sizes = sizes[sizes > 0]
            plausible = int(((sizes > min_piece_frac * median_area)
                             & (sizes < max_piece_frac * median_area)).sum())
            score = plausible - 0.5 * abs(len(sizes) - plausible)
            if score > best_score:
                best_score, best_ws = score, ws
        if best_ws is None:
            continue

        ws = _absorb_slivers(best_ws, min_piece_frac * median_area)
        pieces = [k for k in range(1, ws.max() + 1) if (ws == k).any()]
        if len(pieces) < 2:
            continue

        # first piece keeps the original id; the rest become new labels
        for j, k in enumerate(pieces):
            target = i if j == 0 else next_label
            if j:
                next_label += 1
            out[y:y + h, x:x + w][ws == k] = target
        merges += 1

    return out, next_label, merges


def _absorb_slivers(ws: np.ndarray, min_area: float) -> np.ndarray:
    """Merge pieces smaller than ``min_area`` into their largest-contact neighbour.

    An over-split leaves a fragment that is not a wire (one appeared at 801 px
    against a ~4900 px wire). Absorbing it is safer than dropping it: the pixels
    belong to some wire, just not to a new one.
    """
    import cv2

    ws = ws.copy()
    while True:
        sizes = {k: int((ws == k).sum()) for k in range(1, ws.max() + 1)}
        sizes = {k: v for k, v in sizes.items() if v > 0}
        if len(sizes) < 2:
            return ws
        small = [k for k, v in sizes.items() if v < min_area]
        if not small:
            return ws
        k = min(small, key=lambda z: sizes[z])
        piece = ws == k
        grown = cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ring = grown & ~piece & (ws > 0)
        if not ring.any():
            ws[piece] = 0          # isolated sliver: drop it back to background
            continue
        neighbours, counts = np.unique(ws[ring], return_counts=True)
        ws[piece] = int(neighbours[np.argmax(counts)])


def instance_annotations(
    mask: np.ndarray,
    min_area: int = 0,
    connectivity: int = 8,
    with_rle: bool = True,
    split_merged: bool = False,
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
    if split_merged:
        labels, count, merges = _split_merged_labels(labels, stats, count)
        if merges:
            # stats/centroids are stale once labels change; recompute from the
            # relabelled image rather than trusting the originals
            stats = np.zeros((count, 5), dtype=np.int32)
            centroids = np.zeros((count, 2), dtype=np.float64)
            for k in range(1, count):
                ys, xs = np.nonzero(labels == k)
                if xs.size == 0:
                    continue
                stats[k] = (xs.min(), ys.min(), xs.max() - xs.min() + 1,
                            ys.max() - ys.min() + 1, xs.size)
                centroids[k] = (xs.mean(), ys.mean())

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
    split_merged: bool = False,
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
            split_merged=split_merged,
        )
        record["split_merged"] = bool(split_merged)
        record["num_instances"] = len(record["instances"])
    return record
