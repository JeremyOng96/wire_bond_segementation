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
    labels: np.ndarray,
    label: int,
    bbox: tuple[int, int, int, int],
    frame: tuple[int, int] | None = None,
    offset: tuple[int, int] = (0, 0),
) -> dict:
    """Full-image RLE for one connected component, working only inside its bbox.

    Encoding ``labels == label`` over the whole frame costs a 65-megapixel compare
    plus a column-major ravel per instance, which dominates runtime once there are
    a few hundred wires. The component lives entirely inside its bounding box, so
    the runs are found there and then shifted into full-image flat coordinates --
    the emitted RLE is byte-identical to the whole-frame encoding.
    """
    h, w = frame if frame is not None else labels.shape
    x0, y0, x1, y1 = bbox
    sub = labels[y0:y1, x0:x1] == label
    sub_h = y1 - y0
    ox, oy = offset  # where ``labels`` sits in the full frame

    # Column-major positions inside the sub-array -> (row, col) -> full-image flat.
    sub_flat = np.flatnonzero(sub.ravel(order="F"))
    cols, rows = np.divmod(sub_flat, sub_h)
    flat = (cols + x0 + ox) * h + (rows + y0 + oy)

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



def _merge_rects(
    rects: list[tuple[int, int, int, int]], width: int, height: int
) -> list[tuple[int, int, int, int]]:
    """Disjoint xyxy boxes covering ``rects``, merged wherever pixels could touch.

    Each rect is grown by 1 px first, so two rects whose pixels are 8-connected
    neighbours always end up in the same box and no wire is split between boxes.
    Merging repeats until no two boxes overlap.
    """
    boxes = []
    for x0, y0, x1, y1 in rects:
        x0, y0 = max(int(x0) - 1, 0), max(int(y0) - 1, 0)
        x1, y1 = min(int(x1) + 1, width), min(int(y1) + 1, height)
        if x1 > x0 and y1 > y0:
            boxes.append([x0, y0, x1, y1])
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in boxes]


def _annotate_in_regions(
    binary: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    min_area: int,
    instances: bool,
    instance_rle: bool,
) -> dict:
    """The mask-wide and per-instance fields of :func:`annotate`, computed only
    inside ``boxes`` (disjoint, from :func:`_merge_rects`).

    Output is identical to the full-frame path when every foreground pixel lies
    in a box; :func:`annotate` checks that before calling this.
    """
    import cv2

    h, w = binary.shape
    flats, area = [], 0
    x_min = y_min = None
    x_max = y_max = 0
    found = []  # (first pixel in raster order, entry) for every instance
    for bx0, by0, bx1, by1 in boxes:
        sub = binary[by0:by1, bx0:bx1]
        sub_h = by1 - by0
        nz = np.flatnonzero(sub.ravel(order="F"))
        if nz.size == 0:
            continue
        cols, rows = np.divmod(nz, sub_h)
        flats.append((cols + bx0) * h + (rows + by0))
        area += int(nz.size)
        x_min = int(cols.min()) + bx0 if x_min is None else min(x_min, int(cols.min()) + bx0)
        x_max = max(x_max, int(cols.max()) + bx0 + 1)
        r0, r1 = int(rows.min()) + by0, int(rows.max()) + by0 + 1
        y_min = r0 if y_min is None else min(y_min, r0)
        y_max = max(y_max, r1)

        if not instances:
            continue
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            sub.astype(np.uint8), connectivity=8
        )
        for label in range(1, count):
            x, y, cw, ch, comp_area = stats[label]
            # OpenCV numbers components by the first 2x2 block (in block-raster
            # order, full-frame grid) that contains them. Find that block here.
            block_row = (y + by0) // 2
            r0 = max(block_row * 2 - by0, 0)
            in_rows = (labels[r0:block_row * 2 - by0 + 2, x:x + cw] == label).any(axis=0)
            block_col = (int(np.flatnonzero(in_rows)[0]) + x + bx0) // 2
            entry = {
                "bbox_xyxy": [int(x + bx0), int(y + by0), int(x + cw + bx0), int(y + ch + by0)],
                "area": int(comp_area),
                "centroid_xy": [round(float(centroids[label][0]) + bx0, 2),
                                round(float(centroids[label][1]) + by0, 2)],
            }
            if comp_area >= min_area and instance_rle:
                entry["segmentation"] = _rle_encode_component(
                    labels, label, (x, y, x + cw, y + ch), frame=(h, w), offset=(bx0, by0)
                )
            found.append(((block_row, block_col), entry))

    if flats:
        flat = np.sort(np.concatenate(flats))
        breaks = np.flatnonzero(np.diff(flat) != 1)
        starts = np.concatenate(([flat[0]], flat[breaks + 1]))
        ends = np.concatenate((flat[breaks], [flat[-1]]))
        counts = _counts_from_flat_runs(starts, ends - starts + 1, h * w)
        box = [x_min, y_min, x_max, y_max]
    else:
        counts = [h * w] if h * w else []
        box = None

    out = {"area": area, "bbox_xyxy": box, "segmentation": {"size": [h, w], "counts": counts}}
    if instances:
        # Number in the same order as a full-frame connectedComponents call so
        # ids match.
        found.sort(key=lambda f: f[0])
        inst = []
        for label, (_, entry) in enumerate(found, start=1):
            if entry["area"] < min_area:
                continue
            inst.append({"id": label, **entry})
        inst.sort(key=lambda e: e["area"], reverse=True)
        out["instances"] = inst
    return out


def annotate(
    mask: np.ndarray,
    image: str | None = None,
    min_area: int = 0,
    instances: bool = True,
    instance_rle: bool = True,
    regions: list[tuple[int, int, int, int]] | None = None,
) -> dict:
    """Full annotation record for a full-frame mask, in original-image coordinates.

    The top-level ``segmentation``/``bbox_xyxy`` describe every wire pixel at
    once; ``instances`` splits the same mask into connected components.

    ``regions`` (xyxy boxes, max exclusive) says where the mask can be non-zero,
    e.g. the crops that were segmented. The work is then done only inside them,
    which is much faster on a mostly empty full-size mask. The result is the
    same; if any foreground pixel lies outside the regions, the full frame is
    used instead.
    """
    import cv2

    binary = np.asarray(mask).astype(bool)
    h, w = binary.shape
    if regions:
        boxes = _merge_rects(regions, w, h)
        view = binary.view(np.uint8)
        inside = sum(cv2.countNonZero(view[y0:y1, x0:x1]) for x0, y0, x1, y1 in boxes)
        if inside == cv2.countNonZero(view):
            fast = _annotate_in_regions(binary, boxes, min_area, instances, instance_rle)
            record = {
                "image": image,
                "image_size": {"width": int(w), "height": int(h)},
                "coordinate_frame": "original_image",
                "bbox_format": "xyxy_max_exclusive",
                "rle_format": "coco_uncompressed_column_major",
                "area": fast["area"],
                "bbox_xyxy": fast["bbox_xyxy"],
                "segmentation": fast["segmentation"],
            }
            if instances:
                record["instances"] = fast["instances"]
                record["num_instances"] = len(record["instances"])
            return record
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
