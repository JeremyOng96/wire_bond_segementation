# wirebond-segmentation

Wire-bond segmentation for chip snaps: a deterministic region proposal stage that
locates the wire banks from a Snap1/Snap2 pair, feeding an nnU-Net v2 2D model.

## Install

```bash
uv sync                 # inference only
uv sync --extra eval    # + scikit-image, for the scoring/sweep scripts
```

Requires a CUDA GPU. `torch` is pinned to the cu118 index in `pyproject.toml`.

## Use

```bash
uv run wirebond-infer SNAP1.bmp SNAP2.bmp
```

The model folder comes from `model_dir` in the config, overridable with
`WIREBOND_MODEL_DIR`. Relative paths resolve against the current directory:

```bash
WIREBOND_MODEL_DIR=/abs/path/to/checkpoint uv run wirebond-infer SNAP1.bmp SNAP2.bmp
```

A default config ships inside the package; point `--config-path` at your own
directory (containing `unet_inference.yaml`) to override it.

`model_dir`/`checkpoint` and the two prep scales must move together — the scales
are a property of the training set, not a tuning knob.

## Output annotations

Each run writes `<stem>_mask.png` and `<stem>_annotations.json`. Every coordinate
in that JSON is in the **original image frame** (the full snap you passed in), not
the chip crop or the wire-bank region the network actually saw.

```jsonc
{
  "image_size": {"width": 9344, "height": 7000},
  "coordinate_frame": "original_image",
  "bbox_format": "xyxy_max_exclusive",       // mask[y0:y1, x0:x1]
  "rle_format":  "coco_uncompressed_column_major",
  "area": 1202339,
  "bbox_xyxy": [2468, 2187, 6850, 4729],     // tight box over ALL wire pixels
  "segmentation": {"size": [7000, 9344], "counts": [...]},
  "instances": [                              // one per wire (connected component)
    {"id": 1, "bbox_xyxy": [3852, 4134, 3867, 4718], "area": 7058,
     "centroid_xy": [3858.46, 4410.83], "segmentation": {"size": [...], "counts": [...]}}
  ],
  "num_instances": 247,
  "chip_bbox_xyxy": [2438, 2147, 6879, 4787], // die crop, original frame
  "regions": [{"name": "left", "bbox_xyxy": [2438, 3021, 2813, 3902]}]
}
```

RLE is COCO-compatible *uncompressed* RLE — run lengths over a **column-major**
(Fortran-order) flattening, alternating background-first. It loads directly with
`pycocotools`, no conversion:

```python
from pycocotools import mask as maskUtils
rle = maskUtils.frPyObjects(rec["segmentation"], *rec["segmentation"]["size"])
binary = maskUtils.decode(rle)
```

Or without that dependency:

```python
from wirebond.annotations import rle_decode, annotate
binary = rle_decode(rec["segmentation"])      # exact round-trip
```

Boxes use **max-exclusive** xyxy, so `x1 - x0` is the width and the box slices
directly. Instance RLEs are full-image sized (COCO convention); a thin wire costs
only a couple of runs per column, so the whole file stays comparable in size to
the mask PNG.

Flags: `--no-annotations` skips the JSON, `--min-area N` drops instances below N
pixels (the whole-mask `segmentation`/`bbox_xyxy` are never filtered).

## Library

```python
from wirebond.inference import SegmentationPluginInference

plugin = SegmentationPluginInference()   # packaged config
plugin.model_init()
mask = plugin.run("SNAP1.bmp", "SNAP2.bmp")   # returns the full-snap mask array
rec = plugin.last_annotations                  # RLE + xyxy, original-image coords
```

`run()` still returns the mask array; annotations come back via
`last_annotations`, or compute them for any full-frame mask yourself:

```python
from wirebond.annotations import annotate, rle_encode, bbox_xyxy
rec = annotate(mask, image="SNAP1.bmp", min_area=20)
```

## Performance

Measured on an L40S, 9344x7000 snaps, `amp: fp16` / `use_mirroring: false`:

| stage | time | notes |
|---|---|---|
| startup (imports + 1.1GB checkpoint + warmup) | ~9s | once per process |
| region proposal | 0.6s | dominated by reading 2x196MB BMP |
| **GPU segmentation (all 4 wire banks)** | **0.6s** | ~0.16s per bank |
| annotate + RLE (246 instances) | 0.4s | |
| **per snap, startup amortised** | **~2s** | ~0.45 snaps/s |

One-shot `wirebond-infer` on a single pair is ~15s wall, because it pays the ~9s
startup and CUDA teardown for one snap. Batch through the library (construct once,
call `run()` per pair) to get the ~2s figure — that is what `run_all_inference.py`
does.

Startup is not worth optimising away; the checkpoint load dominates it. If you
need to cut the per-snap cost further, the BMP read is now co-dominant with the
network, so decoding the snaps once and reusing them beats any inference tuning.

## Evaluation scripts

Repo-root scripts, not part of the wheel; they need the `eval` extra:

- `run_all_inference.py` — batch over every Snap1/Snap2 pair plus TEST
- `sweep_checkpoints.py` — score every checkpoint on the fold-0 val snaps
