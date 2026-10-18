# wirebond-segmentation

Wire-bond segmentation for HRJ Snap2 photos. A green-die crop and a coarse
nnU-Net locate the four wire banks, a second nnU-Net segments each bank, and
the masks are pasted back onto the full photo.

## Run

```bash
uv sync
uv run wirebond-infer snap2.jpg snap2.jpg --mask-overlay --no-annotations
```

Needs a CUDA GPU. Both arguments are the same Snap2 photo: the first is the
image the overlay is drawn on, the second is the photo the die crop is taken
from.

The weights in `model_dir` are the Dataset526 bank segmenter. The four bank
crops come from the region proposal, not from a second network.

Flags: `--no-annotations` skips the JSON, `--min-area N` drops instances smaller
than N pixels, `--config-path DIR` swaps in your own `unet_inference.yaml`.

## Plugin hooks

An in-process host should use the `wirebond.plugin` entry-point group instead of
shelling out, so the weights stay resident across calls:

```python
from importlib.metadata import entry_points

eps = {e.name: e.load() for e in entry_points(group="wirebond.plugin")}

eps["init"]()                       # load weights + warm up, ~9 s
mask = eps["infer"](snap1, snap2)   # ~2 s per pair, call as often as you like
eps["stop"]()                       # hand the GPU back
```

| hook | does |
|---|---|
| `init` | loads the weights and warms the sliding window; call again to reload |
| `infer` | segments one pair, writes the two output files, returns the full-snap mask (`None` if no die was found); initialises itself if `init` was skipped |
| `stop` | releases the weights and empties the CUDA cache; idempotent |
| `plugin` | the underlying class, for hosts that want to manage lifetime themselves |

`stop` takes GPU allocation from 533 MB back to ~0.5 MB. The plugin stays
reusable afterwards — the next `infer` reloads in place — so only stop when you
are done for a while, since reloading costs the full ~9 s.

## Hyperparameters

`src/wirebond/config/unet_inference.yaml`:

| key | shipped | meaning |
|---|---|---|
| `model_dir` | Dataset526 results folder | bank segmenter |
| `checkpoint` | `checkpoint_best.pth` | file inside `fold_0/` |
| `tile_step_size` | `0.5` | sliding-window stride, as a fraction of patch size |
| `use_gaussian` | `true` | Gaussian weighting when blending overlapping tiles |
| `use_mirroring` | `false` | mirror TTA |
| `use_compile` | `false` | `torch.compile` |
| `output_dir` | `outputs/plugin_inference` | resolved against the current directory |

The mask is nnU-Net's argmax, wire probability above 0.5.

## Output

Two files per snap, into `output_dir`:

```
<stem>_mask.png            full-snap binary mask, 0 or 255
<stem>_annotations.json    RLE + boxes
```

Every coordinate is in the **original image frame** — the full snap you passed in,
not the chip crop or the wire-bank region the network saw.

```jsonc
{
  "image": "snap2.jpg",
  "image_size": {"width": 9344, "height": 7000},
  "coordinate_frame": "original_image",
  "bbox_format": "xyxy_max_exclusive",        // slices as mask[y0:y1, x0:x1]
  "rle_format":  "coco_uncompressed_column_major",

  "area": 1261214,                            // total wire pixels
  "bbox_xyxy": [2448, 2198, 6833, 4744],      // tight box over ALL wire pixels
  "segmentation": {"size": [7000, 9344], "counts": [...]},

  "instances": [                              // one per wire, largest area first
    {"id": 37, "bbox_xyxy": [5466, 2209, 5556, 2797], "area": 7477,
     "centroid_xy": [5511.27, 2506.39],
     "segmentation": {"size": [7000, 9344], "counts": [...]}}
  ],
  "num_instances": 244,

  "chip_bbox_xyxy": [2419, 2153, 6865, 4797], // die crop, original frame
  "regions": [
    {"name": "left",  "bbox_xyxy": [2419, 3034, 2801, 3909]},
    {"name": "right", "bbox_xyxy": [6486, 3034, 6865, 3909]},
    {"name": "up",    "bbox_xyxy": [2701, 2153, 6586, 2856]},
    {"name": "down",  "bbox_xyxy": [2701, 4088, 6586, 4771]}
  ]
}
```

One instance per wire (connected component). They partition the mask exactly:
instance areas sum to `area`, and their union is the whole mask.

Boxes are **max-exclusive** xyxy, so `x1 - x0` is the width and the box slices
directly.

`segmentation` is COCO-compatible *uncompressed* RLE: run lengths over a
**column-major** (Fortran-order) flattening, alternating background-first, so a
mask whose first pixel is foreground starts with a `0`. Instance RLEs are
full-image sized, per COCO convention. To decode:

```python
from pycocotools import mask as maskUtils
binary = maskUtils.decode(maskUtils.frPyObjects(rec["segmentation"], 7000, 9344))
```

## Speed

On an L40S, a warmed HRJ Snap2 photo (10272×7784) segments in about 0.85 s once
both networks are loaded. Writing the full-resolution mask and overlay is extra.
A fresh process also pays the weight load, so keep the plugin alive across snaps.
