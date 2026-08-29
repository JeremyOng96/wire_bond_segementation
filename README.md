# wirebond-segmentation

Wire-bond segmentation for chip snaps. A region-proposal stage locates the four
wire banks from a Snap1/Snap2 pair, a 2D U-Net segments each bank, and the masks
are stitched back onto the full snap.

## Run

```bash
uv sync
uv run wirebond-infer asset/0XFT0S_R1C1_Snap1.png asset/0XFT0S_R1C1_Snap2.png
```

Needs a CUDA GPU. `Snap1` is the RGB snap, `Snap2` the green-channel snap; both
must be the same size.

The weights come from `model_dir` in the config, which points at `checkpoint_525/`:

```
checkpoint_525/
├── dataset.json
├── plans.json
└── fold_0/
    └── checkpoint_final.pth
```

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
| `model_dir` | `checkpoint_525/` (absolute) | folder holding the weights |
| `checkpoint` | `checkpoint_final.pth` | file inside `fold_0/` |
| `tall_scale` | `0.75` | prep scale applied to portrait (tall) banks |
| `wide_scale` | `0.90` | prep scale applied to landscape (wide) banks |
| `tile_step_size` | `0.5` | sliding-window stride, as a fraction of patch size |
| `tile_batch_size` | `8` | tiles per forward pass; above 8 measured no faster |
| `use_gaussian` | `true` | Gaussian weighting when blending overlapping tiles |
| `amp` | `fp16` | `fp16`, `bf16`, or null for exact fp32 |
| `prob_threshold` | `0.85` | cut on wire probability instead of argmax; raise to thin the mask, `null` for nnU-Net's `p>0.5` |
| `split_merged` | `false` | watershed-split fused wires; unnecessary at `prob_threshold: 0.85` and costs ~20 s/snap |
| `use_mirroring` | `false` | mirror TTA; ~3x slower for +0.003 dice |
| `use_compile` | `false` | `torch.compile`; -12% per call, +63 s startup |
| `output_dir` | `outputs/plugin_inference` | resolved against the current directory |

Two constraints worth knowing:

**`checkpoint` and the two prep scales must move together.** The scales normalise
wire width to ~10 px in both bank orientations and are a property of the training
set, not a tuning knob. A checkpoint fed the wrong scale degrades badly.

**`amp: fp16` is not bit-reproducible.** Repeat runs on the same input agree to an
IoU of ~0.99995 (a few dozen pixels in 1.2 M). Use `amp: null` if you need exact
repeatability.

### Mask thickness

`prob_threshold` is the knob for how fat the mask reads. nnU-Net's default is an
argmax, i.e. `p > 0.5`, which puts the boundary where the network is merely
undecided. Wire probability falls off across the wire's width, so raising the cut
shaves that boundary inward.

Swept over 7 snaps on a single set of logits, so every row is the same inference:

| cut | pixels | mean width | skeleton | instances |
|---|---|---|---|---|
| 0.50 | 100.0% | 13.8 px | 100.0% | 229 |
| 0.70 | 94.7% | 13.1 px | 99.8% | 234 |
| **0.85** | **89.7%** | **12.5 px** | **99.6%** | **235** |
| 0.95 | 83.0% | 11.7 px | 99.4% | 240 |

Skeleton length is the column that matters: it stays flat while a tenth of the
pixels come off, which is what distinguishes thinning from erosion. (A 5x5
erosion removes 31% of the pixels and destroys 2.3k skeleton pixels -- it eats
wire tips, because it cannot tell an edge from an end.)

Instance count rises with the cut because the merges in a `p>0.5` mask are not
wires in contact -- they are the fat boundary bridging the gap between
neighbours. At 0.85 they come apart on their own and the counts land on the true
244, which is why `split_merged` is off.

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
  "image": "asset/0XFT0S_R1C1_Snap1.png",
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

L40S, 9344x7000 snaps, shipped config, measured over 20 snaps:

| stage | time |
|---|---|
| startup: load weights + warm up | ~18 s, once per process |
| **per snap, mean** | **4.3 s** |
| per snap, median | 3.7 s |
| per snap, range | 3.3 - 9.6 s |
| throughput | 0.23 snaps/s |

The first snap in a process runs ~2.5x the median (cuDNN autotuning on the first
real call, after the synthetic warmup); it amortises immediately.

A single `wirebond-infer` call pays the whole ~18 s startup for one snap, so keep
the process alive across snaps -- see the plugin hooks above.
