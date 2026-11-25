# wirebond-segmentation

Segment the bond wires on an HRJ Snap photo.

The package finds the green die, locates the bright emitter in the middle, and cuts out the four wire banks around it (left, right, up, down). An nnU-Net segments each bank. The four masks are pasted back onto the original photo, and each connected component becomes one wire.

## Install

Python 3.10, 3.11, or 3.12. [uv](https://docs.astral.sh/uv/) installs the dependencies, including a CUDA 11.8 build of PyTorch.

```bash
cd wire_bond_segementation
uv sync
```

## Point it at the weights

Osram and the default config each read one nnU-Net results folder. That folder must contain `plans.json`, `dataset.json`, and `fold_0/<checkpoint>`.

Sandisk reads two folders. The large dies (crop 1 and crop 2, the right-edge strips) use `model_dir` and `checkpoint`. The small dies (crop 3 and crop 4, the controller rings) use `small_model_dir` and `small_checkpoint`. Both folders have the same layout. The shipped Sandisk weights are:

| Die | Config keys | Checkpoint |
|---|---|---|
| Large | `model_dir`, `checkpoint` | `large-die-checkpoint/checkpoint_best.pth` |
| Small | `small_model_dir`, `small_checkpoint` | `small-die-checkpoint/checkpoint_best.pth` |

The paths in `src/wirebond/config/` are specific to the machine the models were trained on. `WIREBOND_MODEL_DIR` overrides `model_dir` only. The small-die folder stays the one in the yaml.

## Segment a photo

Pass an image using the provided example. Each config names its own proposal and weights. Point `model_dir` at a different results folder to change the segmenter. Sandisk also has `small_model_dir` for the controller rings. There is no mask post-process.

`--config-name` is the yaml stem in `src/wirebond/config`. Osram uses the die-and-emitter proposal; Sandisk uses the right-edge crops.

```bash
uv run wirebond-infer P_R1C2_Snap2.jpg --config-name osram_inference --mask-overlay
uv run wirebond-infer "ACTUAL RUN4_1_R1C1_FAIL_Snap1.jpg" --config-name sandisk_inference --mask-overlay --no-profiler
```

Useful flags:

| Flag | Default | What it does |
|---|---|---|
| `--mask-overlay` | off | Also write a JPEG with wires tinted red |
| `--no-annotations` | annotations on | Skip the JSON file |
| `--min-area N` | `0` | Drop wires smaller than N pixels |
| `--config-path DIR` | the config directory shipped in the package | Directory that contains the yaml files |
| `--config-name NAME` | `unet_inference` | Which yaml to load: `unet_inference`, `osram_inference`, or `sandisk_inference` |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |
| `--no-profiler` | profiler on | Skip the PyTorch trace. The trace slows the run down. |

Files land under the `output_dir` in the chosen yaml (`outputs/plugin_inference/`, `outputs/osram_inference/`, or `outputs/sandisk_inference/`), relative to the directory you ran from:

```
outputs/plugin_inference/
  P_R1C2_Snap2_mask.png            full photo, wire pixels 255, background 0
  P_R1C2_Snap2_annotations.json    one record per wire, plus the whole mask
  P_R1C2_Snap2_overlay.jpg         only with --mask-overlay
  regions/                         die crop, threshold masks, and the emitter crop
  trace/P_R1C2_Snap2_profiler_trace.json
```

The command-line tool records a PyTorch profiler trace unless you pass `--no-profiler`. The trace is useful for timing, and it slows the run down. Pass `--no-profiler` for a batch of photos.

On one SanDisk photo with `--no-profiler`, the whole command takes about 16 seconds. About 11 seconds of that is loading both models. With the weights already loaded, finding the banks takes about 0.4 seconds and the networks take about 0.37 seconds when both dies are present (about 0.13 seconds for the large-die strip alone). Writing the mask, overlay, and annotations takes about 0.9 seconds. The two models peak at about 4 GB of GPU memory, which fits an 8 GB card.

If the die or the emitter cannot be found, that photo is skipped and a message is logged.

## Use it from Python

Load the weights once, then call `run` for each photo. `run` returns a `uint8` mask the same size as the photo (`1` = wire, `0` = background), or `None` when the die was not found.

```python
from pathlib import Path
from wirebond.inference import SegmentationPluginInference

plugin = SegmentationPluginInference()
plugin.model_init()  # load weights and warm up; several seconds

mask = plugin.run(
    Path("P_R1C2_Snap2.jpg"),
    mask_overlay=True,       # optional red overlay JPEG
    min_area=50,             # ignore specks smaller than 50 pixels
)
record = plugin.last_annotations  # same content as the JSON file

plugin.model_stop()  # drop the weights and free GPU memory
```

`model_init` is safe to call again; it releases the previous copy first. `run` calls `model_init` itself if you skipped it. `model_stop` does nothing if the weights are already released, and the next `run` loads them again.

`write_annotations=False` still fills `plugin.last_annotations`. It only skips the JSON file on disk.

Pass `config_name` to select the yaml stem, and `config_path` when that file lives in another directory.

```python
plugin = SegmentationPluginInference(config_name="osram_inference")
plugin = SegmentationPluginInference(config_name="sandisk_inference")  # loads both die models
```

## Read the annotations

Every number in the JSON is in the original photo, in pixels. The same coordinates index the mask, the photo, the die crop, and the four bank boxes.

Boxes are `[x0, y0, x1, y1]` with the max exclusive, so a box slices as `mask[y0:y1, x0:x1]` and its width is `x1 - x0`.

```python
import json
from wirebond.annotations import rle_decode

record = json.loads(Path("outputs/plugin_inference/P_R1C2_Snap2_annotations.json").read_text())

# Whole mask, uint8 values 0 and 1, shape (height, width).
mask = rle_decode(record["segmentation"])

wire = record["instances"][0]  # largest wire first
x0, y0, x1, y1 = wire["bbox_xyxy"]
one_wire = rle_decode(wire["segmentation"])
```

The counts are COCO uncompressed RLE: run lengths over the mask flattened in column-major order, starting with a background run. Decode them with `rle_decode` from this package. The same `{"size", "counts"}` dict also works with `pycocotools.mask.frPyObjects` if that library is already installed.

A shortened record from one 10272×7784 Snap2 looks like this:

```jsonc
{
  "image": "P_R1C2_Snap2.jpg",          // the path you passed in
  "image_size": {"width": 10272, "height": 7784},
  "coordinate_frame": "original_image",
  "bbox_format": "xyxy_max_exclusive",
  "rle_format": "coco_uncompressed_column_major",

  "area": 2290980,                       // wire pixels in the whole photo
  "bbox_xyxy": [1240, 1617, 9097, 6212], // tight box around every wire pixel
  "segmentation": {"size": [7784, 10272], "counts": [/* ... */]},

  "num_instances": 244,                  // one connected component per wire
  "instances": [
    {
      "id": 46,                          // component label, not the rank
      "bbox_xyxy": [2552, 1638, 2577, 2713],
      "area": 14459,
      "centroid_xy": [2562.13, 2175.82],
      "segmentation": {"size": [7784, 10272], "counts": [/* ... */]}
    }
  ],

  "chip_bbox_xyxy": [912, 1280, 9412, 6552],  // die crop, original photo
  "regions": [
    {"name": "left",  "bbox_xyxy": [1078, 3057, 1941, 4771]},
    {"name": "right", "bbox_xyxy": [8395, 3057, 9246, 4771]},
    {"name": "up",    "bbox_xyxy": [1647, 1479, 8686, 2849]},
    {"name": "down",  "bbox_xyxy": [1647, 4979, 8686, 6353]}
  ]
}
```

`instances` is sorted largest area first. With `min_area` left at 0, the instance areas add up to `area` and their union is the mask. Each instance RLE is the size of the full photo, which is what COCO expects.

## Configuration

The shipped configs are `unet_inference.yaml`, `osram_inference.yaml`, and `sandisk_inference.yaml`. Pass the stem with `--config-name`, or copy a file and point `--config-path` at its directory.

| Key | Shipped value | Meaning |
|---|---|---|
| `model_dir` | a local results folder | Segmenter. For Sandisk this is the large-die model. `WIREBOND_MODEL_DIR` overrides this and not the small-die folder. |
| `checkpoint` | `checkpoint_best.pth`, Sandisk `checkpoint_final.pth` | File name inside `fold_0/` |
| `small_model_dir` | Sandisk only, Dataset537 | Small-die segmenter. Omit it to run every region with `model_dir`. |
| `small_checkpoint` | Sandisk only, `checkpoint_best.pth` | File name inside that folder's `fold_0/` |
| `small_regions` | Sandisk only, `crop3`, `crop4` | Region names that use the small-die model. Crop 1 and crop 2 stay on the large-die model. |
| `tile_step_size` | `0.5` | Sliding-window stride, as a fraction of the patch |
| `use_gaussian` | `true` | Blend overlapping tiles with a Gaussian |
| `use_mirroring` | `false` | Mirror test-time augmentation. Turning it on is slower. |
| `use_compile` | `false` | `torch.compile` via nnU-Net |
| `save_regions` | `true` | Write the die crop, threshold masks, and emitter crop under `output_dir/regions/` |
| `osram_region_proposal` | `true` in `osram_inference.yaml` | Osram die-and-emitter proposal. Omitted or `false` uses the Sandisk proposal. |
| `output_dir` | `outputs/plugin_inference` | Where masks, JSON, and overlays go. Osram and Sandisk use `outputs/osram_inference` and `outputs/sandisk_inference`. Relative paths use the current directory. |

A pixel is wire when the network's wire probability is above 0.5.
