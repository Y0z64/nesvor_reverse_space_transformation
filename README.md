# Fetal Brain Segmentation → Raw HASTE Space Pipeline

Maps atlas-space brain segmentation all the way back to each original raw HASTE stack,
including both full-FOV brain-extracted stacks and spatially cropped stacks.

## Overview

```
Atlas segmentation (recon_to31_nuc_deep_agg.nii)
        ↓  FSL flirt inverse transform
Native reconstruction space (segmentation_native.nii.gz)
        ↓  resample_to_raw_space.py
Simulated slice space (segmentation_raw_slices/seg_raw_NNNN.nii.gz)
        ↓  map_to_stacks.py
best_images_crop stack space (stack_space/stack_XX_segmentation.nii.gz)
        ↓  resample_to_rawhaste.py  [CROP stacks only]
Raw HASTE space (stack_space/stack_XX_seg_rawhaste.nii.gz)
```

---

## Prerequisites — NeSVoR reconstruction must be run with `--extract-slice-transforms`

This entire pipeline depends on two outputs that NeSVoR only produces when the
reconstruction is launched with the `--extract-slice-transforms` flag via the
`fetal_segmentation_pipeline` CLI:

```bash
python3 /neuro/labs/grantlab/research/MRI_processing/tools/seg_pipeline/cli.py --from_recon --extract-slice-transforms -i /path/to/subject/
```

This will generate the `simulated_slices` folder and the `provenance.json` file necesary for the stack transformations.

### What this flag does to NeSVoR

It adds three extra arguments to the `nesvor reconstruct` command:

```
--seed 42
--simulated-slices  recon_segmentation/simulated_slices/
--output-provenance recon_segmentation/provenance.json
```

- **`--seed 42`** — fixes the random seed so the reconstruction is reproducible
- **`--simulated-slices`** — after reconstruction NeSVoR re-projects the 3D volume
  back through each input stack's acquisition geometry, producing one NIfTI per input
  slice. Each file carries the exact 4×4 affine that places that 2D slice in world space.
- **`--output-provenance`** — writes a JSON file recording, for every simulated output
  slice, which source stack it came from (`stack_name`, `stack_index`,
  `source_slice_index`) and the optimised rigid 6-DOF transform
  (`transform_axisangle`).

### What it produces

| File | Description |
|------|-------------|
| `simulated_slices/0.nii.gz` … `1477.nii.gz` | 1478 re-simulated 2D slices, each with a spatial affine encoding its exact position in world space |
| `provenance.json` | 1478-entry array mapping each simulated slice index to its source stack + slice + transform |

Without these two outputs Steps 2–4 cannot run. The flag has no effect on the quality
of the 3D reconstruction itself — it only adds the extra outputs.

---

## Step 1 — Atlas → Native space

Inverse-register the atlas-space segmentation back to the native reconstruction space.

```bash
apptainer exec \
  --bind $(pwd):/data \
  /neuro/labs/grantlab/research/Apptainer/fsl:6.0.5.1-cuda9.1.sif \
  flirt -in /data/recon_to31_nuc_deep_agg.nii \
        -ref /data/recon.nii \
        -init /data/alignment_temp/recon_to31_inv.xfm \
        -applyxfm \
        -interp nearestneighbour \
        -out /data/segmentation_native.nii
```

**Key flags:**
- `-init alignment_temp/recon_to31_inv.xfm` — inverse of the native→atlas transform
- `-interp nearestneighbour` — critical: preserves discrete label values
- Output: `segmentation_native.nii.gz`

![atlas seg](recon_to31_nuc_deep_agg_verify.png)

---

## Step 2 — Native → Simulated slice space

**Script:** `resample_to_raw_space.py`

Resamples the 3D native segmentation into each NeSVoR simulated slice's 2D voxel space
using the affine stored in each `simulated_slices/NNN.nii.gz`.

```bash
.venv/bin/python3 resample_to_raw_space.py
```

**Inputs:**
- `segmentation_native.nii.gz`
- `recon.nii` — affine reference (fixes small FSL flirt origin offset)
- `simulated_slices/` — 1478 NeSVoR output slices with spatial affines

**Output:** `segmentation_raw_slices/seg_raw_NNNN.nii.gz` — 1478 2D label images

---

## Step 3 — Simulated slice space → Stack space

**Script:** `map_to_stacks.py`

Uses `provenance.json` (NeSVoR `--output-provenance`) to reassemble slices into
3D volumes matching each input stack's geometry.

```bash
.venv/bin/python3 map_to_stacks.py
```

**Inputs:**
- `provenance.json` — maps simulated slice index → stack name + source slice index
- `simulated_slices/`
- `segmentation_raw_slices/`
- `best_images_crop/` (set `LOCAL_STACK_DIR` at top of script)

**Output per stack in `stack_space/`:**
- `stack_XX_raw.nii.gz` — symlink to source input stack
- `stack_XX_simulated.nii.gz` — NeSVoR simulated slices in stack geometry
- `stack_XX_segmentation.nii.gz` — segmentation in stack geometry

There are 36 stacks — 18 full-FOV `_brain.nii` (same geometry as raw HASTE, stacks 0–17)
and 18 cropped `_brain_crop.nii.gz` (smaller FOV, stacks 18–35). Only crops need Step 4.

---

## Step 4 — Crop stack space → Raw HASTE space (stacks 18–35 only)

**Script:** `resample_to_rawhaste.py`

Resamples crop-space segmentations into the full 256×256×N raw HASTE geometry.

```bash
.venv/bin/python3 resample_to_rawhaste.py
```

**Inputs:**
- `stack_space/stack_XX_segmentation.nii.gz`
- `raw/stem.nii` — original raw HASTE (target affine + shape)
- `brain/stem_brain.nii` — brain mask for artifact removal

**Output:** `stack_space/stack_XX_seg_rawhaste.nii.gz` — uint8 labels in raw HASTE space

### ⚠️ Known affine bug in pipeline

`auto_crop_image()` in `fetal_segmentation_pipeline/src/helper_functions.py` pads the
image by `[50, 50, 16]` voxels before bbox detection, but updates the NIfTI affine origin
using the **unpadded** affine. The stored crop origin is off by ~60mm in world space.

The script corrects this:
```python
PAD = np.array([50, 50, 16])
corrected_affine = seg_img.affine.copy()
corrected_affine[:3, 3] = seg_img.affine[:3, 3] + seg_img.affine[:3, :3] @ (-PAD)
```

### Brain mask artifact removal

Labels outside the brain mask (`_brain.nii`) are zeroed after resampling, removing
boundary artifacts where the 3D reconstruction extends slightly beyond visible brain.
Removes ~1k–12k voxels per stack.

---

## Output summary

| Stack range | Source type | Use this file |
|---|---|---|
| 00 – 17 | `_brain.nii` (full FOV = raw) | `stack_XX_segmentation.nii.gz` |
| 18 – 35 | `_brain_crop.nii.gz` (cropped) | `stack_XX_seg_rawhaste.nii.gz` |

All label files are uint8. Labels: `[1, 18, 42, 160, 161]` (FeTA tissue classes).

---

## Visualisation

```python
import napari, nibabel as nib, numpy as np

raw = nib.load('raw/00002-CERVIX_T2_HASTE_with_prescan_ON_...2.nii')
seg = nib.load('stack_space/stack_18_seg_rawhaste.nii.gz')

viewer = napari.Viewer()
viewer.add_image(raw.get_fdata(), colormap='gray')
viewer.add_labels(seg.get_fdata().astype(np.uint8))
napari.run()
```

---

## File tree

```
recon_segmentation/
├── recon.nii                          # NeSVoR reconstruction (native space)
├── recon_to31_nuc_deep_agg.nii        # Segmentation (atlas space) — Step 1 input
├── segmentation_native.nii.gz         # Segmentation (native space) — Step 1 output
├── segmentation_raw_slices/           # 1478 2D label images — Step 2 output
├── simulated_slices/                  # NeSVoR simulated slices (with spatial affines)
├── provenance.json                    # NeSVoR provenance: slice→stack mapping
├── stack_space/                       # Steps 3 & 4 outputs
│   ├── stack_XX_raw.nii.gz            # Symlink to source input stack
│   ├── stack_XX_simulated.nii.gz      # Simulated slices in stack geometry
│   ├── stack_XX_segmentation.nii.gz   # Segmentation in crop/brain space
│   └── stack_XX_seg_rawhaste.nii.gz   # Segmentation in raw HASTE space (crops 18–35)
├── resample_to_raw_space.py           # Step 2
├── map_to_stacks.py                   # Step 3
└── resample_to_rawhaste.py            # Step 4
```

---

## Utility scripts

These scripts are not part of the main pipeline but are useful for inspection,
debugging, and visualisation.

### `combine_slices_to_nifti.py`

Stacks all 1478 individual 2D NIfTI slices from a directory into a single 3D volume
for easy inspection in napari or ITK-SNAP. Works on both `simulated_slices/` and
`segmentation_raw_slices/`.

```bash
# Example: combine all segmentation slices into one volume
.venv/bin/python3 combine_slices_to_nifti.py
```

Output: `simulated_slices_combined.nii.gz` / `segmentation_raw_combined.nii.gz`
Useful for quickly checking overall coverage and alignment of all slices at once.

---

### `group_simulated_slices.py`

Groups the 1478 simulated slices by their 2D image shape (dimensions vary across
stacks because crop sizes differ). Reports the slice index ranges per group and
produces one combined NIfTI per group (`group0.nii` … `group18.nii`).

```bash
.venv/bin/python3 group_simulated_slices.py
```

Outputs:
- `group_info.json` — slice indices and shape for each of the 19 shape groups
- `simulated_slices/group0.nii` … `group18.nii` — stacked volumes per group

Useful for understanding how NeSVoR's slice ordering maps to input stacks,
and for diagnosing shape mismatches before running the resampling pipeline.

---

### `napari_shape_viewer.py`

Opens all shape-group NIfTIs in napari simultaneously, each in a different colour,
to visually inspect which slices belong to which shape group and how they overlap
in space. Loads from `shape_filtering/shape_*.nii.gz`.

```bash
.venv/bin/python3 napari_shape_viewer.py
```

Useful for diagnosing spatial coverage issues and confirming that shape groups
correspond to the expected anatomical views.
