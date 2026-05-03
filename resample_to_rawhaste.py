#!/usr/bin/env python3
"""
Resample stack_space segmentation from best_images_crop space into actual raw HASTE space.

For CROP stacks (18-35): affine-based NN resampling from crop FOV into full 256x256 raw space.

NOTE: The _brain_crop.nii.gz files have a BUGGY affine — auto_crop_image() in helper_functions.py
pads the image by [50,50,16] voxels before computing the bounding box, but uses the original
(unpadded) affine to compute the crop origin. This shifts the stored origin by [50,50,16] voxels
in the crop/raw coordinate system. We correct it before resampling.

Output: stack_space/stack_{XX:02d}_seg_rawhaste.nii.gz (with raw HASTE affine)
"""

import json
import os
import nibabel as nib
import numpy as np
from pathlib import Path

_DATA_ROOT = '/home/yair/Projects/Data/MR-Fetal_Neuro_Indications-23047787-20140428'
BEST_CROP_DIR = Path(os.environ.get('IA_STACK_DIR', f'{_DATA_ROOT}/best_images_crop'))
RAW_DIR       = Path(os.environ.get('IA_RAW_DIR',   f'{_DATA_ROOT}/raw'))
BRAIN_DIR     = Path(os.environ.get('IA_BRAIN_DIR', f'{_DATA_ROOT}/brain'))
STACK_DIR     = Path('stack_space')



def resample_nn(src_data, src_affine, ref_affine, ref_shape):
    """Nearest-neighbor resample src into ref geometry using world coordinates."""
    src_affine_inv = np.linalg.inv(src_affine)

    i, j, k = np.meshgrid(
        np.arange(ref_shape[0]),
        np.arange(ref_shape[1]),
        np.arange(ref_shape[2]),
        indexing='ij',
    )
    ones = np.ones_like(i)
    ref_vox = np.stack([i.ravel(), j.ravel(), k.ravel(), ones.ravel()], axis=0)  # (4, N)

    world = ref_affine @ ref_vox         # (4, N) — ref voxels → world
    src_vox = src_affine_inv @ world     # (4, N) — world → src voxels

    sx = np.round(src_vox[0]).astype(int)
    sy = np.round(src_vox[1]).astype(int)
    sz = np.round(src_vox[2]).astype(int)

    valid = (
        (sx >= 0) & (sx < src_data.shape[0]) &
        (sy >= 0) & (sy < src_data.shape[1]) &
        (sz >= 0) & (sz < src_data.shape[2])
    )

    output = np.zeros(ref_shape, dtype=src_data.dtype)
    output.ravel()[valid] = src_data[sx[valid], sy[valid], sz[valid]]
    return output


def resolve_raw(stack_name: str) -> Path:
    name = Path(stack_name).name
    stem = name.replace('_brain_crop.nii.gz', '').replace('_brain.nii', '')
    return RAW_DIR / f'{stem}.nii'

def resolve_brain(stack_name: str) -> Path:
    name = Path(stack_name).name
    stem = name.replace('_brain_crop.nii.gz', '').replace('_brain.nii', '')
    return BRAIN_DIR / f'{stem}_brain.nii'

def apply_brain_mask(seg_vol: np.ndarray, brain_img: nib.Nifti1Image) -> tuple[np.ndarray, int]:
    """Zero out segmentation voxels where the brain mask is 0."""
    brain_mask = brain_img.get_fdata() > 0
    n_before = (seg_vol > 0).sum()
    seg_vol[~brain_mask] = 0
    n_removed = n_before - (seg_vol > 0).sum()
    return seg_vol, int(n_removed)


def main():
    with open('provenance.json') as f:
        prov = json.load(f)

    # Deduplicate: one representative entry per stack_index
    stacks = {}
    for entry in prov:
        si = entry['stack_index']
        if si not in stacks:
            stacks[si] = entry['stack_name']

    STACK_DIR.mkdir(exist_ok=True)

    print(f'Processing {len(stacks)} stacks → {STACK_DIR}/')
    print('=' * 70)

    for stack_idx in sorted(stacks.keys()):
        stack_name = stacks[stack_idx]
        raw_path = resolve_raw(stack_name)
        seg_path = STACK_DIR / f'stack_{stack_idx:02d}_segmentation.nii.gz'
        out_path = STACK_DIR / f'stack_{stack_idx:02d}_seg_rawhaste.nii.gz'

        if not seg_path.exists():
            print(f'Stack {stack_idx:02d}: MISSING {seg_path.name}')
            continue

        if not raw_path.exists():
            print(f'Stack {stack_idx:02d}: MISSING raw file {raw_path.name}')
            continue

        is_crop = '_brain_crop' in Path(stack_name).name

        raw_img = nib.load(raw_path)
        seg_img = nib.load(seg_path)

        if not is_crop:
            print(f'Stack {stack_idx:02d}: BRAIN (skip)')
            continue

        # Correct the buggy affine: auto_crop_image() applies a [50,50,16] voxel padding
        # before bbox detection, but the origin was computed using the unpadded affine,
        # shifting the world position by those padding amounts.
        PAD = np.array([50, 50, 16])
        corrected_affine = seg_img.affine.copy()
        corrected_affine[:3, 3] = seg_img.affine[:3, 3] + seg_img.affine[:3, :3] @ (-PAD)

        seg_data = seg_img.get_fdata().astype(np.uint8)
        resampled = resample_nn(seg_data, corrected_affine, raw_img.affine, raw_img.shape)

        # Zero out labels outside the brain mask to remove edge/boundary artifacts
        brain_path = resolve_brain(stack_name)
        if brain_path.exists():
            brain_img = nib.load(brain_path)
            resampled, n_removed = apply_brain_mask(resampled, brain_img)
        else:
            n_removed = -1
            print(f'  WARNING: brain mask not found at {brain_path}')

        out_img = nib.Nifti1Image(resampled, raw_img.affine, raw_img.header)
        out_img.set_data_dtype(np.uint8)
        nib.save(out_img, out_path)

        n_labeled = (resampled > 0).sum()
        print(f'Stack {stack_idx:02d}: CROP→raw     raw={raw_img.shape}  labeled_voxels={n_labeled:7d}  removed={n_removed}  → {out_path.name}')

    print()
    print('Done.')


if __name__ == '__main__':
    main()
