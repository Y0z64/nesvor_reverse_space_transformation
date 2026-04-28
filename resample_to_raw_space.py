#!/usr/bin/env python3
"""Resample segmentation from native volume space to raw slice space using NesVOR affines."""

import nibabel as nib
import numpy as np
from pathlib import Path
import sys

def resample_volume_to_slice(vol_data, vol_affine, slice_affine, slice_shape=(256, 256)):
    """
    Resample a 3D volume to 2D slice space using slice affine.

    Parameters:
    - vol_data: 3D segmentation array
    - vol_affine: 4x4 affine of the volume (world to voxel mapping)
    - slice_affine: 4x4 affine (slice to world mapping)
    - slice_shape: output 2D shape

    Returns: 2D numpy array of segmentation labels in slice space
    """
    # Create 2D coordinates for the output slice
    y, x = np.meshgrid(np.arange(slice_shape[0]), np.arange(slice_shape[1]), indexing='ij')
    ones = np.ones_like(x)

    # Flatten for batch processing
    x_flat = x.ravel()
    y_flat = y.ravel()
    z_flat = np.zeros_like(x_flat)  # z=0 for 2D slice

    # NIfTI affine convention: maps [i, j, k, 1] where i=row (first index), j=col (second index)
    # y = row index (i), x = col index (j) — pass as [i, j, k, 1] = [y, x, z, 1]
    slice_coords = np.stack([y_flat, x_flat, z_flat, ones.ravel()], axis=0)  # (4, N)

    # Apply slice affine: slice coords → world coords
    world_coords = slice_affine @ slice_coords  # (4, N)

    # Map world coords through volume affine^-1 to get voxel indices
    vol_affine_inv = np.linalg.inv(vol_affine)
    voxel_coords = vol_affine_inv @ world_coords  # (4, N)

    voxel_x = voxel_coords[0]
    voxel_y = voxel_coords[1]
    voxel_z = voxel_coords[2]

    # Use nearest-neighbor interpolation for categorical labels
    voxel_x_nn = np.round(voxel_x).astype(int)
    voxel_y_nn = np.round(voxel_y).astype(int)
    voxel_z_nn = np.round(voxel_z).astype(int)

    # Bounds check
    valid = (
        (voxel_x_nn >= 0) & (voxel_x_nn < vol_data.shape[0]) &
        (voxel_y_nn >= 0) & (voxel_y_nn < vol_data.shape[1]) &
        (voxel_z_nn >= 0) & (voxel_z_nn < vol_data.shape[2])
    )

    # Create output
    output_flat = np.zeros(len(x_flat), dtype=vol_data.dtype)
    output_flat[valid] = vol_data[voxel_x_nn[valid], voxel_y_nn[valid], voxel_z_nn[valid]]

    return output_flat.reshape(slice_shape)

def main():
    # Load recon.nii as reference (correct alignment target)
    recon_img = nib.load("recon.nii")
    recon_affine = recon_img.affine

    # Load segmentation in native space
    seg_file = Path('segmentation_native.nii.gz')
    if not seg_file.exists():
        print(f"Error: {seg_file} not found")
        sys.exit(1)

    seg_img = nib.load(seg_file)
    seg_data = seg_img.get_fdata().astype(np.uint8)  # Ensure integer labels

    # CRITICAL FIX: Use recon.nii's affine as the correct reference
    # (not segmentation_native's affine, which has a small offset)
    seg_affine = recon_affine

    print(f"Loaded segmentation: shape={seg_data.shape}, dtype={seg_data.dtype}")
    print(f"Using recon.nii affine as reference (fixes alignment offset)")

    # Create output directory
    output_dir = Path('segmentation_raw_slices')
    output_dir.mkdir(exist_ok=True)
    print(f"Output directory: {output_dir}/")

    # Process each slice
    simulated_slices_dir = Path('simulated_slices')
    slice_files = sorted(
        [f for f in simulated_slices_dir.glob('*.nii.gz') if f.name.split('.')[0].isdigit()],
        key=lambda x: int(x.name.split('.')[0])
    )

    print(f"Processing {len(slice_files)} slices...")

    for i, slice_file in enumerate(slice_files):
        if i % 100 == 0:
            print(f"  Slice {i}/{len(slice_files)}", flush=True)

        # Load slice and extract its affine
        slice_img = nib.load(slice_file)
        slice_affine = slice_img.affine

        # Get the actual shape of this slice (varies - some are 256x256, some are smaller)
        slice_shape = slice_img.shape[:2]  # (height, width)

        # Resample segmentation to this slice's space
        seg_2d = resample_volume_to_slice(seg_data, seg_affine, slice_affine, slice_shape)

        # Save as NIfTI
        output_file = output_dir / f"seg_raw_{i:04d}.nii.gz"
        # Create minimal affine for 2D (identity)
        affine_2d = np.eye(4)
        affine_2d[0, 0] = 1.0  # 1mm voxels
        affine_2d[1, 1] = 1.0

        output_img = nib.Nifti1Image(seg_2d[:, :, np.newaxis], affine_2d)
        nib.save(output_img, output_file)

    print(f"✓ Done! Saved {len(slice_files)} segmentation slices to {output_dir}/")

if __name__ == '__main__':
    main()
