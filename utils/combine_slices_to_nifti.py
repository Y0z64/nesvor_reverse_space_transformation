#!/usr/bin/env python3
"""Combine individual 2D slices into a single 3D NIfTI volume for visualization."""

import nibabel as nib
import numpy as np
from pathlib import Path
import sys

def combine_slices(input_dir, output_file, pattern="*.nii.gz", sort_key=None, dtype=np.uint8):
    """
    Combine 2D slices into a 3D volume.

    Parameters:
    - input_dir: directory containing slice files
    - output_file: output NIfTI filename
    - pattern: glob pattern for slice files
    - sort_key: function to sort files (default: numeric filename)
    - dtype: output data type
    """
    slice_dir = Path(input_dir)

    if not slice_dir.exists():
        print(f"Error: {input_dir} not found")
        sys.exit(1)

    files = list(slice_dir.glob(pattern))

    if not files:
        print(f"Error: No files matching {pattern} in {input_dir}")
        sys.exit(1)

    # Default sort: numeric from filename
    if sort_key is None:
        sort_key = lambda x: int(x.name.split('.')[0].split('_')[-1])

    files = sorted(files, key=sort_key)

    print(f"Loading {len(files)} slices from {input_dir}...")

    # Find max dimensions
    max_h, max_w = 0, 0
    for f in files:
        img = nib.load(f)
        h, w = img.shape[:2]
        max_h = max(max_h, h)
        max_w = max(max_w, w)

    print(f"Max dimensions: {max_h} x {max_w}")

    # Stack into 3D volume with padding
    volume = np.zeros((max_h, max_w, len(files)), dtype=dtype)

    for i, f in enumerate(files):
        img = nib.load(f)
        data = img.get_fdata()

        # Handle both (h, w, 1) and (h, w) shapes
        if len(data.shape) == 3:
            data = data[:, :, 0]

        h, w = data.shape
        # Center the slice in the padded space
        h_pad = (max_h - h) // 2
        w_pad = (max_w - w) // 2
        volume[h_pad:h_pad+h, w_pad:w_pad+w, i] = data.astype(dtype)

        if (i+1) % 200 == 0:
            print(f"  Processed {i+1}/{len(files)}")

    # Create affine for the combined volume (1mm isotropic)
    affine = np.eye(4)
    affine[0, 0] = 1.0
    affine[1, 1] = 1.0
    affine[2, 2] = 1.0

    # Save
    output_img = nib.Nifti1Image(volume, affine)
    nib.save(output_img, output_file)

    print(f"\n✓ Saved to {output_file}")
    print(f"  Shape: {volume.shape}")
    print(f"  Non-zero voxels: {np.sum(volume > 0):,}")

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Combine 2D slices into 3D NIfTI volume')
    parser.add_argument('input_dir', help='Input directory with slices')
    parser.add_argument('output_file', help='Output NIfTI filename')
    parser.add_argument('--pattern', default='*.nii.gz', help='Glob pattern for files')
    parser.add_argument('--dtype', default='uint8', help='Output data type (uint8, float32, etc)')

    args = parser.parse_args()

    dtype_map = {'uint8': np.uint8, 'float32': np.float32, 'int16': np.int16}
    dtype = dtype_map.get(args.dtype, np.uint8)

    combine_slices(args.input_dir, args.output_file, pattern=args.pattern, dtype=dtype)
