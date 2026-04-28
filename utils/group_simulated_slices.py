#!/usr/bin/env python3
"""
Group simulated slices by data shape and create combined NIfTI files.

This script:
1. Scans all individual slice files in simulated_slices/ (0.nii.gz - 1477.nii.gz)
2. Groups them by data shape (image dimensions)
3. Reports slice ranges for each group
4. Creates combined NIfTI files (group0.nii, group1.nii, ..., group18.nii)
5. Saves metadata in group_summary.json
"""

import nibabel as nib
import numpy as np
import os
import json
from collections import OrderedDict

def main():
    slices_dir = "simulated_slices"
    output_dir = os.path.join(slices_dir, "shape_filtering")

    print("=" * 80)
    print("SIMULATED SLICES GROUPING ANALYSIS")
    print("=" * 80)
    print()

    # =========================================================================
    # STEP 1: ANALYZE AND GROUP BY SHAPE
    # =========================================================================
    print("STEP 1: Analyzing slice shapes...")
    print("-" * 80)

    shape_groups = OrderedDict()
    slice_shape_map = {}

    # Get all slice files in ascending order
    slice_files = sorted(
        [f for f in os.listdir(slices_dir) if f.endswith('.nii.gz')],
        key=lambda x: int(x.split('.')[0])
    )

    print(f"Found {len(slice_files)} slice files\n")

    # Load each slice and map to shape
    for idx, slice_file in enumerate(slice_files):
        if (idx + 1) % 200 == 0:
            print(f"  Processing slice {idx + 1}/{len(slice_files)}...")

        slice_idx = int(slice_file.split('.')[0])
        filepath = os.path.join(slices_dir, slice_file)

        try:
            img = nib.load(filepath)
            data = img.get_fdata()
            shape = data.shape

            # Store mapping
            slice_shape_map[slice_idx] = (shape, filepath, img)

            # Group by shape
            if shape not in shape_groups:
                shape_groups[shape] = []
            shape_groups[shape].append(slice_idx)
        except Exception as e:
            print(f"  ERROR loading {slice_file}: {e}")

    print(f"\n✓ Completed analysis\n")

    # =========================================================================
    # STEP 2: REPORT GROUPS
    # =========================================================================
    print("STEP 2: Shape groups identified")
    print("-" * 80)

    group_list = []
    for group_num, (shape, slice_indices) in enumerate(shape_groups.items()):
        start_idx = slice_indices[0]
        end_idx = slice_indices[-1]
        count = len(slice_indices)

        print(f"Group {group_num:2d}: Shape {shape}")
        print(f"           Slice range: {start_idx:4d}-{end_idx:4d} ({count:4d} slices)")

        group_list.append({
            'num': group_num,
            'shape': shape,
            'indices': slice_indices,
            'start': start_idx,
            'end': end_idx,
            'count': count
        })

    print(f"\nTotal groups: {len(group_list)}\n")

    # =========================================================================
    # STEP 3: CREATE OUTPUT DIRECTORY
    # =========================================================================
    print("STEP 3: Creating output directory")
    print("-" * 80)

    os.makedirs(output_dir, exist_ok=True)
    print(f"✓ Output directory: {output_dir}\n")

    # =========================================================================
    # STEP 4: CREATE COMBINED NIFTI FILES
    # =========================================================================
    print("STEP 4: Creating combined NIfTI files")
    print("-" * 80)

    for group_info in group_list:
        group_num = group_info['num']
        indices = group_info['indices']
        shape = group_info['shape']

        # Load all slices in this group
        slice_data_list = []
        reference_img = None

        for slice_idx in indices:
            filepath = os.path.join(slices_dir, f"{slice_idx}.nii.gz")
            img = nib.load(filepath)
            data = img.get_fdata()
            slice_data_list.append(data)
            if reference_img is None:
                reference_img = img

        # Stack all slices along the Z dimension
        combined_data = np.concatenate(slice_data_list, axis=2)

        # Create combined image with reference header/affine
        combined_img = nib.Nifti1Image(
            combined_data,
            reference_img.affine,
            reference_img.header
        )

        # Save combined group
        output_file = os.path.join(output_dir, f"group{group_num}.nii")
        nib.save(combined_img, output_file)

        file_size = os.path.getsize(output_file) / (1024**2)  # Size in MB
        print(f"Group {group_num:2d}: {combined_data.shape} ({file_size:7.1f} MB) → group{group_num}.nii")

    print()

    # =========================================================================
    # STEP 5: SAVE METADATA
    # =========================================================================
    print("STEP 5: Saving metadata")
    print("-" * 80)

    # Create summary JSON
    summary = []
    for group_info in group_list:
        summary.append({
            'group': f"group{group_info['num']}.nii",
            'shape': group_info['shape'],
            'slice_range': f"{group_info['start']}-{group_info['end']}",
            'count': group_info['count']
        })

    summary_file = os.path.join(output_dir, 'group_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"✓ Saved: {summary_file}")

    # Create detailed JSON with all slice indices
    detailed = []
    for group_info in group_list:
        detailed.append({
            'group_number': group_info['num'],
            'shape': group_info['shape'],
            'slice_range': f"{group_info['start']}-{group_info['end']}",
            'slice_count': group_info['count'],
            'slice_indices': group_info['indices']
        })

    detailed_file = os.path.join(output_dir, 'group_details.json')
    with open(detailed_file, 'w') as f:
        json.dump(detailed, f, indent=2)

    print(f"✓ Saved: {detailed_file}")
    print()

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total slices processed: {len(slice_files)}")
    print(f"Total groups created: {len(group_list)}")
    print(f"Output location: {output_dir}")
    print()
    print("Files created:")
    print(f"  • group0.nii - group{len(group_list)-1}.nii (combined NIfTI files)")
    print(f"  • group_summary.json (metadata)")
    print(f"  • group_details.json (detailed slice indices)")
    print()
    print("=" * 80)

if __name__ == "__main__":
    main()
