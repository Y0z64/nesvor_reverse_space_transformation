#!/usr/bin/env python3
"""
Map simulated slices and segmentation back into their original raw stack spaces.

For each of the 36 raw stacks in provenance.json:
  - Creates a volume with the same geometry (shape + affine) as the raw stack
  - Places each simulated slice at its source_slice_index in that volume
  - Does the same for the corresponding segmentation
  - Saves both alongside the raw stack so they can be directly overlaid in napari/ITK-SNAP

Output: stack_space/stack_{NN:02d}_raw.nii.gz
                    stack_{NN:02d}_simulated.nii.gz
                    stack_{NN:02d}_segmentation.nii.gz
"""

import json
import os
import nibabel as nib
import numpy as np
from pathlib import Path

LOCAL_STACK_DIR = Path(os.environ.get(
    'IA_STACK_DIR',
    '/home/yair/Projects/Data/MR-Fetal_Neuro_Indications-23047787-20140428/best_images_crop',
))
SIMULATED_DIR   = Path('simulated_slices')
SEG_DIR         = Path('segmentation_raw_slices')
OUTPUT_DIR      = Path('stack_space')


def resolve_local_path(remote_path: str) -> Path:
    return LOCAL_STACK_DIR / Path(remote_path).name


def axisangle_to_matrix(axisangle):
    """Convert 6-element [rx,ry,rz, tx,ty,tz] axis-angle + translation to 4x4 matrix."""
    rx, ry, rz, tx, ty, tz = axisangle
    angle = np.sqrt(rx**2 + ry**2 + rz**2)
    R = np.eye(3)
    if angle > 1e-8:
        axis = np.array([rx, ry, rz]) / angle
        K = np.array([
            [     0, -axis[2],  axis[1]],
            [ axis[2],      0, -axis[0]],
            [-axis[1],  axis[0],      0]
        ])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3,  3] = [tx, ty, tz]
    return M


def main():
    with open('provenance.json') as f:
        prov = json.load(f)

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Group provenance entries by stack_index
    stacks = {}
    for sim_idx, entry in enumerate(prov):
        si = entry['stack_index']
        if si not in stacks:
            stacks[si] = []
        stacks[si].append((sim_idx, entry))

    print(f'Processing {len(stacks)} stacks → {OUTPUT_DIR}/')
    print('=' * 70)

    for stack_idx in sorted(stacks.keys()):
        entries = stacks[stack_idx]
        stack_name = entries[0][1]['stack_name']
        local_path = resolve_local_path(stack_name)

        if not local_path.exists():
            print(f'Stack {stack_idx:02d}: MISSING {local_path.name}')
            continue

        raw_img = nib.load(local_path)
        raw_shape = raw_img.shape   # (H, W, N_slices)
        raw_affine = raw_img.affine
        needs_flip = np.linalg.det(raw_affine) < 0

        H, W = raw_shape[0], raw_shape[1]
        N = raw_shape[2]

        # Output volumes: float32 for simulated, uint8 for segmentation
        sim_vol = np.zeros((H, W, N), dtype=np.float32)
        seg_vol = np.zeros((H, W, N), dtype=np.uint8)
        filled  = np.zeros(N, dtype=bool)

        for sim_idx, entry in entries:
            src_z = entry['source_slice_index']

            if src_z < 0 or src_z >= N:
                print(f'  WARNING: stack {stack_idx} sim {sim_idx} src_z={src_z} out of range [0,{N-1}]')
                continue

            sim_file = SIMULATED_DIR / f'{sim_idx}.nii.gz'
            seg_file = SEG_DIR / f'seg_raw_{sim_idx:04d}.nii.gz'

            if not sim_file.exists() or not seg_file.exists():
                continue

            sim_data = nib.load(sim_file).get_fdata()
            seg_data = nib.load(seg_file).get_fdata()

            s2d = sim_data[:, :, 0] if sim_data.ndim == 3 else sim_data
            g2d = seg_data[:, :, 0] if seg_data.ndim == 3 else seg_data

            if needs_flip:
                s2d = np.flipud(s2d)
                g2d = np.flipud(g2d)

            out_s = np.zeros((H, W), dtype=np.float32)
            out_g = np.zeros((H, W), dtype=np.uint8)
            h2, w2 = s2d.shape[0], s2d.shape[1]
            ph = min(H, h2)
            pw = min(W, w2)
            out_s[:ph, :pw] = s2d[:ph, :pw].astype(np.float32)
            out_g[:ph, :pw] = g2d[:ph, :pw].astype(np.uint8)

            sim_vol[:, :, src_z] = out_s
            seg_vol[:, :, src_z] = out_g
            filled[src_z] = True

        n_filled = filled.sum()
        print(f'Stack {stack_idx:02d}: {n_filled}/{N} slices filled | {local_path.name[:55]}')

        # Save outputs with raw stack affine so they overlay directly
        def save(data, suffix, dtype_class):
            img = nib.Nifti1Image(data, raw_affine, raw_img.header)
            img.set_data_dtype(dtype_class)
            out_path = OUTPUT_DIR / f'stack_{stack_idx:02d}_{suffix}.nii.gz'
            nib.save(img, out_path)

        save(sim_vol,                   'simulated',   np.float32)
        save(seg_vol.astype(np.float32),'segmentation',np.float32)

        # Symlink (copy affine) for the raw stack itself for easy side-by-side loading
        raw_link = OUTPUT_DIR / f'stack_{stack_idx:02d}_raw.nii.gz'
        if not raw_link.exists():
            # Save a copy with same affine so napari opens all three together
            raw_link.symlink_to(local_path.resolve())

    # Write a manifest so each stack_NN_*.nii.gz can be traced back to its raw stack
    # without re-parsing provenance.json. Crop and brain entries pair by raw_stem.
    manifest = []
    for stack_idx in sorted(stacks.keys()):
        stack_name = stacks[stack_idx][0][1]['stack_name']
        name = Path(stack_name).name
        is_crop = '_brain_crop' in name
        raw_stem = name.replace('_brain_crop.nii.gz', '').replace('_brain.nii', '')
        manifest.append({
            'stack_index': stack_idx,
            'kind':        'crop' if is_crop else 'brain',
            'stack_name':  name,
            'raw_stem':    raw_stem,
        })
    with open(OUTPUT_DIR / 'manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)

    print()
    print(f'Done. Files in {OUTPUT_DIR}/:')
    for f in sorted(OUTPUT_DIR.iterdir()):
        size = f.stat().st_size / 1024**2 if not f.is_symlink() else 0
        print(f'  {f.name:55s}  {size:6.1f} MB' if size else f'  {f.name} → symlink')


if __name__ == '__main__':
    main()
