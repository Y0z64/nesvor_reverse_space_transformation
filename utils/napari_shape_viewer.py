import napari
from pathlib import Path
import numpy as np
import nibabel as nib

viewer = napari.Viewer(title="Shape Filtering Analysis - Same Space")
shape_dir = Path("shape_filtering")
files = list(shape_dir.glob("shape_*.nii.gz"))

colors = ['red', 'green', 'blue', 'yellow', 'cyan', 'magenta',
          'white', 'orange', 'purple', 'pink', 'lime', 'navy', 
          'teal', 'maroon', 'olive', 'coral', 'salmon', 'gold', 'khaki', 'lavender']

# Sort by the starting slice index (extract from filename or load each to check)
def get_start_index(filepath):
    img = nib.load(filepath)
    data = img.get_fdata()
    # Find first non-zero slice index
    for z in range(data.shape[2]):
        if np.any(data[:, :, z] != 0):
            return z
    return float('inf')

files_sorted = sorted(files, key=get_start_index)

print(f"Loading {len(files_sorted)} shape volumes (in sequential order)...\n")

for i, f in enumerate(files_sorted):
    color = colors[i % len(colors)]
    img = nib.load(f)
    data = img.get_fdata()
    
    # Replace zeros with NaN so they're truly transparent
    data_transparent = data.astype(float)
    data_transparent[data == 0] = np.nan
    
    start_idx = get_start_index(f)
    viewer.add_image(
        data_transparent,
        name=f.stem,
        colormap=color,
        opacity=0.8,
        scale=img.header.get_zooms()[:3],
        translate=img.affine[:3, 3]
    )
    print(f"  ✓ {f.name:30s} (starts at slice {start_idx:.0f})")

print(f"\nOpened in napari - toggle layers to explore")
napari.run()
