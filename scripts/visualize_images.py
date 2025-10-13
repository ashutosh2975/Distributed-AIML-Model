import os
import random
import argparse
import pydicom
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

def load_dicom_series(series_path):
    """Load DICOM slices from a series folder and return sorted volume."""
    dicom_files = [os.path.join(series_path, f) for f in os.listdir(series_path) if f.endswith(".dcm")]
    slices = [pydicom.dcmread(f) for f in dicom_files]
    # Sort slices by InstanceNumber
    slices.sort(key=lambda x: int(x.InstanceNumber))
    volume = np.stack([s.pixel_array for s in slices], axis=0)
    return volume

def load_nifti_mask(mask_path):
    """Load NIfTI segmentation mask as numpy array."""
    mask_nii = nib.load(mask_path)
    mask = mask_nii.get_fdata()
    return mask

def visualize_series_with_seg(series_id, series_dir, seg_dir):
    """Visualize a series with aneurysm segmentation overlay."""
    series_path = os.path.join(series_dir, series_id)
    seg_path = os.path.join(seg_dir, f"{series_id}.nii.gz")

    if not os.path.exists(series_path) or not os.path.exists(seg_path):
        print(f"Skipping {series_id} (missing data)")
        return

    # Load data
    volume = load_dicom_series(series_path)
    mask = load_nifti_mask(seg_path)

    # Normalize volume for display
    volume = (volume - np.min(volume)) / (np.max(volume) - np.min(volume))

    output_dir = os.path.join("data/images_visualized", series_id)
    os.makedirs(output_dir, exist_ok=True)

    for i in range(volume.shape[0]):
        img = np.stack([volume[i]]*3, axis=-1)  # make RGB
        red_overlay = np.zeros_like(img)
        red_overlay[..., 0] = mask[i]  # red channel for mask
        overlay = np.clip(img + red_overlay, 0, 1)

        plt.imshow(overlay)
        plt.title(f"Series: {series_id} | Slice {i+1}/{volume.shape[0]}")
        plt.axis('off')
        plt.savefig(os.path.join(output_dir, f"slice_{i+1:03d}.png"), bbox_inches='tight')
        plt.close()

    print(f"[INFO] Saved visualization to {output_dir}")

def main(n):
    base_path = "data/subset_data"
    series_dir = os.path.join(base_path, "series")
    seg_dir = os.path.join(base_path, "segmentations")

    # Get all series with segmentations
    available_series = [f.replace(".nii.gz", "") for f in os.listdir(seg_dir) if f.endswith(".nii.gz")]

    # Pick random n series
    selected_series = random.sample(available_series, min(n, len(available_series)))

    for sid in selected_series:
        visualize_series_with_seg(sid, series_dir, seg_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2, help="Number of series to visualize")
    args = parser.parse_args()

    main(args.n)
