import os
import glob

data_path = "D:/Projects/dai/data/subset_data"
series_path = os.path.join(data_path, "series")
segmentation_path = os.path.join(data_path, "segmentations")

series_name = "1.2.826.0.1.3680043.8.498.12427930128533148989436011949311706348"


patterns = [os.path.join(segmentation_path, f"{series_name}.*"),
                os.path.join(segmentation_path, f"{series_name}*")]


for i in patterns:
    print(i)

if os.path.isdir(os.path.join(segmentation_path, series_name)):
    print(f"\n\nFile exists in segmentation folder")
else:
    print(f"\n\nNo file in segmentation")

if os.path.isdir(os.path.join(series_path, series_name)):
    print(f"\n\nFile exists in series folder")
else:
    print(f"\n\nNo file in series")


candidates = []

for p in patterns:
    print(glob.glob(p))
    candidates += glob.glob(p)

    #keep only .nii/.nii.gz
candidates = [each_candidate for each_candidate in candidates if each_candidate.lower().endswith((".nii", ".nii.gz"))]

for i in candidates:
    print(i)