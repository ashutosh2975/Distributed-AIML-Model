import pandas as pd
from pathlib import Path

# ==== CONFIGURE THESE PATHS ====
TRAIN_CSV = "./data/train.csv"  # Original train.csv
LOC_CSV = "./data/train_localizers.csv"  # Original train_localizers.csv
SERIES_DIR = Path("./data/subset_data/series")  # Your subset's series folder
SEG_DIR = Path("./data/subset_data/segmentations")  # Your subset's segmentations folder
OUTPUT_TRAIN = "./data/subset_train.csv"
OUTPUT_LOC = "./data/subset_localizers.csv"

# ==== LOAD ORIGINAL CSVs ====
train_df = pd.read_csv(TRAIN_CSV)
loc_df = pd.read_csv(LOC_CSV)

# ==== FIND AVAILABLE SERIES ====
available_series = sorted([p.name for p in SERIES_DIR.iterdir() if p.is_dir()])

# ==== FIND AVAILABLE SEGMENTATIONS ====
available_segs = sorted([p.stem.split(".")[0] for p in SEG_DIR.glob("*")])

# ==== CREATE SUBSET TRAIN CSV ====
subset_train_df = train_df[train_df["SeriesInstanceUID"].isin(available_series)].copy()
subset_train_df["segmentation_present"] = subset_train_df["SeriesInstanceUID"].isin(available_segs)
subset_train_df.to_csv(OUTPUT_TRAIN, index=False)

# ==== CREATE SUBSET LOCALIZERS CSV ====
subset_loc_df = loc_df[loc_df["SeriesInstanceUID"].isin(available_series)].copy()
subset_loc_df.to_csv(OUTPUT_LOC, index=False)

# ==== SUMMARY ====
print(f"✅ Subset CSVs created:")
print(f"- {OUTPUT_TRAIN}: {len(subset_train_df)} series")
print(f"- {OUTPUT_LOC}: {len(subset_loc_df)} localization rows")
print(f"Series with segmentations: {subset_train_df['segmentation_present'].sum()}")
