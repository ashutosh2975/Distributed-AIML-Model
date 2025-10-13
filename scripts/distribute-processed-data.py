import os
import shutil
import pandas as pd

# === Paths ===
csv_file = 'D:/Projects/dai/data/laptop_node2.csv'  # Path to your CSV file
source_folder = 'D:/Projects/dai/data/subset_data/processed'  # Folder where .npy files are present
target_folder = 'D:/Projects/dai/data/node2_processed'  # Target folder to store selected .npy files

# Make sure target folder exists
os.makedirs(target_folder, exist_ok=True)

# === Step 1: Load SeriesInstanceUIDs from CSV ===
df = pd.read_csv(csv_file)
uids_to_select = df['SeriesInstanceUID'].unique().tolist()

# === Step 2: Loop through UID list and move .npy files ===
for uid in uids_to_select:
    npy_filename = f"{uid}.npy"
    source_path = os.path.join(source_folder, npy_filename)
    target_path = os.path.join(target_folder, npy_filename)

    if os.path.exists(source_path):
        shutil.move(source_path, target_path)
        print(f"Moved: {npy_filename}")
    else:
        print(f"File not found: {npy_filename}")