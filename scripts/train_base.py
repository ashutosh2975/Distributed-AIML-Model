#!/usr/bin/env python3
"""
train_base.py

CPU-only training script for a lightweight 3D U-Net segmentation baseline.
Folder assumptions:
  project/
    data/
      series/           # each series is a folder containing .dcm files
      segmentations/    # nifti masks, names containing the series ID (e.g. <SeriesID>.nii.gz)
    output/
      logs/
      models/
      predictions/
    scripts/
      train_base.py   <- this file

Run:
  python scripts/train_base.py --epochs 12 --target_shape 64 128 128

Notes:
 - Script caches processed volumes to data/processed/<series_id>.npz
 - Works on CPU. If you later get a CUDA machine, change device to "cuda".

How to run:
python train_base.py --epochs 8 --batch_size 1 --target_shape 64 128 128

"""
import os
import sys
import time
import json
import glob
import argparse
import logging
import random
from datetime import datetime

import numpy as np
import pydicom
import nibabel as nib
from scipy.ndimage import zoom

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# -----------------------
# Utilities & Config
# -----------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data/subset_data")
SERIES_DIR = os.path.join(DATA_DIR, "series")
SEG_DIR = os.path.join(DATA_DIR, "segmentations")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

OUTPUT_DIR = os.path.join(ROOT, "output")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

# -----------------------
# Logging Setup
# -----------------------
def setup_logger():
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = os.path.join(LOGS_DIR, f"train_{ts}.log")
    logger = logging.getLogger("train_logger")
    logger.setLevel(logging.DEBUG)
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    # File handler
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    ch.setFormatter(formatter)
    fh.setFormatter(formatter)
    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger, log_path

logger, log_file = setup_logger()

# -----------------------
# I/O helper functions
# -----------------------
def find_mask_for_series(series_id):
    """
    Find a matching nifti file in SEG_DIR for series_id.
    Accepts files where filename contains series_id
    """
    patterns = [os.path.join(SEG_DIR, f"{series_id}.*"),
                os.path.join(SEG_DIR, f"*{series_id}*")]
    candidates = []
    for p in patterns:
        candidates += glob.glob(p)
    # keep only .nii/.nii.gz
    candidates = [c for c in candidates if c.lower().endswith((".nii", ".nii.gz"))]
    if not candidates:
        return None
    # prefer exact prefix match if present
    for c in candidates:
        base = os.path.basename(c)
        if base.startswith(series_id):
            return c
    return candidates[0]

def load_dicom_volume(series_path):
    """
    Read all .dcm files in series_path, sort by InstanceNumber (fallback to filename).
    Return numpy array shape (D, H, W) of pixel_array (dtype=float32).
    """
    files = [os.path.join(series_path, f) for f in os.listdir(series_path) if f.lower().endswith(".dcm")]
    if len(files) == 0:
        return None
    slices = []
    for f in files:
        try:
            ds = pydicom.dcmread(f, force=True)
            slices.append(ds)
        except Exception as e:
            logger.debug(f"Failed to read DICOM {f}: {e}")
    # sort
    try:
        slices.sort(key=lambda s: int(getattr(s, "InstanceNumber", 0)))
    except Exception:
        slices.sort(key=lambda s: s.filename)
    imgs = [s.pixel_array.astype(np.float32) for s in slices]
    vol = np.stack(imgs, axis=0)
    return vol

def load_nifti_mask(mask_path):
    nii = nib.load(mask_path)
    data = nii.get_fdata()
    # Ensure binary (threshold)
    data = (data > 0.5).astype(np.uint8)
    return data

def resample_to_shape(vol, target_shape):
    """
    vol: np.ndarray (D,H,W)
    target_shape: (tD,tH,tW)
    Uses zoom to resample.
    """
    src_shape = vol.shape
    factors = [t / s for t, s in zip(target_shape, src_shape)]
    vol_rs = zoom(vol, factors, order=1)  # linear
    return vol_rs

def normalize_volume(vol):
    # simple min-max per-volume normalization to [0,1]
    v = vol.astype(np.float32)
    mn = np.nanmin(v)
    mx = np.nanmax(v)
    if mx - mn < 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    return (v - mn) / (mx - mn)

def cache_series(series_id, target_shape):
    """
    Load DICOM + mask, resample to target_shape, normalize and save to .npz in PROCESSED_DIR.
    Returns path to .npz or None on failure.
    """
    out_path = os.path.join(PROCESSED_DIR, f"{series_id}.npz")
    if os.path.exists(out_path):
        return out_path

    series_path = os.path.join(SERIES_DIR, series_id)
    if not os.path.isdir(series_path):
        logger.debug(f"Series folder missing: {series_path}")
        return None

    mask_path = find_mask_for_series(series_id)
    if mask_path is None:
        logger.debug(f"No mask for {series_id}")
        return None

    vol = load_dicom_volume(series_path)
    if vol is None:
        logger.debug(f"Failed to load DICOMs for {series_id}")
        return None

    mask = load_nifti_mask(mask_path)

    # Align shapes: if mask is 3D but different orientation, resample mask to volume shape,
    # but since we will resample both to target_shape that's fine.
    vol_rs = resample_to_shape(vol, target_shape)
    mask_rs = resample_to_shape(mask, target_shape)
    mask_rs = (mask_rs > 0.5).astype(np.uint8)

    vol_rs = normalize_volume(vol_rs)

    np.savez_compressed(out_path, image=vol_rs.astype(np.float32), mask=mask_rs.astype(np.uint8))
    logger.debug(f"Cached {series_id} -> {out_path}")
    return out_path

# -----------------------
# Dataset
# -----------------------
class Aneurysm3DDataset(Dataset):
    def __init__(self, series_ids, target_shape=(64,128,128), cache=True, augment=False):
        self.series_ids = series_ids
        self.target_shape = target_shape
        self.cache = cache
        self.augment = augment

    def __len__(self):
        return len(self.series_ids)

    def __getitem__(self, idx):
        sid = self.series_ids[idx]
        cached = os.path.join(PROCESSED_DIR, f"{sid}.npz")
        if not os.path.exists(cached):
            cached = cache_series(sid, self.target_shape)
            if cached is None:
                raise RuntimeError(f"Failed to process series {sid}")

        data = np.load(cached)
        img = data["image"]  # (D,H,W)
        mask = data["mask"]

        # augmentation (simple flips)
        if self.augment:
            if random.random() < 0.5:
                img = img[:, :, ::-1]  # flip width
                mask = mask[:, :, ::-1]
            if random.random() < 0.5:
                img = img[:, ::-1, :]
                mask = mask[:, ::-1, :]

        img = np.expand_dims(img, 0).astype(np.float32)      # (1,D,H,W)
        mask = np.expand_dims(mask, 0).astype(np.float32)    # (1,D,H,W)
        return torch.from_numpy(img), torch.from_numpy(mask), sid

# -----------------------
# Model (lightweight 3D U-Net)
# -----------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.double = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.double(x)

class UNet3D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, f_maps=(16, 32, 64, 128)):
        super().__init__()
        self.encs = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev = in_ch
        for f in f_maps:
            self.encs.append(DoubleConv(prev, f))
            self.pools.append(nn.MaxPool3d(2))
            prev = f
        self.bottleneck = DoubleConv(prev, prev*2)
        # decoder
        rev = list(reversed(f_maps))
        self.upconvs = nn.ModuleList()
        self.decs = nn.ModuleList()
        cur = prev*2
        for f in rev:
            self.upconvs.append(nn.ConvTranspose3d(cur, f, kernel_size=2, stride=2))
            self.decs.append(DoubleConv(cur, f))
            cur = f
        self.final = nn.Conv3d(cur, out_ch, kernel_size=1)

    def forward(self, x):
        enc_feats = []
        out = x
        for enc, pool in zip(self.encs, self.pools):
            out = enc(out)
            enc_feats.append(out)
            out = pool(out)
        out = self.bottleneck(out)
        for up, dec, encf in zip(self.upconvs, self.decs, reversed(enc_feats)):
            out = up(out)
            # pad if necessary
            if out.shape != encf.shape:
                # center-crop encf to out shape
                cd = [ (s - t)//2 for s,t in zip(encf.shape[2:], out.shape[2:]) ]
                encf_crop = encf[:, :, cd[0]:cd[0]+out.shape[2], cd[1]:cd[1]+out.shape[3], cd[2]:cd[2]+out.shape[4]]
                out = torch.cat([out, encf_crop], dim=1)
            else:
                out = torch.cat([out, encf], dim=1)
            out = dec(out)
        out = self.final(out)
        return out

# -----------------------
# Losses & Metrics
# -----------------------
def dice_coefficient(pred, target, eps=1e-6):
    # pred, target: torch tensors (B,1,D,H,W)
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum(dim=(1,2,3,4))
    union = pred.sum(dim=(1,2,3,4)) + target.sum(dim=(1,2,3,4))
    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean().item()

class DiceBceLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
    def forward(self, preds, targets):
        bce_loss = self.bce(preds, targets)
        # dice on logits via sigmoid
        preds_sig = torch.sigmoid(preds)
        inter = (preds_sig * targets).sum(dim=(1,2,3,4))
        union = preds_sig.sum(dim=(1,2,3,4)) + targets.sum(dim=(1,2,3,4))
        dice_loss = 1 - ((2*inter + 1e-6) / (union + 1e-6))
        dice_loss = dice_loss.mean()
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss

# -----------------------
# Training & Eval Loops
# -----------------------
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    running_loss = 0.0
    batches = 0
    for imgs, masks, _ in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()
        preds = model(imgs)
        loss = loss_fn(preds, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        batches += 1
    return running_loss / max(1, batches)

def eval_one_epoch(model, loader, loss_fn, device, save_predictions=False):
    model.eval()
    running_loss = 0.0
    batches = 0
    dices = []
    preds_list = []
    with torch.no_grad():
        for imgs, masks, sids in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            preds = model(imgs)
            loss = loss_fn(preds, masks)
            running_loss += loss.item()
            batches += 1
            dice = dice_coefficient(preds, masks)
            dices.append(dice)
            if save_predictions:
                # convert preds to numpy and save nifti for each element in batch
                probs = torch.sigmoid(preds).cpu().numpy()
                msks = masks.cpu().numpy()
                for i in range(probs.shape[0]):
                    sid = sids[i]
                    out_nii = os.path.join(PRED_DIR, f"{sid}_pred.nii.gz")
                    # probs shape: (1,D,H,W)
                    prob_vol = probs[i,0]
                    # create nifti with identity affine
                    nib.Nifti1Image(prob_vol.astype(np.float32), np.eye(4)).to_filename(out_nii)
            # compute mean dice
    mean_loss = running_loss / max(1, batches)
    mean_dice = float(np.mean(dices)) if len(dices) else 0.0
    return mean_loss, mean_dice

# -----------------------
# Main
# -----------------------
def main(args):
    # gather series IDs that have masks
    series_folders = [d for d in os.listdir(SERIES_DIR) if os.path.isdir(os.path.join(SERIES_DIR, d))]
    logger.info(f"Found {len(series_folders)} series folders in {SERIES_DIR}")
    # filter to ones that have masks
    available = []
    for s in series_folders:
        if find_mask_for_series(s) is not None:
            available.append(s)
    if not available:
        logger.error("No series with matching segmentation masks found. Exiting.")
        return
    logger.info(f"{len(available)} series have segmentations and will be considered.")

    random.seed(args.seed)
    random.shuffle(available)

    # split
    n_total = len(available)
    n_train = int(n_total * (1 - args.val_split))
    train_ids = available[:n_train]
    val_ids = available[n_train:]
    logger.info(f"Train/Val split: {len(train_ids)} / {len(val_ids)}")

    target_shape = tuple(args.target_shape)
    # Pre-cache all train/val
    logger.info("Caching/resampling volumes (this may take some time)...")
    processed = 0
    for sid in train_ids + val_ids:
        p = cache_series(sid, target_shape)
        if p:
            processed += 1
    logger.info(f"Cached {processed} / {len(train_ids + val_ids)} series to {PROCESSED_DIR}")

    # dataset + loader
    train_ds = Aneurysm3DDataset(train_ids, target_shape=target_shape, augment=True)
    val_ds = Aneurysm3DDataset(val_ids, target_shape=target_shape, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    model = UNet3D(in_ch=1, out_ch=1, f_maps=(16,32,64))
    model.to(device)
    logger.info("Model initialized:")
    logger.info(model)

    loss_fn = DiceBceLoss(bce_weight=0.5)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5, verbose=True)

    best_val_dice = -1.0
    metrics = {"train_loss": [], "val_loss": [], "val_dice": []}
    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_dice = eval_one_epoch(model, val_loader, loss_fn, device, save_predictions=False)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        metrics["train_loss"].append(train_loss)
        metrics["val_loss"].append(val_loss)
        metrics["val_dice"].append(val_dice)

        logger.info(f"Epoch {epoch}/{args.epochs} - train_loss: {train_loss:.4f} val_loss: {val_loss:.4f} val_dice: {val_dice:.4f} time: {elapsed:.1f}s")

        # checkpoint
        ckpt_path = os.path.join(MODELS_DIR, f"checkpoint_epoch_{epoch}.pt")
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer": optimizer.state_dict()}, ckpt_path)

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_path = os.path.join(MODELS_DIR, "base_model.pt")
            torch.save(model.state_dict(), best_path)
            logger.info(f"New best model saved with val_dice={val_dice:.4f} -> {best_path}")

        # save metrics json progressively
        metrics_out = os.path.join(LOGS_DIR, f"metrics_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
        with open(metrics_out, "w") as f:
            json.dump(metrics, f, indent=2)

    elapsed_total = time.time() - start_time
    logger.info(f"Training finished in {elapsed_total/60:.2f} minutes. Best val_dice: {best_val_dice:.4f}")

    # final evaluation and save predictions for val set
    logger.info("Running final evaluation on validation set and saving prediction nifti files...")
    final_model = UNet3D(in_ch=1, out_ch=1, f_maps=(16,32,64))
    final_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "base_model.pt")))
    final_model.to(device)
    val_loss, val_dice = eval_one_epoch(final_model, val_loader, loss_fn, device, save_predictions=True)
    logger.info(f"Final eval -> val_loss: {val_loss:.4f} val_dice: {val_dice:.4f}")
    # Save final metrics file
    final_metrics_path = os.path.join(LOGS_DIR, "final_metrics.json")
    with open(final_metrics_path, "w") as f:
        json.dump({"val_loss": val_loss, "val_dice": val_dice, "metrics_history": metrics}, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a CPU-only 3D U-Net baseline for aneurysm segmentation")
    parser.add_argument("--epochs", type=int, default=12, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (keep small for CPU)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--val_split", type=float, default=0.2, help="Fraction for validation")
    parser.add_argument("--target_shape", type=int, nargs=3, default=[64,128,128], help="Target (D,H,W) resample shape")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    start_ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    logger.info(f"Starting training run: {start_ts}")
    logger.info(f"Arguments: {args}")

    main(args)
