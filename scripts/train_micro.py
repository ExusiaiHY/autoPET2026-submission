#!/usr/bin/env python3
"""
Micro-training script for autoPET 2026.

Validates the full pipeline on CPU with a small subset of data:
  data loading → preprocessing → EDT click encoding → 4-ch UNet → Dice+CE loss → backprop → eval

Usage:
    python3 scripts/train_micro.py --epochs 5 --patch_size 64 --max_cases 20
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import AutoPETDataset, get_train_val_split
from src.data.transforms import AutoPETTransform
from src.data.click_encoding import encode_clicks_edt, simulate_clicks
from src.models.unet_interactive import InteractiveSegModel
from src.utils.metrics import dice_score, detection_matching_metric, compute_auc


def find_complete_cases(dataset):
    """Filter dataset to only cases where CT + PET + label all exist."""
    valid = []
    for i in range(len(dataset)):
        info = dataset.get_case_info(i)
        if info["ct"].exists() and info["pet"].exists() and info["mask"].exists():
            valid.append(i)
    return valid


def collate_fn(batch):
    """Custom collate that handles variable-size volumes by returning a list."""
    return batch[0]  # batch_size=1, return single sample


def train_one_epoch(model, dataloader, optimizer, loss_fn, device, epoch, transform):
    model.train()
    total_loss = 0
    n_batches = 0

    for sample in dataloader:
        sample = transform(sample)
        ct = sample["ct"].unsqueeze(0).to(device)      # [1, 1, D, H, W]
        pet = sample["pet"].unsqueeze(0).to(device)
        mask = sample["mask"].unsqueeze(0).to(device)
        patch_shape = ct.shape[2:]

        # --- Step 0: no clicks ---
        zeros = torch.zeros_like(ct)
        logits = model(ct, pet, zeros, zeros)
        target = mask.long()  # [1, 1, D, H, W] — DiceCELoss expects B1H[WD]
        loss_step0 = loss_fn(logits, target)

        # --- Step 1: simulate clicks from Step 0 prediction ---
        with torch.no_grad():
            pred_prob = torch.softmax(logits, dim=1)[:, 1]  # [1, D, H, W]
            pred_np = pred_prob.squeeze().cpu().numpy()
            gt_np = mask.squeeze().cpu().numpy()
            pet_np = sample["pet_raw"].squeeze().numpy() if "pet_raw" in sample else None

        fg_clicks, bg_clicks = simulate_clicks(
            pred_np, gt_np, pet_np, num_fg=3, num_bg=3
        )
        pos_edt, neg_edt = encode_clicks_edt(fg_clicks, bg_clicks, tuple(patch_shape))
        pos_edt_t = torch.from_numpy(pos_edt).unsqueeze(0).unsqueeze(0).to(device)
        neg_edt_t = torch.from_numpy(neg_edt).unsqueeze(0).unsqueeze(0).to(device)

        logits_step1 = model(ct, pet, pos_edt_t, neg_edt_t)
        loss_step1 = loss_fn(logits_step1, target)

        # Combined loss (equal weight for Step 0 and Step 1)
        loss = 0.5 * loss_step0 + 0.5 * loss_step1

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if n_batches % 5 == 0:
            print(f"  [Epoch {epoch}] batch {n_batches}: loss={loss.item():.4f} "
                  f"(step0={loss_step0.item():.4f}, step1={loss_step1.item():.4f}), "
                  f"clicks: {len(fg_clicks)}fg/{len(bg_clicks)}bg")

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, dataloader, device, transform):
    model.eval()
    dice_scores = []

    for sample in dataloader:
        sample = transform(sample)
        ct = sample["ct"].unsqueeze(0).to(device)
        pet = sample["pet"].unsqueeze(0).to(device)
        mask = sample["mask"].unsqueeze(0).to(device)
        zeros = torch.zeros_like(ct)

        logits = model(ct, pet, zeros, zeros)
        pred = torch.argmax(logits, dim=1).squeeze().cpu().numpy()
        gt = mask.squeeze().cpu().numpy()

        d = dice_score(pred, gt)
        dice_scores.append(d)

    mean_dice = np.mean(dice_scores) if dice_scores else 0.0
    return mean_dice


@torch.no_grad()
def evaluate_interactive(model, dataloader, device, transform, n_steps=3):
    """Evaluate multi-step interactive segmentation."""
    model.eval()
    all_dice_per_step = [[] for _ in range(n_steps + 1)]
    all_dmm_per_step = [[] for _ in range(n_steps + 1)]

    count = 0
    for sample in dataloader:
        sample = transform(sample)
        ct = sample["ct"].unsqueeze(0).to(device)
        pet = sample["pet"].unsqueeze(0).to(device)
        mask = sample["mask"].unsqueeze(0).to(device)
        patch_shape = ct.shape[2:]
        zeros = torch.zeros_like(ct)

        gt_np = mask.squeeze().cpu().numpy()
        pet_np = sample["pet_raw"].squeeze().numpy() if "pet_raw" in sample else None

        accumulated_fg = []
        accumulated_bg = []

        for step in range(n_steps + 1):
            if step == 0:
                pos_edt_t = zeros
                neg_edt_t = zeros
            else:
                pos_edt, neg_edt = encode_clicks_edt(
                    accumulated_fg, accumulated_bg, tuple(patch_shape)
                )
                pos_edt_t = torch.from_numpy(pos_edt).unsqueeze(0).unsqueeze(0).to(device)
                neg_edt_t = torch.from_numpy(neg_edt).unsqueeze(0).unsqueeze(0).to(device)

            logits = model(ct, pet, pos_edt_t, neg_edt_t)
            pred_np = torch.argmax(logits, dim=1).squeeze().cpu().numpy()

            d = dice_score(pred_np, gt_np)
            dmm = detection_matching_metric(pred_np, gt_np)
            all_dice_per_step[step].append(d)
            all_dmm_per_step[step].append(dmm)

            # Simulate new clicks for next step
            if step < n_steps:
                fg, bg = simulate_clicks(pred_np, gt_np, pet_np, num_fg=2, num_bg=2)
                accumulated_fg.extend(fg)
                accumulated_bg.extend(bg)

        count += 1
        if count >= 5:  # Evaluate on max 5 samples (slow on CPU)
            break

    # Compute AUC
    mean_dice_per_step = [np.mean(s) if s else 0.0 for s in all_dice_per_step]
    mean_dmm_per_step = [np.mean(s) if s else 0.0 for s in all_dmm_per_step]
    auc_dice = compute_auc(mean_dice_per_step)
    auc_dmm = compute_auc(mean_dmm_per_step)

    return {
        "dice_per_step": mean_dice_per_step,
        "dmm_per_step": mean_dmm_per_step,
        "auc_dice": auc_dice,
        "auc_dmm": auc_dmm,
        "final_score": 0.5 * auc_dice + 0.5 * auc_dmm,
    }


def main():
    parser = argparse.ArgumentParser(description="autoPET micro-training")
    parser.add_argument("--data_dir", default="data/processed/nnunet", help="nnUNet data directory")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--max_cases", type=int, default=20, help="Max cases to use (speed)")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cpu")
    print(f"Device: {device}")
    print(f"Config: epochs={args.epochs}, patch={args.patch_size}^3, max_cases={args.max_cases}, lr={args.lr}")

    # --- Data ---
    print("\n--- Loading data ---")
    dataset = AutoPETDataset(args.data_dir)
    valid_indices = find_complete_cases(dataset)
    print(f"Total cases in dataset: {len(dataset)}")
    print(f"Complete cases (CT+PET+label): {len(valid_indices)}")

    if len(valid_indices) == 0:
        print("ERROR: No complete cases found. Check data/processed/nnunet/")
        sys.exit(1)

    # Limit cases for speed
    if len(valid_indices) > args.max_cases:
        np.random.seed(42)
        valid_indices = list(np.random.choice(valid_indices, args.max_cases, replace=False))
    print(f"Using {len(valid_indices)} cases")

    subset = Subset(dataset, valid_indices)
    train_set, val_set = get_train_val_split(subset, val_ratio=0.2, random_seed=42)
    print(f"Train: {len(train_set)}, Val: {len(val_set)}")

    transform = AutoPETTransform(
        patch_size=(args.patch_size, args.patch_size, args.patch_size),
        foreground_prob=0.5,
    )

    train_loader = DataLoader(train_set, batch_size=1, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

    # --- Model ---
    print("\n--- Creating model ---")
    model = InteractiveSegModel(
        channels=(32, 64, 128, 256),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params:,}")

    # --- Training setup ---
    from monai.losses import DiceCELoss
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # --- Training loop ---
    print("\n--- Training ---")
    best_dice = 0.0
    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, epoch, transform)
        val_dice = validate(model, val_loader, device, transform)
        elapsed = time.time() - t0

        status = ""
        if val_dice > best_dice:
            best_dice = val_dice
            status = " ★ best"

        print(f"Epoch {epoch}/{args.epochs-1}: train_loss={train_loss:.4f}, "
              f"val_dice={val_dice:.4f}{status} ({elapsed:.1f}s)")

    # --- Interactive evaluation ---
    print("\n--- Interactive evaluation (3-step) ---")
    results = evaluate_interactive(model, val_loader, device, transform, n_steps=3)

    print(f"Dice per step: {['%.4f' % d for d in results['dice_per_step']]}")
    print(f"DMM per step:  {['%.4f' % d for d in results['dmm_per_step']]}")
    print(f"AUC-Dice: {results['auc_dice']:.4f}")
    print(f"AUC-DMM:  {results['auc_dmm']:.4f}")
    print(f"Final Score (0.5*AUC-Dice + 0.5*AUC-DMM): {results['final_score']:.4f}")

    print("\n--- Pipeline validation COMPLETE ---")


if __name__ == "__main__":
    main()
