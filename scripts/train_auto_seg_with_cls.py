#!/usr/bin/env python3
"""
Training script for auto-segmentation with lesion classification head.

This model extends the nnUNet backbone (PlainConvUNet) with a case-level
classification branch that learns to predict whether a scan contains lesions.
At inference time the classification probability can gate the segmentation
to suppress false positives on empty cases.

Usage:
    # Train from scratch (small subset, CPU)
    python scripts/train_auto_seg_with_cls.py \
        --data_dir data/nnunet_raw/Dataset501_AutoPET2026 \
        --epochs 10 --batch_size 1 --max_cases 50 --device cpu

    # Fine-tune from pretrained nnUNet checkpoint
    python scripts/train_auto_seg_with_cls.py \
        --data_dir data/nnunet_raw/Dataset501_AutoPET2026 \
        --nnunet_checkpoint outputs/nnunet_results/.../checkpoint_best.pth \
        --epochs 50 --lr 1e-4 --cls_weight 0.5

    # With classification gating threshold tuning
    python scripts/train_auto_seg_with_cls.py \
        --data_dir data/nnunet_raw/Dataset501_AutoPET2026 \
        --nnunet_checkpoint outputs/nnunet_results/.../checkpoint_best.pth \
        --gate_threshold 0.3 --freeze_encoder 5
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import AutoPETDataset, get_train_val_split
from src.data.transforms import AutoPETTransform
from src.models.nnunet_auto_seg import AutoSegLoss, NNUnetAutoSegModel
from src.training.auto_seg_trainer import (
    AutoSegRunConfig,
    AutoSegTrainer,
    collate_as_list,
    find_complete_case_indices,
    limit_case_indices,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train auto-segmentation with lesion classification"
    )

    # Data
    parser.add_argument(
        "--data_dir",
        default="data/nnunet_raw/Dataset501_AutoPET2026",
        help="Path to nnUNet-formatted dataset",
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.2, help="Validation split ratio"
    )
    parser.add_argument(
        "--max_cases", type=int, default=None, help="Limit dataset size for testing"
    )

    # Model
    parser.add_argument(
        "--nnunet_checkpoint",
        default=None,
        help="Path to nnUNet checkpoint_best.pth or checkpoint_final.pth to warm-start",
    )
    parser.add_argument(
        "--gate_threshold",
        type=float,
        default=0.3,
        help="Classification threshold below which segmentation is zeroed out",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.5, help="Dropout in classification head"
    )

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--clip_grad", type=float, default=12.0)
    parser.add_argument(
        "--patch_size", type=int, nargs=3, default=[112, 160, 128]
    )
    parser.add_argument("--foreground_prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of visible CUDA GPUs to use via torch.nn.DataParallel",
    )
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--cls_weight", type=float, default=0.5, help="Weight for classification loss"
    )
    parser.add_argument(
        "--seg_weight", type=float, default=1.0, help="Weight for segmentation loss"
    )
    parser.add_argument(
        "--freeze_encoder",
        type=int,
        default=0,
        help="Freeze encoder for N epochs to warm up classification head",
    )

    # Logging
    parser.add_argument("--exp_name", default="auto_seg_with_cls")
    parser.add_argument("--checkpoint_root", default="outputs/checkpoints")
    parser.add_argument("--patience", type=int, default=20)

    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Args: {args}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    print("\n--- Loading data ---")
    dataset = AutoPETDataset(args.data_dir)
    valid_indices = find_complete_case_indices(dataset)
    print(f"Total cases: {len(dataset)}, complete: {len(valid_indices)}")

    if len(valid_indices) == 0:
        print("ERROR: No complete cases found.")
        sys.exit(1)

    valid_indices = limit_case_indices(valid_indices, args.max_cases, args.seed)
    subset = Subset(dataset, valid_indices)
    train_set, val_set = get_train_val_split(subset, val_ratio=args.val_ratio, random_seed=args.seed)
    # Ensure at least 1 validation sample
    if len(val_set) == 0 and len(train_set) > 0:
        val_set = Subset(subset, [train_set.indices[-1]])
        train_set = Subset(subset, train_set.indices[:-1])
    print(f"Train: {len(train_set)}, Val: {len(val_set)}")

    transform = AutoPETTransform(
        patch_size=tuple(args.patch_size),
        foreground_prob=args.foreground_prob,
    )

    # Monkey-patch transform onto dataset so collate works cleanly
    def _train_getitem(idx):
        sample = dataset[train_set.indices[idx]]
        return transform(sample)

    def _val_getitem(idx):
        sample = dataset[val_set.indices[idx]]
        return transform(sample)

    train_set.__getitem__ = _train_getitem
    val_set.__getitem__ = _val_getitem

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_as_list,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_as_list,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    print("\n--- Creating model ---")
    model = NNUnetAutoSegModel(
        deep_supervision=False,
        dropout=args.dropout,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Load pretrained nnUNet weights if provided
    if args.nnunet_checkpoint:
        ckpt_path = Path(args.nnunet_checkpoint)
        if ckpt_path.exists():
            model.load_from_nnunet_checkpoint(str(ckpt_path), strict=False)
        else:
            print(f"WARNING: checkpoint not found at {ckpt_path}")

    if device.type == "cuda" and args.num_gpus > 1:
        available_gpus = torch.cuda.device_count()
        if available_gpus < args.num_gpus:
            raise RuntimeError(
                f"Requested {args.num_gpus} GPUs but only {available_gpus} are visible. "
                "Set CUDA_VISIBLE_DEVICES before launching if needed."
            )
        device_ids = list(range(args.num_gpus))
        print(f"Using DataParallel on CUDA devices: {device_ids}")
        model = torch.nn.DataParallel(model, device_ids=device_ids)

    model = model.to(device)

    # ------------------------------------------------------------------
    # Optimizer & Loss
    # ------------------------------------------------------------------
    loss_fn = AutoSegLoss(
        seg_loss_weight=args.seg_weight,
        cls_loss_weight=args.cls_weight,
        dice_weight=0.5,
        ce_weight=0.5,
        batch_dice=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # ------------------------------------------------------------------
    # Run config & Trainer
    # ------------------------------------------------------------------
    run_config = AutoSegRunConfig(
        experiment_name=args.exp_name,
        data_dir=args.data_dir,
        device=args.device,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        num_workers=args.num_workers,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        clip_grad=args.clip_grad,
        patch_size=tuple(args.patch_size),
        foreground_prob=args.foreground_prob,
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_cases=args.max_cases,
        checkpoint_root=args.checkpoint_root,
        early_stopping_patience=args.patience,
        nnunet_checkpoint=args.nnunet_checkpoint,
        freeze_encoder_epochs=args.freeze_encoder,
        cls_gate_threshold=args.gate_threshold,
        seg_loss_weight=args.seg_weight,
        cls_loss_weight=args.cls_weight,
    )

    trainer = AutoSegTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        transform=transform,
        run_config=run_config,
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print("\n--- Training ---")
    history = trainer.fit(train_loader, val_loader)

    print("\n--- Training complete ---")
    if history:
        best = max(history, key=lambda x: x["val_dice_gated"])
        print(f"Best val_dice_gated: {best['val_dice_gated']:.4f} @ epoch {best['epoch']}")
        print(f"Best val_dice (raw): {best['val_dice']:.4f}")
        print(f"Best val_auc: {best['val_auc']:.4f}")


if __name__ == "__main__":
    main()
