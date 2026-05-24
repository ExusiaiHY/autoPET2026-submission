#!/usr/bin/env python3
"""
Grid-search for the optimal classification gating threshold.

Loads a trained model, runs inference on the validation set, and scans
classification gating thresholds. The scan is streaming: it does not keep
full-volume predictions in memory after each case is evaluated.

Usage:
    python scripts/scan_gate_threshold.py \
        --checkpoint outputs/checkpoints/auto_seg_cls_v1/best_model.pth \
        --data_dir data/nnunet_raw/Dataset501_AutoPET2026 \
        --max_cases 100 \
        --device cuda
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import AutoPETDataset, get_train_val_split
from src.inference.auto_seg_inference import (
    load_nifti_as_tensor,
    preprocess_case,
    sliding_window_inference_with_cls,
)
from src.models.nnunet_auto_seg import NNUnetAutoSegModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan classification gating thresholds")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    parser.add_argument("--data_dir", default="data/nnunet_raw/Dataset501_AutoPET2026")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--max_cases", type=int, default=None)
    parser.add_argument("--patch_size", type=int, nargs=3, default=[112, 160, 128])
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/threshold_scan_results.csv")
    parser.add_argument(
        "--per_case_output",
        default=None,
        help="Optional CSV path for per-case raw prediction and classification stats.",
    )
    parser.add_argument(
        "--progress_every",
        type=int,
        default=10,
        help="Print progress every N validation cases.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[-0.1, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9],
        help="List of thresholds to evaluate. -0.1 means 'no gating' baseline.",
    )
    return parser.parse_args()


def load_model(checkpoint_path: str, device: torch.device) -> NNUnetAutoSegModel:
    ckpt = torch.load(checkpoint_path, map_location=str(device), weights_only=False)

    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        run_config = ckpt.get("run_config", {})
        model = NNUnetAutoSegModel(
            deep_supervision=False,
            dropout=run_config.get("dropout", 0.5),
        ).to(device)
        model.load_state_dict(state_dict)
    else:
        model = NNUnetAutoSegModel(deep_supervision=False, dropout=0.5).to(device)
        try:
            model.load_from_nnunet_checkpoint(checkpoint_path)
        except Exception:
            model.load_state_dict(ckpt, strict=False)

    model.eval()
    return model


def _empty_accumulator(threshold: float) -> dict:
    return {
        "threshold": threshold,
        "n_cases": 0,
        "dice_sum": 0.0,
        "gated_dice_sum": 0.0,
        "empty_cases": 0,
        "empty_fp_cases": 0,
        "gated_empty_fp_cases": 0,
        "nonempty_cases": 0,
        "nonempty_zero_pred": 0,
        "gated_nonempty_zero_pred": 0,
        "cls_correct": 0,
    }


def _update_accumulator(acc: dict, case: dict) -> None:
    """Update threshold metrics from compact per-case stats."""

    threshold = acc["threshold"]
    has_gt = case["has_gt"]
    has_pred = case["has_pred"]
    cls_prob = case["cls_prob"]
    raw_dice = case["dice"]

    if threshold < 0 or cls_prob >= threshold:
        gated_dice = raw_dice
        has_gated_pred = has_pred
    else:
        gated_dice = 0.0 if has_gt else 1.0
        has_gated_pred = False

    acc["n_cases"] += 1
    acc["dice_sum"] += raw_dice
    acc["gated_dice_sum"] += gated_dice

    if has_gt:
        acc["nonempty_cases"] += 1
        if not has_pred:
            acc["nonempty_zero_pred"] += 1
        if not has_gated_pred:
            acc["gated_nonempty_zero_pred"] += 1
    else:
        acc["empty_cases"] += 1
        if has_pred:
            acc["empty_fp_cases"] += 1
        if has_gated_pred:
            acc["gated_empty_fp_cases"] += 1

    if (cls_prob >= 0.5) == has_gt:
        acc["cls_correct"] += 1


def _finalize_accumulator(acc: dict) -> dict:
    n = max(acc["n_cases"], 1)
    empty_cases = max(acc["empty_cases"], 1)
    return {
        "threshold": acc["threshold"],
        "mean_dice": acc["dice_sum"] / n,
        "mean_gated_dice": acc["gated_dice_sum"] / n,
        "empty_cases": acc["empty_cases"],
        "empty_fp_cases": acc["empty_fp_cases"],
        "empty_fp_rate": acc["empty_fp_cases"] / empty_cases,
        "gated_empty_fp_cases": acc["gated_empty_fp_cases"],
        "gated_empty_fp_rate": acc["gated_empty_fp_cases"] / empty_cases,
        "nonempty_cases": acc["nonempty_cases"],
        "nonempty_zero_pred": acc["nonempty_zero_pred"],
        "gated_nonempty_zero_pred": acc["gated_nonempty_zero_pred"],
        "cls_accuracy": acc["cls_correct"] / n,
    }


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    model = load_model(args.checkpoint, device)
    print("Model loaded.")

    # Load dataset and split
    dataset = AutoPETDataset(args.data_dir)
    indices = list(range(len(dataset)))
    if args.max_cases:
        indices = indices[:args.max_cases]

    subset = Subset(dataset, indices)
    _, val_set = get_train_val_split(subset, val_ratio=args.val_ratio, random_seed=args.seed)
    val_indices = [indices[i] for i in val_set.indices]
    print(f"Validation cases: {len(val_indices)}")

    # Stream raw predictions through all thresholds without storing volumes.
    print("\nRunning inference on validation set...")
    from src.utils.metrics import dice_score

    accumulators = {
        float(th): _empty_accumulator(float(th)) for th in args.thresholds
    }
    per_case_rows = []
    for i, idx in enumerate(val_indices):
        info = dataset.get_case_info(idx)
        case_id = info["case_id"]
        ct = load_nifti_as_tensor(info["ct"])
        pet = load_nifti_as_tensor(info["pet"])
        ct, pet = preprocess_case(ct, pet)

        pred_seg, cls_prob = sliding_window_inference_with_cls(
            model, ct, pet, patch_size=tuple(args.patch_size), overlap=args.overlap, device=device
        )
        gt = (load_nifti_as_tensor(info["mask"]).numpy().squeeze() > 0).astype(np.uint8)
        pred_seg = pred_seg.astype(np.uint8)

        has_gt = bool(gt.sum() > 0)
        has_pred = bool(pred_seg.sum() > 0)
        dice = dice_score(pred_seg, gt) if (has_pred or has_gt) else 1.0

        case_row = {
            "case_id": case_id,
            "dataset_index": idx,
            "cls_prob": float(cls_prob),
            "has_gt": has_gt,
            "has_pred": has_pred,
            "gt_voxels": int(gt.sum()),
            "pred_voxels": int(pred_seg.sum()),
            "dice": float(dice),
            "is_empty_gt": not has_gt,
            "is_fp": (not has_gt) and has_pred,
            "is_zero_pred_on_nonempty": has_gt and (not has_pred),
        }
        per_case_rows.append(case_row)

        for acc in accumulators.values():
            _update_accumulator(acc, case_row)

        if (i + 1) % args.progress_every == 0 or i == len(val_indices) - 1:
            print(f"  {i + 1}/{len(val_indices)} done")

    # Scan thresholds
    print(f"\nScanning {len(args.thresholds)} thresholds...")
    rows = [_finalize_accumulator(accumulators[float(th)]) for th in args.thresholds]
    for row in rows:
        print(f"  th={row['threshold']:4.2f}: dice={row['mean_dice']:.4f}, gated_dice={row['mean_gated_dice']:.4f}, "
              f"empty_fp={row['gated_empty_fp_cases']}/{row['empty_cases']}, "
              f"nonempty_zero={row['gated_nonempty_zero_pred']}/{row['nonempty_cases']}")

    df = pd.DataFrame(rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")

    per_case_output = (
        Path(args.per_case_output)
        if args.per_case_output
        else output_path.with_name(output_path.stem + "_per_case.csv")
    )
    per_case_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_case_rows).to_csv(per_case_output, index=False)
    print(f"Per-case results saved to {per_case_output}")

    # Report best by different criteria
    print("\n=== Best Thresholds ===")

    best_gated_dice = df.loc[df["mean_gated_dice"].idxmax()]
    print(f"By Gated Dice:  th={best_gated_dice['threshold']:.2f}, "
          f"dice={best_gated_dice['mean_gated_dice']:.4f}, "
          f"empty_fp={best_gated_dice['gated_empty_fp_cases']}/{best_gated_dice['empty_cases']}")

    # Best with constraint: nonempty_zero_pred <= some tolerance
    tolerated = df[df["gated_nonempty_zero_pred"] <= 5]
    if not tolerated.empty:
        best_balanced = tolerated.loc[tolerated["mean_gated_dice"].idxmax()]
        print(f"Balanced (<=5 nonempty zero): th={best_balanced['threshold']:.2f}, "
              f"dice={best_balanced['mean_gated_dice']:.4f}")

    # Compare to baseline
    baseline = df[df["threshold"] < 0]
    if not baseline.empty:
        b = baseline.iloc[0]
        print(f"\nBaseline (no gating): dice={b['mean_dice']:.4f}, "
              f"empty_fp={b['empty_fp_cases']}/{b['empty_cases']}")


if __name__ == "__main__":
    main()
