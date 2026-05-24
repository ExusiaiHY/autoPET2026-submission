#!/usr/bin/env python3
"""
Inference script for auto-segmentation with classification gating.

Supports both single-case and batch inference. Outputs NIfTI predictions
and optionally computes metrics against ground truth.

Usage:
    # Batch inference on validation set
    python scripts/inference_auto_seg.py \
        --checkpoint outputs/checkpoints/auto_seg_cls_v1/best_model.pth \
        --data_dir data/nnunet_raw/Dataset501_AutoPET2026 \
        --output_dir outputs/predictions/auto_seg_cls_v1 \
        --gate_threshold 0.3 \
        --device cuda

    # Evaluate with ground truth (no gating)
    python scripts/inference_auto_seg.py \
        --checkpoint outputs/checkpoints/auto_seg_cls_v1/best_model.pth \
        --data_dir data/nnunet_raw/Dataset501_AutoPET2026 \
        --output_dir outputs/predictions/auto_seg_cls_v1_raw \
        --gate_threshold -1 \
        --eval

    # Single case
    python scripts/inference_auto_seg.py \
        --checkpoint outputs/checkpoints/auto_seg_cls_v1/best_model.pth \
        --ct path/to/ct.nii.gz --pet path/to/pet.nii.gz \
        --output output/pred.nii.gz \
        --gate_threshold 0.3
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import AutoPETDataset
from src.inference.auto_seg_inference import (
    compute_metrics,
    load_nifti_as_tensor,
    preprocess_case,
    save_nifti_from_array,
    sliding_window_inference_with_cls,
)
from src.models.nnunet_auto_seg import NNUnetAutoSegModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-seg inference with classification gating")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--data_dir", default="data/nnunet_raw/Dataset501_AutoPET2026")
    parser.add_argument("--output_dir", default="outputs/predictions/auto_seg_cls")
    parser.add_argument("--gate_threshold", type=float, default=0.3,
                        help="Classification gating threshold (<0 to disable)")
    parser.add_argument("--patch_size", type=int, nargs=3, default=[112, 160, 128])
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_cases", type=int, default=None)
    parser.add_argument("--eval", action="store_true", help="Compute metrics if labels exist")
    parser.add_argument("--save_nifti", action="store_true", default=True, help="Save prediction NIfTIs")
    parser.add_argument("--ct", default=None, help="Single CT file (bypasses data_dir)")
    parser.add_argument("--pet", default=None, help="Single PET file")
    parser.add_argument("--output", default=None, help="Single output file")
    return parser.parse_args()


def load_model(checkpoint_path: str, device: torch.device) -> NNUnetAutoSegModel:
    ckpt = torch.load(checkpoint_path, map_location=str(device), weights_only=False)

    # Determine checkpoint type
    if "model_state_dict" in ckpt:
        # Our own AutoSeg checkpoint
        state_dict = ckpt["model_state_dict"]
        run_config = ckpt.get("run_config", {})
        model = NNUnetAutoSegModel(
            deep_supervision=False,
            dropout=run_config.get("dropout", 0.5),
        ).to(device)
        model.load_state_dict(state_dict)
    else:
        # nnUNet native checkpoint or plain state dict
        model = NNUnetAutoSegModel(deep_supervision=False, dropout=0.5).to(device)
        try:
            model.load_from_nnunet_checkpoint(checkpoint_path)
        except Exception:
            # Fallback: try loading as raw state dict
            model.load_state_dict(ckpt, strict=False)

    model.eval()
    return model


def infer_single_case(
    model: NNUnetAutoSegModel,
    ct_path: str,
    pet_path: str,
    device: torch.device,
    patch_size: Tuple[int, ...],
    overlap: float,
    gate_threshold: float,
    output_path: Optional[str] = None,
    label_path: Optional[str] = None,
) -> dict:
    """Run inference on a single case."""
    ct = load_nifti_as_tensor(ct_path)
    pet = load_nifti_as_tensor(pet_path)
    ct, pet = preprocess_case(ct, pet)

    pred_seg, case_cls_prob = sliding_window_inference_with_cls(
        model, ct, pet, patch_size=patch_size, overlap=overlap, device=device
    )

    # Apply gating
    was_gated = False
    if gate_threshold >= 0:
        pred_seg, was_gated = sliding_window_inference_with_cls.__wrapped__ if False else (  # noqa
            (np.zeros_like(pred_seg), True) if case_cls_prob < gate_threshold else (pred_seg, False)
        )
        if case_cls_prob < gate_threshold:
            pred_seg = np.zeros_like(pred_seg)
            was_gated = True

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        save_nifti_from_array(pred_seg, ct_path, output_path)

    result = {
        "case_id": Path(ct_path).stem.replace("_0000", ""),
        "cls_prob": float(case_cls_prob),
        "was_gated": was_gated,
        "pred_voxels": int(pred_seg.sum()),
    }

    if label_path and label_path.exists():
        gt = load_nifti_as_tensor(label_path).numpy().squeeze()
        metrics = compute_metrics(pred_seg, gt, case_cls_prob, gate_threshold if gate_threshold >= 0 else None)
        result.update(metrics)

    return result


def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    model = load_model(args.checkpoint, device)
    print("Model loaded.")

    # Single-case mode
    if args.ct and args.pet:
        output_path = args.output or "pred.nii.gz"
        result = infer_single_case(
            model, args.ct, args.pet, device,
            tuple(args.patch_size), args.overlap, args.gate_threshold,
            output_path=output_path,
        )
        print(json.dumps(result, indent=2))
        return

    # Batch mode
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = AutoPETDataset(args.data_dir)
    indices = list(range(len(dataset)))
    if args.max_cases:
        indices = indices[:args.max_cases]

    results = []
    for idx in indices:
        info = dataset.get_case_info(idx)
        case_id = info["case_id"]
        ct_path = info["ct"]
        pet_path = info["pet"]
        label_path = info["mask"] if args.eval else None

        out_nii = output_dir / f"{case_id}.nii.gz" if args.save_nifti else None

        ct = load_nifti_as_tensor(ct_path)
        pet = load_nifti_as_tensor(pet_path)
        ct, pet = preprocess_case(ct, pet)

        pred_seg, case_cls_prob = sliding_window_inference_with_cls(
            model, ct, pet, patch_size=tuple(args.patch_size), overlap=args.overlap, device=device
        )

        was_gated = False
        if args.gate_threshold >= 0 and case_cls_prob < args.gate_threshold:
            pred_seg = np.zeros_like(pred_seg)
            was_gated = True

        if out_nii:
            save_nifti_from_array(pred_seg, ct_path, out_nii)

        result = {
            "case_id": case_id,
            "cls_prob": float(case_cls_prob),
            "was_gated": was_gated,
            "pred_voxels": int(pred_seg.sum()),
        }

        if args.eval and label_path.exists():
            gt = load_nifti_as_tensor(label_path).numpy().squeeze()
            metrics = compute_metrics(
                pred_seg, gt, case_cls_prob,
                gate_threshold=args.gate_threshold if args.gate_threshold >= 0 else None
            )
            result.update(metrics)

        results.append(result)

        if (idx + 1) % 10 == 0 or idx == len(indices) - 1:
            print(f"  Processed {idx + 1}/{len(indices)} cases...")

    # Save results CSV
    df = pd.DataFrame(results)
    csv_path = output_dir / "inference_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    if args.eval:
        print("\n=== Summary ===")
        print(f"Cases: {len(df)}")
        print(f"Mean Dice: {df['dice'].mean():.4f}")
        if 'gated_dice' in df.columns:
            print(f"Mean Gated Dice: {df['gated_dice'].mean():.4f}")
        print(f"Empty FP cases: {df['is_fp'].sum()}/{df['is_empty_gt'].sum()}")
        if 'is_gated_fp' in df.columns:
            print(f"Gated Empty FP cases: {df['is_gated_fp'].sum()}/{df['is_empty_gt'].sum()}")
        print(f"Mean cls_prob: {df['cls_prob'].mean():.4f}")


if __name__ == "__main__":
    main()
