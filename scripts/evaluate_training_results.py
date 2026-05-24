#!/usr/bin/env python3
"""Evaluate autoPET auto-segmentation training results and failure modes.

This script complements training-time random-patch validation with:
1) log parsing and curve summary,
2) deterministic validation patch evaluation on the original validation split,
3) optional full-volume sliding-window inference for the worst validation cases,
4) PNG overlays for visual failure inspection.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import AutoPETDataset, get_train_val_split  # noqa: E402
from src.inference.auto_seg_inference import sliding_window_inference_with_cls  # noqa: E402
from src.models.nnunet_auto_seg import NNUnetAutoSegModel  # noqa: E402
from src.utils.metrics import dice_score, detection_matching_metric  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained autoPET model failures")
    parser.add_argument("--data_dir", default="data/nnunet_raw/Dataset501_AutoPET2026")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--log", default="logs/autopet_fdg_psma_nnunet_4gpu.log")
    parser.add_argument("--output_dir", default="outputs/evaluation/autopet_fdg_psma_nnunet_4gpu")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patch_size", type=int, nargs=3, default=[112, 160, 128])
    parser.add_argument("--gate_threshold", type=float, default=0.3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_patch_cases", type=int, default=None)
    parser.add_argument("--full_cases", type=int, default=0)
    parser.add_argument("--full_overlap", type=float, default=0.25)
    parser.add_argument("--full_progress_every", type=int, default=1)
    parser.add_argument("--visualize_worst", type=int, default=16)
    parser.add_argument("--compute_dmm", action="store_true", help="Compute connected-component DMM; slow for noisy masks")
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9],
    )
    return parser.parse_args()


def parse_training_log(log_path: Path, output_dir: Path) -> Dict[str, object]:
    rows: List[Dict[str, float]] = []
    epoch_re = re.compile(
        r"Epoch\s+(?P<epoch>\d+)/(?:\d+)\s+"
        r"train_loss=(?P<train_loss>[0-9.]+)\s+"
        r"val_dice=(?P<val_dice>[0-9.]+)\s+"
        r"val_dice_gated=(?P<val_dice_gated>[0-9.]+)\s+"
        r"val_auc=(?P<val_auc>[0-9.]+)\s+"
        r"\((?P<elapsed>[0-9.]+)s\)"
    )
    if log_path.exists():
        for line in log_path.read_text(errors="replace").splitlines():
            match = epoch_re.search(line)
            if not match:
                continue
            row = {"epoch": int(match.group("epoch"))}
            for key in ("train_loss", "val_dice", "val_dice_gated", "val_auc", "elapsed"):
                row[key] = float(match.group(key))
            rows.append(row)

    if not rows:
        return {"n_epochs": 0, "warning": f"No epoch rows parsed from {log_path}"}

    df = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "training_curve.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(df["epoch"], df["train_loss"], label="train_loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(df["epoch"], df["val_dice"], label="val_dice")
    axes[1].plot(df["epoch"], df["val_dice_gated"], label="val_dice_gated")
    axes[1].plot(df["epoch"], df["val_auc"], label="val_auc")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curve.png", dpi=160)
    plt.close(fig)

    return {
        "n_epochs": int(len(df)),
        "best_gated": df.loc[df["val_dice_gated"].idxmax()].to_dict(),
        "best_raw": df.loc[df["val_dice"].idxmax()].to_dict(),
        "best_auc": df.loc[df["val_auc"].idxmax()].to_dict(),
        "last": df.iloc[-1].to_dict(),
        "mean_epoch_seconds_last5": float(df.tail(5)["elapsed"].mean()),
    }


def load_model(checkpoint_path: Path, device: torch.device) -> Tuple[NNUnetAutoSegModel, Dict[str, object]]:
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    run_config = ckpt.get("run_config", {}) if isinstance(ckpt, dict) else {}
    model = NNUnetAutoSegModel(deep_supervision=False, dropout=float(run_config.get("dropout", 0.5)))
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    elif isinstance(ckpt, dict):
        model.load_state_dict(ckpt, strict=False)
    else:
        raise RuntimeError(f"Unsupported checkpoint format: {checkpoint_path}")
    model.to(device)
    model.eval()
    return model, run_config


def load_nifti_array(path: Path, dtype=np.float32) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj).astype(dtype, copy=False)


def normalize_ct(ct: np.ndarray, clip: Tuple[float, float] = (-1000.0, 1000.0)) -> np.ndarray:
    ct = np.clip(ct.astype(np.float32, copy=False), clip[0], clip[1])
    std = float(ct.std())
    if std > 0:
        ct = (ct - float(ct.mean())) / std
    return ct.astype(np.float32, copy=False)


def normalize_pet(pet: np.ndarray) -> np.ndarray:
    pet = pet.astype(np.float32, copy=False)
    std = float(pet.std())
    if std > 0:
        pet = (pet - float(pet.mean())) / std
    return pet.astype(np.float32, copy=False)


def crop_slices(shape: Sequence[int], center: Sequence[int], patch_size: Sequence[int]) -> Tuple[slice, slice, slice]:
    slices = []
    for size, value, patch in zip(shape, center, patch_size):
        crop = min(int(patch), int(size))
        start = int(round(float(value))) - crop // 2
        start = max(0, min(start, int(size) - crop))
        slices.append(slice(start, start + crop))
    return tuple(slices)  # type: ignore[return-value]


def largest_component_stats(mask: np.ndarray) -> Dict[str, object]:
    mask = mask > 0
    total = int(mask.sum())
    if total == 0:
        return {
            "gt_voxels": 0,
            "gt_components": 0,
            "largest_component_voxels": 0,
            "center": tuple(int(s // 2) for s in mask.shape),
        }
    labeled, n_comp = ndimage.label(mask)
    counts = np.bincount(labeled.ravel()) if n_comp else np.array([0])
    if len(counts) > 1:
        counts[0] = 0
        coords = np.argwhere(labeled == int(counts.argmax()))
    else:
        coords = np.argwhere(mask)
    center = tuple(int(round(v)) for v in coords.mean(axis=0))
    return {
        "gt_voxels": total,
        "gt_components": int(n_comp),
        "largest_component_voxels": int(len(coords)),
        "center": center,
    }


def pet_hot_center(pet: np.ndarray) -> Tuple[int, int, int]:
    if not np.isfinite(pet).any():
        return tuple(int(s // 2) for s in pet.shape)
    return tuple(int(v) for v in np.unravel_index(int(np.nanargmax(pet)), pet.shape))


def binary_metrics(pred: np.ndarray, gt: np.ndarray, compute_dmm: bool = False) -> Dict[str, float]:
    pred = pred.astype(np.uint8, copy=False)
    gt = (gt > 0).astype(np.uint8, copy=False)
    has_pred = bool(pred.sum() > 0)
    has_gt = bool(gt.sum() > 0)
    dice = dice_score(pred, gt) if (has_pred or has_gt) else 1.0
    dmm = float("nan")
    if compute_dmm:
        try:
            dmm = detection_matching_metric(pred, gt)
        except Exception:
            dmm = float("nan")
    return {
        "dice": float(dice),
        "dmm": float(dmm),
        "pred_voxels": int(pred.sum()),
        "gt_voxels_eval": int(gt.sum()),
        "intersection_voxels": int((pred & gt).sum()),
        "fp_voxels": int((pred & (1 - gt)).sum()),
        "fn_voxels": int(((1 - pred) & gt).sum()),
        "has_pred": has_pred,
        "has_gt": has_gt,
    }


def run_patch(model: torch.nn.Module, ct_patch: np.ndarray, pet_patch: np.ndarray, device: torch.device) -> Tuple[np.ndarray, float]:
    ct_t = torch.from_numpy(ct_patch).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    pet_t = torch.from_numpy(pet_patch).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        seg_logits, cls_logits = model(ct_t, pet_t)
        pred = torch.argmax(seg_logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)
        cls_prob = float(torch.sigmoid(cls_logits).view(-1)[0].detach().cpu().item())
    return pred, cls_prob


def lesion_size_bin(voxels: int) -> str:
    if voxels == 0:
        return "empty"
    if voxels < 1000:
        return "small_lt_1k"
    if voxels < 10000:
        return "medium_1k_10k"
    return "large_ge_10k"


def tracer_from_case_id(case_id: str) -> str:
    lower = case_id.lower()
    if lower.startswith("psma"):
        return "PSMA"
    if lower.startswith("fdg"):
        return "FDG"
    return "unknown"


def plot_overlay(pet: np.ndarray, gt: np.ndarray, pred: np.ndarray, title: str, output_path: Path) -> None:
    gt = gt > 0
    pred = pred > 0
    coords = np.argwhere(gt | pred)
    if len(coords) == 0:
        coords = np.array([[s // 2 for s in pet.shape]])
    center = tuple(int(v) for v in np.median(coords, axis=0))
    views = [
        ("axis0", pet[center[0], :, :].T, gt[center[0], :, :].T, pred[center[0], :, :].T),
        ("axis1", pet[:, center[1], :].T, gt[:, center[1], :].T, pred[:, center[1], :].T),
        ("axis2", pet[:, :, center[2]].T, gt[:, :, center[2]].T, pred[:, :, center[2]].T),
    ]
    finite = pet[np.isfinite(pet)]
    vmin, vmax = np.percentile(finite, [1, 99.5]) if finite.size else (0, 1)
    if math.isclose(float(vmin), float(vmax)):
        vmax = vmin + 1.0
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, bg, gt2, pred2) in zip(axes, views):
        ax.imshow(bg, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
        if gt2.any():
            ax.contour(gt2.astype(float), levels=[0.5], colors="lime", linewidths=1.0)
        if pred2.any():
            ax.contour(pred2.astype(float), levels=[0.5], colors="red", linewidths=1.0)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_validation_indices(dataset: AutoPETDataset, val_ratio: float, seed: int) -> List[int]:
    valid_indices = []
    for idx in range(len(dataset)):
        info = dataset.get_case_info(idx)
        if info["ct"].exists() and info["pet"].exists() and info["mask"].exists():
            valid_indices.append(idx)
    subset = Subset(dataset, valid_indices)
    _, val_set = get_train_val_split(subset, val_ratio=val_ratio, random_seed=seed)
    return [valid_indices[int(i)] for i in val_set.indices]


def scan_thresholds(rows: pd.DataFrame, thresholds: Sequence[float]) -> pd.DataFrame:
    out_rows = []
    for threshold in thresholds:
        gated_dice = []
        gated_pred = []
        for _, row in rows.iterrows():
            if threshold < 0 or float(row["cls_prob"]) >= threshold:
                gated_dice.append(float(row["dice"]))
                gated_pred.append(bool(row["has_pred"]))
            else:
                gated_dice.append(0.0 if bool(row["has_gt"]) else 1.0)
                gated_pred.append(False)
        tmp = rows.copy()
        tmp["gated_dice_at_threshold"] = gated_dice
        tmp["has_gated_pred"] = gated_pred
        has_gt = tmp["has_gt"].astype(bool)
        empty = ~has_gt
        out_rows.append(
            {
                "threshold": float(threshold),
                "mean_gated_dice_all": float(tmp["gated_dice_at_threshold"].mean()),
                "mean_gated_dice_nonempty": float(tmp.loc[has_gt, "gated_dice_at_threshold"].mean()) if has_gt.any() else float("nan"),
                "empty_fp_cases": int((empty & tmp["has_pred"].astype(bool)).sum()),
                "gated_empty_fp_cases": int((empty & tmp["has_gated_pred"].astype(bool)).sum()),
                "nonempty_zero_pred_cases": int((has_gt & ~tmp["has_pred"].astype(bool)).sum()),
                "gated_nonempty_zero_pred_cases": int((has_gt & ~tmp["has_gated_pred"].astype(bool)).sum()),
                "n_cases": int(len(tmp)),
                "nonempty_cases": int(has_gt.sum()),
                "empty_cases": int(empty.sum()),
            }
        )
    return pd.DataFrame(out_rows)


def summarize_patch(rows: pd.DataFrame) -> Dict[str, object]:
    has_gt = rows["has_gt"].astype(bool)
    summary: Dict[str, object] = {
        "n_cases": int(len(rows)),
        "nonempty_cases": int(has_gt.sum()),
        "empty_cases": int((~has_gt).sum()),
        "mean_dice_all": float(rows["dice"].mean()),
        "mean_dice_nonempty": float(rows.loc[has_gt, "dice"].mean()) if has_gt.any() else None,
        "median_dice_nonempty": float(rows.loc[has_gt, "dice"].median()) if has_gt.any() else None,
        "zero_pred_nonempty": int((has_gt & ~rows["has_pred"].astype(bool)).sum()),
        "empty_fp_cases": int(((~has_gt) & rows["has_pred"].astype(bool)).sum()),
    }
    for key, group in rows.groupby("tracer"):
        g_has_gt = group["has_gt"].astype(bool)
        summary[f"{key}_n"] = int(len(group))
        summary[f"{key}_mean_dice_nonempty"] = float(group.loc[g_has_gt, "dice"].mean()) if g_has_gt.any() else None
        summary[f"{key}_empty_fp_cases"] = int(((~g_has_gt) & group["has_pred"].astype(bool)).sum())
    for key, group in rows.groupby("lesion_size_bin"):
        if key == "empty":
            continue
        summary[f"{key}_n"] = int(len(group))
        summary[f"{key}_mean_dice"] = float(group["dice"].mean())
    return summary


def evaluate_patch_level(args: argparse.Namespace, model: torch.nn.Module, device: torch.device, output_dir: Path) -> pd.DataFrame:
    dataset = AutoPETDataset(args.data_dir)
    val_indices = build_validation_indices(dataset, args.val_ratio, args.seed)
    if args.max_patch_cases:
        val_indices = val_indices[: args.max_patch_cases]
    print(f"Validation patch cases: {len(val_indices)}", flush=True)
    rows: List[Dict[str, object]] = []
    viz_payloads: List[Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray]] = []
    start_time = time.time()
    for n, idx in enumerate(val_indices, start=1):
        info = dataset.get_case_info(idx)
        case_id = str(info["case_id"])
        ct_raw = load_nifti_array(info["ct"])
        pet_raw = load_nifti_array(info["pet"])
        gt = (load_nifti_array(info["mask"], dtype=np.float32) > 0).astype(np.uint8)
        stats = largest_component_stats(gt)
        has_gt = int(stats["gt_voxels"]) > 0
        center = stats["center"] if has_gt else pet_hot_center(pet_raw)
        crop_mode = "largest_gt_component" if has_gt else "pet_hot_voxel"
        slices = crop_slices(gt.shape, center, args.patch_size)
        ct_patch = normalize_ct(ct_raw)[slices]
        pet_patch = normalize_pet(pet_raw)[slices]
        pet_raw_patch = pet_raw[slices]
        gt_patch = gt[slices]
        pred, cls_prob = run_patch(model, ct_patch, pet_patch, device)
        metrics = binary_metrics(pred, gt_patch, compute_dmm=args.compute_dmm)
        gated_pred = np.zeros_like(pred) if cls_prob < args.gate_threshold else pred
        gated_metrics = binary_metrics(gated_pred, gt_patch, compute_dmm=args.compute_dmm)
        row: Dict[str, object] = {
            "case_id": case_id,
            "dataset_index": int(idx),
            "tracer": tracer_from_case_id(case_id),
            "crop_mode": crop_mode,
            "cls_prob": float(cls_prob),
            "gate_threshold": float(args.gate_threshold),
            "gated_dice": float(gated_metrics["dice"]),
            "was_gated": bool(cls_prob < args.gate_threshold),
            "lesion_size_bin": lesion_size_bin(int(stats["gt_voxels"])),
            "gt_total_voxels": int(stats["gt_voxels"]),
            "gt_components": int(stats["gt_components"]),
            "largest_component_voxels": int(stats["largest_component_voxels"]),
            "patch_start": ";".join(str(s.start) for s in slices),
            "patch_stop": ";".join(str(s.stop) for s in slices),
            "pet_patch_max_raw": float(np.nanmax(pet_raw_patch)) if pet_raw_patch.size else 0.0,
            "pet_patch_p99_raw": float(np.nanpercentile(pet_raw_patch, 99)) if pet_raw_patch.size else 0.0,
        }
        row.update(metrics)
        rows.append(row)
        if (has_gt and float(metrics["dice"]) < 0.35) or ((not has_gt) and bool(metrics["has_pred"])):
            if len(viz_payloads) < max(args.visualize_worst * 3, args.visualize_worst):
                viz_payloads.append((row, pet_raw_patch.copy(), gt_patch.copy(), pred.copy()))
        if n % 25 == 0 or n == len(val_indices):
            print(f"  patch {n}/{len(val_indices)} done ({time.time() - start_time:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "patch_eval_per_case.csv", index=False)
    threshold_df = scan_thresholds(df, args.thresholds)
    threshold_df.to_csv(output_dir / "patch_gate_threshold_scan.csv", index=False)
    summary = summarize_patch(df)
    if not threshold_df.empty:
        summary["threshold_scan_best_nonempty"] = threshold_df.loc[threshold_df["mean_gated_dice_nonempty"].idxmax()].to_dict()
    (output_dir / "patch_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if viz_payloads:
        viz_dir = output_dir / "visualizations" / "patch_worst"

        def sort_key(item: Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray]) -> Tuple[int, float, int]:
            row = item[0]
            if bool(row["has_gt"]):
                return (0, float(row["dice"]), -int(row["gt_total_voxels"]))
            return (1, -float(row["pred_voxels"]), 0)

        for rank, (row, pet_patch, gt_patch, pred) in enumerate(sorted(viz_payloads, key=sort_key)[: args.visualize_worst], start=1):
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(row["case_id"]))[:120]
            title = (
                f"{rank:02d} {row['case_id']} dice={float(row['dice']):.3f} "
                f"pred={int(row['pred_voxels'])} gt={int(row['gt_voxels_eval'])} cls={float(row['cls_prob']):.3f}"
            )
            plot_overlay(pet_patch, gt_patch, pred, title, viz_dir / f"{rank:02d}_{safe_id}.png")
    return df


def select_full_cases(patch_df: pd.DataFrame, max_cases: int) -> List[int]:
    if max_cases <= 0:
        return []
    selected: List[int] = []

    def add(indices: Iterable[int]) -> None:
        for idx in indices:
            idx = int(idx)
            if idx not in selected:
                selected.append(idx)
            if len(selected) >= max_cases:
                return

    nonempty = patch_df[patch_df["has_gt"].astype(bool)].copy()
    empty_fp = patch_df[(~patch_df["has_gt"].astype(bool)) & patch_df["has_pred"].astype(bool)].copy()
    add(nonempty[nonempty["was_gated"].astype(bool)].sort_values("cls_prob")["dataset_index"].head(max_cases // 4 + 1))
    add(nonempty[nonempty["lesion_size_bin"].eq("small_lt_1k")].sort_values("dice")["dataset_index"].head(max_cases // 4 + 1))
    add(nonempty.sort_values("dice")["dataset_index"].head(max_cases // 2 + 1))
    add(empty_fp.sort_values("pred_voxels", ascending=False)["dataset_index"].head(max_cases // 4 + 1))
    add(patch_df.sort_values("dice")["dataset_index"].head(max_cases))
    return selected[:max_cases]


def evaluate_full_cases(args: argparse.Namespace, model: torch.nn.Module, device: torch.device, output_dir: Path, patch_df: pd.DataFrame) -> pd.DataFrame:
    selected = select_full_cases(patch_df, args.full_cases)
    if not selected:
        return pd.DataFrame()
    dataset = AutoPETDataset(args.data_dir)
    print(f"Full-volume selected cases: {len(selected)}", flush=True)
    rows: List[Dict[str, object]] = []
    viz_dir = output_dir / "visualizations" / "full_volume_selected"
    for n, idx in enumerate(selected, start=1):
        start_time = time.time()
        info = dataset.get_case_info(idx)
        case_id = str(info["case_id"])
        ct_raw = load_nifti_array(info["ct"])
        pet_raw = load_nifti_array(info["pet"])
        gt = (load_nifti_array(info["mask"], dtype=np.float32) > 0).astype(np.uint8)
        ct_norm = torch.from_numpy(normalize_ct(ct_raw)).unsqueeze(0)
        pet_norm = torch.from_numpy(normalize_pet(pet_raw)).unsqueeze(0)
        pred, cls_prob = sliding_window_inference_with_cls(
            model,
            ct_norm,
            pet_norm,
            patch_size=tuple(args.patch_size),
            overlap=args.full_overlap,
            device=device,
        )
        metrics = binary_metrics(pred.astype(np.uint8), gt, compute_dmm=args.compute_dmm)
        gated_pred = np.zeros_like(pred) if cls_prob < args.gate_threshold else pred
        gated_metrics = binary_metrics(gated_pred.astype(np.uint8), gt, compute_dmm=args.compute_dmm)
        stats = largest_component_stats(gt)
        row: Dict[str, object] = {
            "case_id": case_id,
            "dataset_index": int(idx),
            "tracer": tracer_from_case_id(case_id),
            "shape": "x".join(str(s) for s in gt.shape),
            "cls_prob": float(cls_prob),
            "gated_dice": float(gated_metrics["dice"]),
            "was_gated": bool(cls_prob < args.gate_threshold),
            "gt_total_voxels": int(stats["gt_voxels"]),
            "gt_components": int(stats["gt_components"]),
            "largest_component_voxels": int(stats["largest_component_voxels"]),
            "lesion_size_bin": lesion_size_bin(int(stats["gt_voxels"])),
            "elapsed_sec": float(time.time() - start_time),
        }
        row.update(metrics)
        rows.append(row)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_id)[:120]
        title = (
            f"FULL {case_id} dice={float(metrics['dice']):.3f} "
            f"pred={int(metrics['pred_voxels'])} gt={int(metrics['gt_voxels_eval'])} cls={cls_prob:.3f}"
        )
        plot_overlay(pet_raw, gt, pred, title, viz_dir / f"{n:02d}_{safe_id}.png")
        if n % args.full_progress_every == 0 or n == len(selected):
            print(f"  full {n}/{len(selected)} done: dice={float(metrics['dice']):.3f}, cls={cls_prob:.3f}, elapsed={time.time() - start_time:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "full_volume_selected_per_case.csv", index=False)
    summary = {
        "n_cases": int(len(df)),
        "mean_dice": float(df["dice"].mean()) if len(df) else None,
        "mean_gated_dice": float(df["gated_dice"].mean()) if len(df) else None,
        "median_dice": float(df["dice"].median()) if len(df) else None,
        "mean_elapsed_sec": float(df["elapsed_sec"].mean()) if len(df) else None,
    }
    (output_dir / "full_volume_selected_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return df


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"Device: {device}", flush=True)
    print(f"Output: {output_dir}", flush=True)
    log_summary = parse_training_log(Path(args.log), output_dir)
    model, run_config = load_model(Path(args.checkpoint), device)
    print("Model loaded", flush=True)
    patch_df = evaluate_patch_level(args, model, device, output_dir)
    full_df = evaluate_full_cases(args, model, device, output_dir, patch_df)
    final_summary = {
        "log_summary": log_summary,
        "run_config_from_checkpoint": run_config,
        "patch_summary": json.loads((output_dir / "patch_eval_summary.json").read_text()),
        "full_selected_summary": json.loads((output_dir / "full_volume_selected_summary.json").read_text()) if (output_dir / "full_volume_selected_summary.json").exists() else None,
        "outputs": {
            "training_curve_csv": str(output_dir / "training_curve.csv"),
            "training_curve_png": str(output_dir / "training_curve.png"),
            "patch_eval_per_case": str(output_dir / "patch_eval_per_case.csv"),
            "patch_gate_threshold_scan": str(output_dir / "patch_gate_threshold_scan.csv"),
            "patch_visualizations": str(output_dir / "visualizations" / "patch_worst"),
            "full_volume_selected_per_case": str(output_dir / "full_volume_selected_per_case.csv") if len(full_df) else None,
            "full_visualizations": str(output_dir / "visualizations" / "full_volume_selected") if len(full_df) else None,
        },
    }
    (output_dir / "evaluation_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(json.dumps(final_summary, indent=2)[:6000], flush=True)
    print(f"\nSaved evaluation summary to {output_dir / 'evaluation_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
