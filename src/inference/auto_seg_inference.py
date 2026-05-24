"""Inference utilities for auto-segmentation with classification gating."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn

from src.models.nnunet_auto_seg import NNUnetAutoSegModel


def sliding_window_inference_with_cls(
    model: NNUnetAutoSegModel,
    ct: torch.Tensor,
    pet: torch.Tensor,
    patch_size: Tuple[int, int, int] = (112, 160, 128),
    overlap: float = 0.5,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, float]:
    """
    Sliding-window inference that aggregates both segmentation logits
    and classification probabilities.

    Args:
        model: Auto-seg model.
        ct: [1, D, H, W] CT tensor (already normalized).
        pet: [1, D, H, W] PET tensor (already normalized).
        patch_size: Size of each inference window.
        overlap: Overlap ratio between windows (0~1).
        device: Compute device.

    Returns:
        pred_seg: [D, H, W] binary segmentation mask (0/1).
        case_cls_prob: Case-level classification probability (0~1).
    """
    model.eval()
    d, h, w = ct.shape[1:]
    patch_size = tuple(min(p, s) for p, s in zip(patch_size, (d, h, w)))

    seg_count = np.zeros((d, h, w), dtype=np.float32)
    seg_logits = np.zeros((2, d, h, w), dtype=np.float32)
    cls_probs: List[float] = []

    stride = tuple(max(1, int(p * (1 - overlap))) for p in patch_size)

    with torch.no_grad():
        for z in range(0, d, stride[0]):
            for y in range(0, h, stride[1]):
                for x in range(0, w, stride[2]):
                    z_end = min(z + patch_size[0], d)
                    y_end = min(y + patch_size[1], h)
                    x_end = min(x + patch_size[2], w)
                    z_start = max(0, z_end - patch_size[0])
                    y_start = max(0, y_end - patch_size[1])
                    x_start = max(0, x_end - patch_size[2])

                    ct_patch = ct[:, z_start:z_end, y_start:y_end, x_start:x_end].unsqueeze(0).to(device)
                    pet_patch = pet[:, z_start:z_end, y_start:y_end, x_start:x_end].unsqueeze(0).to(device)

                    pad_d = patch_size[0] - ct_patch.shape[2]
                    pad_h = patch_size[1] - ct_patch.shape[3]
                    pad_w = patch_size[2] - ct_patch.shape[4]
                    if pad_d > 0 or pad_h > 0 or pad_w > 0:
                        ct_patch = nn.functional.pad(ct_patch, (0, pad_w, 0, pad_h, 0, pad_d))
                        pet_patch = nn.functional.pad(pet_patch, (0, pad_w, 0, pad_h, 0, pad_d))

                    seg_logit_patch, cls_logit_patch = model(ct_patch, pet_patch)
                    seg_logit_patch = seg_logit_patch[:, :, : z_end - z_start, : y_end - y_start, : x_end - x_start]

                    seg_logits[:, z_start:z_end, y_start:y_end, x_start:x_end] += seg_logit_patch.squeeze(0).cpu().numpy()
                    seg_count[z_start:z_end, y_start:y_end, x_start:x_end] += 1

                    cls_prob = torch.sigmoid(cls_logit_patch).item()
                    cls_probs.append(cls_prob)

    seg_count = np.maximum(seg_count, 1e-5)
    seg_logits /= seg_count[np.newaxis, ...]
    pred_seg = np.argmax(seg_logits, axis=0).astype(np.uint8)
    case_cls_prob = float(np.max(cls_probs)) if cls_probs else 0.0

    return pred_seg, case_cls_prob


def apply_classification_gate(
    pred_seg: np.ndarray,
    case_cls_prob: float,
    threshold: float = 0.3,
) -> Tuple[np.ndarray, bool]:
    """Zero-out segmentation if classification probability is below threshold."""
    if case_cls_prob < threshold:
        return np.zeros_like(pred_seg), True
    return pred_seg, False


def load_nifti_as_tensor(path: Union[str, Path]) -> torch.Tensor:
    """Load NIfTI and return [1, D, H, W] float tensor."""
    img = nib.load(str(path))
    data = img.get_fdata().astype(np.float32)
    if data.ndim == 3:
        data = data[np.newaxis, ...]
    return torch.from_numpy(data)


def save_nifti_from_array(
    arr: np.ndarray,
    reference_path: Union[str, Path],
    output_path: Union[str, Path],
) -> None:
    """Save array as NIfTI using reference image's affine and header."""
    ref = nib.load(str(reference_path))
    nii = nib.Nifti1Image(arr.astype(np.uint8), ref.affine, ref.header)
    nib.save(nii, str(output_path))


def compute_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    case_cls_prob: float,
    gate_threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Compute segmentation and classification metrics for a single case."""
    from src.utils.metrics import dice_score, detection_matching_metric

    pred = pred.astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    has_pred = pred.sum() > 0
    has_gt = gt.sum() > 0

    dice = dice_score(pred, gt) if (has_pred or has_gt) else (1.0 if not has_gt else 0.0)
    dmm = detection_matching_metric(pred, gt)

    result = {
        "dice": float(dice),
        "dmm": float(dmm),
        "cls_prob": float(case_cls_prob),
        "has_pred": bool(has_pred),
        "has_gt": bool(has_gt),
        "is_empty_gt": not has_gt,
        "is_fp": not has_gt and has_pred,
    }

    if gate_threshold is not None:
        gated_pred, was_gated = apply_classification_gate(pred, case_cls_prob, gate_threshold)
        has_gated_pred = gated_pred.sum() > 0
        gated_dice = dice_score(gated_pred, gt) if (has_gated_pred or has_gt) else (1.0 if not has_gt else 0.0)
        gated_dmm = detection_matching_metric(gated_pred, gt)
        result.update({
            "gated_dice": float(gated_dice),
            "gated_dmm": float(gated_dmm),
            "was_gated": bool(was_gated),
            "is_gated_fp": not has_gt and has_gated_pred,
        })

    return result


def preprocess_case(
    ct: torch.Tensor,
    pet: torch.Tensor,
    ct_clip: Tuple[float, float] = (-1000.0, 1000.0),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply same normalization as training."""
    ct_np = ct.numpy().squeeze(0)
    pet_np = pet.numpy().squeeze(0)

    ct_np = np.clip(ct_np, ct_clip[0], ct_clip[1])
    ct_mean, ct_std = ct_np.mean(), ct_np.std()
    if ct_std > 0:
        ct_np = (ct_np - ct_mean) / ct_std

    pet_mean, pet_std = pet_np.mean(), pet_np.std()
    if pet_std > 0:
        pet_np = (pet_np - pet_mean) / pet_std

    return torch.from_numpy(ct_np).unsqueeze(0), torch.from_numpy(pet_np).unsqueeze(0)
