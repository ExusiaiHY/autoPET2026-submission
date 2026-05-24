"""
Evaluation metrics for autoPET 2026 Challenge.

Metrics:
- Dice Score (DSC): Voxel-level overlap
- DMM (Detection-Matching Metric): Instance-level detection
- AUC-Dice / AUC-DMM: Area under curve for interactive evaluation
- FPV (False Positive Volume): Volume of false positive components
- FNV (False Negative Volume): Volume of missed lesions
"""

from typing import Tuple, List, Optional
import numpy as np
import torch
from scipy.ndimage import label


def dice_score(
    pred: np.ndarray,
    target: np.ndarray,
    smooth: float = 1e-6
) -> float:
    """
    Compute Dice score between prediction and target.
    
    Args:
        pred: Binary prediction array
        target: Binary target array
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Dice score in [0, 1]
    """
    pred = pred.flatten()
    target = target.flatten()
    
    intersection = np.sum(pred * target)
    union = np.sum(pred) + np.sum(target)
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return float(dice)


def detection_matching_metric(
    pred: np.ndarray,
    target: np.ndarray,
    iou_threshold: float = 0.1
) -> float:
    """
    Compute Detection-Matching Metric (DMM).
    
    Measures instance-level detection performance by matching
    predicted lesions to ground truth lesions based on IoU.
    
    Args:
        pred: Binary prediction array
        target: Binary target array
        iou_threshold: Minimum IoU for a match
        
    Returns:
        DMM score in [0, 1]
    """
    # Label connected components
    pred_labeled, n_pred = label(pred)
    target_labeled, n_target = label(target)
    
    if n_pred == 0 and n_target == 0:
        return 1.0
    if n_pred == 0 or n_target == 0:
        return 0.0
    
    # Compute IoU matrix
    iou_matrix = np.zeros((n_pred, n_target))
    
    for i in range(1, n_pred + 1):
        pred_mask = (pred_labeled == i)
        for j in range(1, n_target + 1):
            target_mask = (target_labeled == j)
            
            intersection = np.sum(pred_mask & target_mask)
            union = np.sum(pred_mask | target_mask)
            
            if union > 0:
                iou_matrix[i-1, j-1] = intersection / union
    
    # Match predictions to targets using Hungarian algorithm concept
    # Simplified: greedy matching
    matched_pred = set()
    matched_target = set()
    
    while True:
        # Find maximum IoU
        max_iou = 0
        max_idx = (-1, -1)
        
        for i in range(n_pred):
            if i in matched_pred:
                continue
            for j in range(n_target):
                if j in matched_target:
                    continue
                if iou_matrix[i, j] > max_iou:
                    max_iou = iou_matrix[i, j]
                    max_idx = (i, j)
        
        if max_iou < iou_threshold:
            break
        
        matched_pred.add(max_idx[0])
        matched_target.add(max_idx[1])
    
    # DMM = (matched predictions + matched targets) / (total predictions + total targets)
    dmm = (len(matched_pred) + len(matched_target)) / (n_pred + n_target)
    return float(dmm)


def false_positive_volume(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute False Positive Volume (FPV).
    
    Volume of false positive connected components that do not
    overlap with any positive target.
    
    Args:
        pred: Binary prediction array
        target: Binary target array
        
    Returns:
        FPV in voxels
    """
    pred_labeled, n_pred = label(pred)
    
    if n_pred == 0:
        return 0.0
    
    fpv = 0.0
    for i in range(1, n_pred + 1):
        pred_mask = (pred_labeled == i)
        # Check if this component overlaps with target
        if np.sum(pred_mask & target) == 0:
            fpv += np.sum(pred_mask)
    
    return float(fpv)


def false_negative_volume(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute False Negative Volume (FNV).
    
    Volume of positive connected components in ground truth
    that do not overlap with prediction.
    
    Args:
        pred: Binary prediction array
        target: Binary target array
        
    Returns:
        FNV in voxels
    """
    target_labeled, n_target = label(target)
    
    if n_target == 0:
        return 0.0
    
    fnv = 0.0
    for i in range(1, n_target + 1):
        target_mask = (target_labeled == i)
        # Check if this component overlaps with prediction
        if np.sum(target_mask & pred) == 0:
            fnv += np.sum(target_mask)
    
    return float(fnv)


def compute_auc(
    scores: List[float],
    normalize: bool = True
) -> float:
    """
    Compute Area Under the Curve using trapezoidal rule.
    
    Args:
        scores: List of scores over interaction steps
        normalize: Whether to normalize by number of steps
        
    Returns:
        AUC score
    """
    if len(scores) < 2:
        return scores[0] if scores else 0.0
    
    auc = np.trapz(scores, dx=1.0)
    
    if normalize:
        auc /= (len(scores) - 1)
    
    return float(auc)


def evaluate_interactive_segmentation(
    predictions: List[np.ndarray],
    target: np.ndarray,
    compute_fp_fn: bool = True
) -> dict:
    """
    Evaluate interactive segmentation over multiple steps.
    
    Args:
        predictions: List of binary predictions at each interaction step
        target: Ground truth binary mask
        compute_fp_fn: Whether to compute FPV and FNV
        
    Returns:
        Dictionary with metrics:
            - dice_scores: List of Dice scores
            - dmm_scores: List of DMM scores
            - auc_dice: AUC-Dice
            - auc_dmm: AUC-DMM
            - final_dice: Final step Dice
            - final_dmm: Final step DMM
            - fpv: False positive volume (optional)
            - fnv: False negative volume (optional)
    """
    dice_scores = []
    dmm_scores = []
    fpv_list = []
    fnv_list = []
    
    for pred in predictions:
        dice_scores.append(dice_score(pred, target))
        dmm_scores.append(detection_matching_metric(pred, target))
        
        if compute_fp_fn:
            fpv_list.append(false_positive_volume(pred, target))
            fnv_list.append(false_negative_volume(pred, target))
    
    result = {
        "dice_scores": dice_scores,
        "dmm_scores": dmm_scores,
        "auc_dice": compute_auc(dice_scores),
        "auc_dmm": compute_auc(dmm_scores),
        "final_dice": dice_scores[-1],
        "final_dmm": dmm_scores[-1]
    }
    
    if compute_fp_fn:
        result["fpv"] = fpv_list[-1]
        result["fnv"] = fnv_list[-1]
    
    return result


def compute_ranking_score(auc_dice: float, auc_dmm: float) -> float:
    """
    Compute combined ranking score.
    
    Final ranking is based on 50% AUC-Dice + 50% AUC-DMM.
    
    Args:
        auc_dice: AUC-Dice score
        auc_dmm: AUC-DMM score
        
    Returns:
        Combined score (for ranking purposes only)
    """
    return 0.5 * auc_dice + 0.5 * auc_dmm


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics...")
    
    # Create dummy data
    pred = np.zeros((64, 64, 64))
    target = np.zeros((64, 64, 64))
    
    # Add some lesions
    target[20:30, 20:30, 20:30] = 1
    target[40:50, 40:50, 40:50] = 1
    
    pred[20:30, 20:30, 20:30] = 1  # Correct
    pred[45:55, 45:55, 45:55] = 1  # Partial overlap
    pred[10:15, 10:15, 10:15] = 1  # False positive
    
    print(f"Dice: {dice_score(pred, target):.4f}")
    print(f"DMM: {detection_matching_metric(pred, target):.4f}")
    print(f"FPV: {false_positive_volume(pred, target):.1f}")
    print(f"FNV: {false_negative_volume(pred, target):.1f}")
