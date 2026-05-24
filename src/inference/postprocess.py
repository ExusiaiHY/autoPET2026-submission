"""Post-processing helpers for inference masks."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label


def threshold_prediction(prediction: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert logits/probabilities or masks into a binary uint8 mask."""
    if prediction.dtype == np.uint8:
        return (prediction > 0).astype(np.uint8)
    return (prediction >= threshold).astype(np.uint8)


def remove_small_components(mask: np.ndarray, min_component_size: int = 0) -> np.ndarray:
    """Remove connected components smaller than the configured size."""
    binary_mask = (mask > 0).astype(np.uint8)
    if min_component_size <= 1:
        return binary_mask

    labeled_mask, n_components = label(binary_mask)
    filtered = np.zeros_like(binary_mask, dtype=np.uint8)
    for component_id in range(1, n_components + 1):
        component = labeled_mask == component_id
        if int(component.sum()) >= min_component_size:
            filtered[component] = 1
    return filtered


def postprocess_mask(
    prediction: np.ndarray,
    threshold: float = 0.5,
    min_component_size: int = 0,
) -> np.ndarray:
    """Apply thresholding and size filtering to a prediction volume."""
    mask = threshold_prediction(prediction, threshold=threshold)
    return remove_small_components(mask, min_component_size=min_component_size)
