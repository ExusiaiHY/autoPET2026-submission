"""Grand Challenge entrypoint for the autoPET V preliminary test phase.

The container follows the official autoPET V interface:
- input CT:  /input/images/ct/*.mha
- input PET: /input/images/pet/*.mha
- input scribbles: /input/lesion-clicks.json
- output mask: /output/images/tumor-lesion-segmentation/<ct-stem>.mha
"""

from __future__ import annotations

import json
import os
import math
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch

from src.inference.auto_seg_inference import (
    apply_classification_gate,
    load_nifti_as_tensor,
    preprocess_case,
    sliding_window_inference_with_cls,
)
from src.models.nnunet_auto_seg import NNUnetAutoSegModel

INPUT_PATH = Path("/input")
INPUT_CT_DIR = INPUT_PATH / "images" / "ct"
INPUT_PET_DIR = INPUT_PATH / "images" / "pet"
INPUT_SCRIBBLES = INPUT_PATH / "lesion-clicks.json"
OUTPUT_DIR = Path("/output/images/tumor-lesion-segmentation")
CHECKPOINT_PATH = Path("/opt/algorithm/weights/autopet_fdg_psma_nnunet_4gpu_best_model.pth")

PATCH_SIZE = tuple(int(v) for v in os.getenv("AUTOPET_PATCH_SIZE", "112,160,128").split(","))
OVERLAP = float(os.getenv("AUTOPET_OVERLAP", "0.25"))
GATE_THRESHOLD = float(os.getenv("AUTOPET_GATE_THRESHOLD", "0.7"))
MIN_COMPONENT_VOXELS = int(os.getenv("AUTOPET_MIN_COMPONENT_VOXELS", "0"))
USE_SCRIBBLES = os.getenv("AUTOPET_USE_SCRIBBLES", "1") != "0"
DISABLE_GATE_ON_SCRIBBLES = os.getenv("AUTOPET_DISABLE_GATE_ON_SCRIBBLES", "1") != "0"
SCRIBBLE_RADIUS = int(os.getenv("AUTOPET_SCRIBBLE_RADIUS", "3"))
BACKGROUND_RADIUS = int(os.getenv("AUTOPET_BACKGROUND_RADIUS", "5"))
FOREGROUND_ROI_RADIUS = int(os.getenv("AUTOPET_FOREGROUND_ROI_RADIUS", "14"))
FOREGROUND_PET_PERCENTILE = float(os.getenv("AUTOPET_FOREGROUND_PET_PERCENTILE", "90"))
FOREGROUND_PET_MIN_FRACTION = float(os.getenv("AUTOPET_FOREGROUND_PET_MIN_FRACTION", "0.65"))
MAX_SCRIBBLE_COMPONENT_VOXELS = int(os.getenv("AUTOPET_MAX_SCRIBBLE_COMPONENT_VOXELS", "4000"))

Point = Tuple[int, int, int]


class Scribbles(Tuple[List[Point], List[Point]]):
    pass


def _find_single_mha(directory: Path) -> Path:
    candidates = sorted(directory.glob("*.mha"))
    if not candidates:
        raise FileNotFoundError(f"No .mha file found in {directory}")
    if len(candidates) > 1:
        raise RuntimeError(f"Expected one .mha in {directory}, found {[p.name for p in candidates]}")
    return candidates[0]


def _convert_mha_to_nii(mha_path: Path, nii_path: Path) -> None:
    image = sitk.ReadImage(str(mha_path))
    sitk.WriteImage(image, str(nii_path), True)


def _save_mha_from_array(mask_xyz: np.ndarray, reference_mha: Path, output_mha: Path) -> None:
    """Save a nibabel-style [x, y, z] mask as MHA using input CT geometry."""
    reference = sitk.ReadImage(str(reference_mha))
    mask_zyx = np.transpose(mask_xyz.astype(np.uint8), (2, 1, 0))
    mask_image = sitk.GetImageFromArray(mask_zyx)
    mask_image.CopyInformation(reference)
    sitk.WriteImage(mask_image, str(output_mha), True)


def _load_model(checkpoint_path: Path, device: torch.device) -> NNUnetAutoSegModel:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    run_config = checkpoint.get("run_config", {}) if isinstance(checkpoint, dict) else {}
    model = NNUnetAutoSegModel(
        deep_supervision=False,
        dropout=float(run_config.get("dropout", 0.5)),
    )
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint, strict=False)
    model.to(device)
    model.eval()
    return model


def _remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    if min_voxels <= 0 or mask.sum() == 0:
        return mask.astype(np.uint8)
    try:
        from scipy import ndimage
    except Exception:
        return mask.astype(np.uint8)

    labeled, num = ndimage.label(mask > 0)
    if num == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    counts = np.bincount(labeled.ravel())
    keep = np.zeros(num + 1, dtype=bool)
    keep[1:] = counts[1:] >= min_voxels
    return keep[labeled].astype(np.uint8)


def _clip_point(point: Sequence[float], shape: Tuple[int, int, int]) -> Optional[Point]:
    if len(point) != 3:
        return None
    try:
        values = tuple(float(value) for value in point)
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(value) for value in values):
        return None
    xyz = tuple(int(round(value)) for value in values)
    if any(value < 0 or value >= size for value, size in zip(xyz, shape)):
        return None
    return xyz


def _parse_scribbles(payload: object, shape: Tuple[int, int, int]) -> Tuple[List[Point], List[Point]]:
    foreground: List[Point] = []
    background: List[Point] = []

    if not isinstance(payload, dict):
        return foreground, background

    for entry in payload.get("points", []):
        if not isinstance(entry, dict):
            continue
        point = entry.get("point")
        name = str(entry.get("name", "")).lower()
        if not isinstance(point, Sequence) or isinstance(point, (str, bytes)):
            continue
        xyz = _clip_point(point, shape)
        if xyz is None:
            continue
        if name in {"tumor", "foreground", "positive", "fg"}:
            foreground.append(xyz)
        elif name in {"background", "negative", "bg"}:
            background.append(xyz)

    for key in ("tumor", "foreground", "positive", "fg"):
        for point in payload.get(key, []) if isinstance(payload.get(key, []), list) else []:
            xyz = _clip_point(point, shape) if isinstance(point, Sequence) and not isinstance(point, (str, bytes)) else None
            if xyz is not None:
                foreground.append(xyz)
    for key in ("background", "negative", "bg"):
        for point in payload.get(key, []) if isinstance(payload.get(key, []), list) else []:
            xyz = _clip_point(point, shape) if isinstance(point, Sequence) and not isinstance(point, (str, bytes)) else None
            if xyz is not None:
                background.append(xyz)

    return foreground, background


def _read_scribbles(path: Path, shape: Tuple[int, int, int]) -> Tuple[List[Point], List[Point]]:
    if not path.exists():
        print(f"No scribbles found at {path}; running automatic segmentation.", flush=True)
        return [], []
    with path.open("r", encoding="utf-8") as handle:
        scribbles = json.load(handle)
    foreground, background = _parse_scribbles(scribbles, shape)
    print(
        f"Loaded scribbles from {path}: foreground={len(foreground)}, background={len(background)}.",
        flush=True,
    )
    return foreground, background


def _points_mask(points: List[Point], shape: Tuple[int, int, int], radius: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for x, y, z in points:
        mask[x, y, z] = True
    if radius <= 0 or not mask.any():
        return mask
    from scipy import ndimage

    return ndimage.binary_dilation(mask, structure=_ball_structure(radius))


def _ball_structure(radius: int) -> np.ndarray:
    coords = np.ogrid[-radius : radius + 1, -radius : radius + 1, -radius : radius + 1]
    distance2 = sum(axis.astype(np.int32) ** 2 for axis in coords)
    return distance2 <= radius**2


def _local_slices(point: Point, shape: Tuple[int, int, int], radius: int) -> Tuple[slice, slice, slice]:
    slices = []
    for value, size in zip(point, shape):
        start = max(0, value - radius)
        stop = min(size, value + radius + 1)
        slices.append(slice(start, stop))
    return tuple(slices)  # type: ignore[return-value]


def _component_touching_points(mask: np.ndarray, points: List[Point]) -> np.ndarray:
    if not points or not mask.any():
        return np.zeros_like(mask, dtype=bool)
    from scipy import ndimage

    labeled, num = ndimage.label(mask > 0)
    if num == 0:
        return np.zeros_like(mask, dtype=bool)
    labels = set()
    for x, y, z in points:
        label = int(labeled[x, y, z])
        if label > 0:
            labels.add(label)
    if not labels:
        return np.zeros_like(mask, dtype=bool)
    return np.isin(labeled, list(labels))


def _grow_foreground_from_pet(
    pred: np.ndarray,
    pet_raw: np.ndarray,
    foreground: List[Point],
    background: List[Point],
) -> np.ndarray:
    if not foreground:
        return np.zeros_like(pred, dtype=bool)

    from scipy import ndimage

    additions = np.zeros_like(pred, dtype=bool)
    background_mask = _points_mask(background, pred.shape, BACKGROUND_RADIUS) if background else np.zeros_like(pred, dtype=bool)
    pet_smooth = ndimage.gaussian_filter(pet_raw.astype(np.float32, copy=False), sigma=1.0)

    for point in foreground:
        roi_slices = _local_slices(point, pred.shape, FOREGROUND_ROI_RADIUS)
        roi_pet = pet_smooth[roi_slices]
        roi_pred = pred[roi_slices] > 0
        local_point = tuple(point[axis] - roi_slices[axis].start for axis in range(3))

        seed_value = float(pet_smooth[point])
        finite_roi = roi_pet[np.isfinite(roi_pet)]
        if finite_roi.size == 0:
            threshold = seed_value
        else:
            threshold = max(
                float(np.percentile(finite_roi, FOREGROUND_PET_PERCENTILE)),
                seed_value * FOREGROUND_PET_MIN_FRACTION,
            )

        component = np.zeros_like(roi_pred, dtype=bool)
        threshold_candidates = [
            threshold,
            max(float(np.percentile(finite_roi, 95)) if finite_roi.size else threshold, seed_value * 0.75),
            max(float(np.percentile(finite_roi, 98)) if finite_roi.size else threshold, seed_value * 0.9),
        ]

        for threshold_candidate in threshold_candidates:
            roi_candidate = ((roi_pet >= threshold_candidate) | roi_pred) & ~background_mask[roi_slices]
            roi_candidate[local_point] = True
            roi_candidate = ndimage.binary_closing(roi_candidate, structure=_ball_structure(1))
            component = _component_touching_points(roi_candidate, [local_point])
            if 0 < int(component.sum()) <= MAX_SCRIBBLE_COMPONENT_VOXELS:
                break

        if not component.any():
            component = _points_mask([local_point], roi_candidate.shape, SCRIBBLE_RADIUS)
        elif int(component.sum()) > MAX_SCRIBBLE_COMPONENT_VOXELS:
            component = _points_mask([local_point], roi_candidate.shape, SCRIBBLE_RADIUS)

        additions[roi_slices] |= component

    return additions


def _apply_scribble_refinement(
    pred: np.ndarray,
    pet_raw: np.ndarray,
    foreground: List[Point],
    background: List[Point],
) -> np.ndarray:
    if not USE_SCRIBBLES or (not foreground and not background):
        return pred.astype(np.uint8)

    refined = pred.astype(bool, copy=True)

    if background:
        background_mask = _points_mask(background, refined.shape, BACKGROUND_RADIUS)
        refined[background_mask] = False

    if foreground:
        fg_core = _points_mask(foreground, refined.shape, SCRIBBLE_RADIUS)
        fg_components = _component_touching_points(refined, foreground)
        missing_foreground = [point for point in foreground if not fg_components[point]]
        fg_pet_growth = _grow_foreground_from_pet(refined, pet_raw, missing_foreground, background)
        refined |= fg_core | fg_components | fg_pet_growth

    if background:
        refined[_points_mask(background, refined.shape, max(1, BACKGROUND_RADIUS // 2))] = False

    return refined.astype(np.uint8)


def _infer_case(
    ct_mha: Path,
    pet_mha: Path,
    output_mha: Path,
    device: torch.device,
    foreground: Optional[List[Point]] = None,
    background: Optional[List[Point]] = None,
) -> Tuple[float, bool, int]:
    model = _load_model(CHECKPOINT_PATH, device)
    with tempfile.TemporaryDirectory(prefix="autopet_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        ct_nii = tmp_dir / "case_0000.nii.gz"
        pet_nii = tmp_dir / "case_0001.nii.gz"
        _convert_mha_to_nii(ct_mha, ct_nii)
        _convert_mha_to_nii(pet_mha, pet_nii)

        ct = load_nifti_as_tensor(ct_nii)
        pet = load_nifti_as_tensor(pet_nii)
        pet_raw = pet.numpy().squeeze(0).astype(np.float32, copy=False)
        ct, pet = preprocess_case(ct, pet)
        pred, cls_prob = sliding_window_inference_with_cls(
            model,
            ct,
            pet,
            patch_size=PATCH_SIZE,
            overlap=OVERLAP,
            device=device,
        )
        has_scribbles = bool(foreground or background)
        if GATE_THRESHOLD >= 0 and not (DISABLE_GATE_ON_SCRIBBLES and has_scribbles):
            pred, was_gated = apply_classification_gate(pred, cls_prob, GATE_THRESHOLD)
        else:
            was_gated = False

        pred = _apply_scribble_refinement(pred, pet_raw, foreground or [], background or [])
        pred = _remove_small_components(pred, MIN_COMPONENT_VOXELS)
        _save_mha_from_array(pred, ct_mha, output_mha)
        return float(cls_prob), bool(was_gated), int(pred.sum())


def run() -> int:
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "4")))
    device_name = os.getenv("AUTOPET_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.", flush=True)
        device_name = "cpu"
    device = torch.device(device_name)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ct_mha = _find_single_mha(INPUT_CT_DIR)
    pet_mha = _find_single_mha(INPUT_PET_DIR)

    ct_image = sitk.ReadImage(str(ct_mha))
    foreground, background = _read_scribbles(INPUT_SCRIBBLES, tuple(int(v) for v in ct_image.GetSize()))

    output_mha = OUTPUT_DIR / f"{ct_mha.stem}.mha"
    print(f"Device: {device}", flush=True)
    print(f"CT: {ct_mha}", flush=True)
    print(f"PET: {pet_mha}", flush=True)
    print(f"Output: {output_mha}", flush=True)
    print(
        f"patch_size={PATCH_SIZE}, overlap={OVERLAP}, gate_threshold={GATE_THRESHOLD}, "
        f"use_scribbles={USE_SCRIBBLES}, disable_gate_on_scribbles={DISABLE_GATE_ON_SCRIBBLES}",
        flush=True,
    )

    cls_prob, was_gated, pred_voxels = _infer_case(
        ct_mha, pet_mha, output_mha, device, foreground=foreground, background=background
    )
    print(f"Done. cls_prob={cls_prob:.4f}, was_gated={was_gated}, pred_voxels={pred_voxels}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
