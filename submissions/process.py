"""Grand Challenge entrypoint for the autoPET V preliminary test phase.

The container follows the official autoPET V interface:
- input CT:  /input/images/ct/*.mha
- input PET: /input/images/pet/*.mha
- input scribbles: /input/lesion-clicks.json (accepted but ignored by this auto-seg baseline)
- output mask: /output/images/tumor-lesion-segmentation/<ct-stem>.mha
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple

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
GATE_THRESHOLD = float(os.getenv("AUTOPET_GATE_THRESHOLD", "0.3"))
MIN_COMPONENT_VOXELS = int(os.getenv("AUTOPET_MIN_COMPONENT_VOXELS", "0"))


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


def _read_scribbles(path: Path) -> Optional[dict]:
    if not path.exists():
        print(f"No scribbles found at {path}; running automatic segmentation.", flush=True)
        return None
    with path.open("r", encoding="utf-8") as handle:
        scribbles = json.load(handle)
    points = scribbles.get("points", []) if isinstance(scribbles, dict) else []
    print(f"Loaded {len(points)} scribble points from {path}. Current baseline ignores scribbles.", flush=True)
    return scribbles


def _infer_case(ct_mha: Path, pet_mha: Path, output_mha: Path, device: torch.device) -> Tuple[float, bool, int]:
    model = _load_model(CHECKPOINT_PATH, device)
    with tempfile.TemporaryDirectory(prefix="autopet_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        ct_nii = tmp_dir / "case_0000.nii.gz"
        pet_nii = tmp_dir / "case_0001.nii.gz"
        _convert_mha_to_nii(ct_mha, ct_nii)
        _convert_mha_to_nii(pet_mha, pet_nii)

        ct = load_nifti_as_tensor(ct_nii)
        pet = load_nifti_as_tensor(pet_nii)
        ct, pet = preprocess_case(ct, pet)
        pred, cls_prob = sliding_window_inference_with_cls(
            model,
            ct,
            pet,
            patch_size=PATCH_SIZE,
            overlap=OVERLAP,
            device=device,
        )
        if GATE_THRESHOLD >= 0:
            pred, was_gated = apply_classification_gate(pred, cls_prob, GATE_THRESHOLD)
        else:
            was_gated = False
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
    _read_scribbles(INPUT_SCRIBBLES)

    output_mha = OUTPUT_DIR / f"{ct_mha.stem}.mha"
    print(f"Device: {device}", flush=True)
    print(f"CT: {ct_mha}", flush=True)
    print(f"PET: {pet_mha}", flush=True)
    print(f"Output: {output_mha}", flush=True)
    print(f"patch_size={PATCH_SIZE}, overlap={OVERLAP}, gate_threshold={GATE_THRESHOLD}", flush=True)

    cls_prob, was_gated, pred_voxels = _infer_case(ct_mha, pet_mha, output_mha, device)
    print(f"Done. cls_prob={cls_prob:.4f}, was_gated={was_gated}, pred_voxels={pred_voxels}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
