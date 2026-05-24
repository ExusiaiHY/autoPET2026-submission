"""Tests for the evaluation CLI script."""

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

# Ensure project root is on path for script imports
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.evaluate_interactive import (
    InteractiveCase,
    StandardCase,
    discover_interactive_cases,
    discover_standard_cases,
    evaluate_interactive_case,
    evaluate_standard_case,
    generate_report,
)


def _write_nifti(path: Path, data: np.ndarray) -> None:
    """Write a numpy array as a NIfTI file."""
    img = nib.Nifti1Image(data.astype(np.float32), affine=np.eye(4))
    nib.save(img, str(path))


def test_standard_case_evaluation(tmp_path):
    """Evaluate a single standard case with known overlap."""
    pred = np.zeros((8, 8, 8), dtype=np.uint8)
    pred[2:6, 2:6, 2:6] = 1

    ref = np.zeros((8, 8, 8), dtype=np.uint8)
    ref[2:6, 2:6, 2:6] = 1  # perfect match

    pred_path = tmp_path / "preds" / "case_001.nii.gz"
    ref_path = tmp_path / "refs" / "case_001.nii.gz"
    pred_path.parent.mkdir(parents=True)
    ref_path.parent.mkdir(parents=True)

    _write_nifti(pred_path, pred)
    _write_nifti(ref_path, ref)

    case = StandardCase("case_001", pred_path, ref_path)
    result = evaluate_standard_case(case)

    assert result["case_id"] == "case_001"
    assert result["dice"] > 0.99  # perfect overlap
    assert result["dmm"] == 1.0
    assert result["fpv"] == 0.0
    assert result["fnv"] == 0.0


def test_interactive_case_auc(tmp_path):
    """AUC should increase when predictions improve across steps."""
    ref = np.zeros((8, 8, 8), dtype=np.uint8)
    ref[2:6, 2:6, 2:6] = 1

    # Step 0: empty prediction (bad)
    step0 = np.zeros((8, 8, 8), dtype=np.uint8)
    # Step 1: partial overlap
    step1 = np.zeros((8, 8, 8), dtype=np.uint8)
    step1[3:5, 3:5, 3:5] = 1
    # Step 2: perfect
    step2 = np.zeros((8, 8, 8), dtype=np.uint8)
    step2[2:6, 2:6, 2:6] = 1

    pred_dir = tmp_path / "preds"
    ref_dir = tmp_path / "refs"
    pred_dir.mkdir()
    ref_dir.mkdir()

    _write_nifti(pred_dir / "case_001_step0.nii.gz", step0)
    _write_nifti(pred_dir / "case_001_step1.nii.gz", step1)
    _write_nifti(pred_dir / "case_001_step2.nii.gz", step2)
    _write_nifti(ref_dir / "case_001.nii.gz", ref)

    case = InteractiveCase(
        "case_001",
        (
            pred_dir / "case_001_step0.nii.gz",
            pred_dir / "case_001_step1.nii.gz",
            pred_dir / "case_001_step2.nii.gz",
        ),
        ref_dir / "case_001.nii.gz",
    )
    result = evaluate_interactive_case(case)

    assert result["num_steps"] == 3
    assert len(result["dice_scores"]) == 3
    # Dice should be increasing
    assert result["dice_scores"][0] < result["dice_scores"][2]
    # AUC should be positive
    assert result["auc_dice"] > 0
    assert result["auc_dmm"] >= 0


def test_discover_standard_cases(tmp_path):
    """discover_standard_cases should match pred/ref pairs by stem."""
    pred_dir = tmp_path / "preds"
    ref_dir = tmp_path / "refs"
    pred_dir.mkdir()
    ref_dir.mkdir()

    dummy = np.zeros((4, 4, 4), dtype=np.uint8)
    _write_nifti(pred_dir / "abc.nii.gz", dummy)
    _write_nifti(ref_dir / "abc.nii.gz", dummy)
    _write_nifti(pred_dir / "xyz.nii.gz", dummy)
    # No ref for xyz → should be skipped

    cases = discover_standard_cases(pred_dir, ref_dir)

    assert len(cases) == 1
    assert cases[0].case_id == "abc"


def test_generate_report_structure():
    """Report should include mean metrics and per-case results."""
    results = [
        {"case_id": "a", "dice": 0.8, "dmm": 0.7, "fpv": 10.0, "fnv": 5.0},
        {"case_id": "b", "dice": 0.9, "dmm": 0.8, "fpv": 0.0, "fnv": 0.0},
    ]

    report = generate_report(results, interactive=False)

    assert report["num_cases"] == 2
    assert len(report["cases"]) == 2
    assert 0.84 < report["mean_dice"] < 0.86
    assert "mean_dmm" in report
