#!/usr/bin/env python3
"""Evaluate interactive segmentation predictions against ground truth.

Standard mode:
    python evaluate_interactive.py --predictions-dir preds/ --references-dir refs/

    Matches files by case ID (stem). Reports Dice, DMM, FPV, FNV per case.

Interactive mode (--interactive):
    python evaluate_interactive.py --predictions-dir preds/ --references-dir refs/ --interactive

    Discovers step-wise predictions named {case_id}_step{N}.nii.gz (N=0,1,2,...).
    Reports AUC-Dice, AUC-DMM, and per-step metrics for each case.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np

# Add project root to path for imports
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.metrics import (
    compute_auc,
    compute_ranking_score,
    detection_matching_metric,
    dice_score,
    false_negative_volume,
    false_positive_volume,
)

_STEP_PATTERN = re.compile(r"^(.+)_step(\d+)$")


@dataclass(frozen=True)
class StandardCase:
    case_id: str
    pred_path: Path
    ref_path: Path


@dataclass(frozen=True)
class InteractiveCase:
    case_id: str
    step_paths: tuple[Path, ...] = field(default_factory=tuple)
    ref_path: Path = field(default_factory=lambda: Path())


def _load_mask(path: Path) -> np.ndarray:
    """Load a NIfTI mask and binarise."""
    img = nib.load(str(path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    return (data > 0.5).astype(np.uint8)


def _nifti_case_id(path: Path) -> str:
    """Extract case ID from a NIfTI path, stripping .nii.gz double extension."""
    return path.stem.replace(".nii", "")


def discover_standard_cases(
    pred_dir: Path, ref_dir: Path,
) -> list[StandardCase]:
    """Match prediction and reference files by stem (case ID)."""
    ref_map = {_nifti_case_id(p): p for p in ref_dir.glob("*.nii.gz")}
    cases = []
    for pred_file in sorted(pred_dir.glob("*.nii.gz")):
        case_id = _nifti_case_id(pred_file)
        if case_id in ref_map:
            cases.append(StandardCase(case_id, pred_file, ref_map[case_id]))
    return cases


def discover_interactive_cases(
    pred_dir: Path, ref_dir: Path,
) -> list[InteractiveCase]:
    """Group step-wise predictions by case ID and match to references."""
    ref_map = {_nifti_case_id(p): p for p in ref_dir.glob("*.nii.gz")}
    step_files: dict[str, dict[int, Path]] = {}

    for pred_file in sorted(pred_dir.glob("*.nii.gz")):
        stem = _nifti_case_id(pred_file)
        m = _STEP_PATTERN.match(stem)
        if m:
            case_id, step_num = m.group(1), int(m.group(2))
            step_files.setdefault(case_id, {})[step_num] = pred_file

    cases = []
    for case_id in sorted(step_files):
        if case_id not in ref_map:
            continue
        steps = step_files[case_id]
        ordered = tuple(steps[k] for k in sorted(steps))
        cases.append(InteractiveCase(case_id, ordered, ref_map[case_id]))
    return cases


def evaluate_standard_case(case: StandardCase) -> dict:
    pred = _load_mask(case.pred_path)
    ref = _load_mask(case.ref_path)
    return {
        "case_id": case.case_id,
        "dice": dice_score(pred, ref),
        "dmm": detection_matching_metric(pred, ref),
        "fpv": false_positive_volume(pred, ref),
        "fnv": false_negative_volume(pred, ref),
    }


def evaluate_interactive_case(case: InteractiveCase) -> dict:
    ref = _load_mask(case.ref_path)
    dice_scores = []
    dmm_scores = []

    for step_path in case.step_paths:
        pred = _load_mask(step_path)
        dice_scores.append(dice_score(pred, ref))
        dmm_scores.append(detection_matching_metric(pred, ref))

    auc_dice = compute_auc(dice_scores) if dice_scores else 0.0
    auc_dmm = compute_auc(dmm_scores) if dmm_scores else 0.0

    return {
        "case_id": case.case_id,
        "num_steps": len(case.step_paths),
        "dice_scores": dice_scores,
        "dmm_scores": dmm_scores,
        "auc_dice": auc_dice,
        "auc_dmm": auc_dmm,
        "ranking_score": compute_ranking_score(auc_dice, auc_dmm),
        "final_dice": dice_scores[-1] if dice_scores else 0.0,
        "final_dmm": dmm_scores[-1] if dmm_scores else 0.0,
    }


def generate_report(results: list[dict], interactive: bool) -> dict:
    """Aggregate per-case results into a summary report."""
    if not results:
        return {"num_cases": 0, "cases": []}

    report: dict = {"num_cases": len(results), "cases": results}

    if interactive:
        auc_dices = [r["auc_dice"] for r in results]
        auc_dmms = [r["auc_dmm"] for r in results]
        report["mean_auc_dice"] = float(np.mean(auc_dices))
        report["mean_auc_dmm"] = float(np.mean(auc_dmms))
        report["mean_ranking_score"] = compute_ranking_score(
            report["mean_auc_dice"], report["mean_auc_dmm"],
        )
    else:
        dices = [r["dice"] for r in results]
        dmms = [r["dmm"] for r in results]
        report["mean_dice"] = float(np.mean(dices))
        report["mean_dmm"] = float(np.mean(dmms))
        report["mean_fpv"] = float(np.mean([r["fpv"] for r in results]))
        report["mean_fnv"] = float(np.mean([r["fnv"] for r in results]))

    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate interactive segmentation predictions.",
    )
    parser.add_argument(
        "--predictions-dir", type=Path, required=True,
        help="Directory containing prediction NIfTI masks.",
    )
    parser.add_argument(
        "--references-dir", type=Path, required=True,
        help="Directory containing ground truth NIfTI masks.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Path to write JSON report (default: stdout only).",
    )
    parser.add_argument(
        "--interactive", action="store_true",
        help="Interactive mode: discover step-wise predictions.",
    )
    args = parser.parse_args(argv)

    pred_dir = args.predictions_dir
    ref_dir = args.references_dir

    if not pred_dir.is_dir():
        print(f"Error: predictions dir not found: {pred_dir}", file=sys.stderr)
        return 1
    if not ref_dir.is_dir():
        print(f"Error: references dir not found: {ref_dir}", file=sys.stderr)
        return 1

    if args.interactive:
        cases = discover_interactive_cases(pred_dir, ref_dir)
        if not cases:
            print("No interactive cases found.", file=sys.stderr)
            return 1
        print(f"Found {len(cases)} interactive cases.")
        results = [evaluate_interactive_case(c) for c in cases]
    else:
        cases = discover_standard_cases(pred_dir, ref_dir)
        if not cases:
            print("No cases found.", file=sys.stderr)
            return 1
        print(f"Found {len(cases)} cases.")
        results = [evaluate_standard_case(c) for c in cases]

    report = generate_report(results, args.interactive)

    # Print summary
    if args.interactive:
        print(f"Mean AUC-Dice: {report['mean_auc_dice']:.4f}")
        print(f"Mean AUC-DMM:  {report['mean_auc_dmm']:.4f}")
        print(f"Mean Ranking:  {report['mean_ranking_score']:.4f}")
    else:
        print(f"Mean Dice: {report['mean_dice']:.4f}")
        print(f"Mean DMM:  {report['mean_dmm']:.4f}")
        print(f"Mean FPV:  {report['mean_fpv']:.1f}")
        print(f"Mean FNV:  {report['mean_fnv']:.1f}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
