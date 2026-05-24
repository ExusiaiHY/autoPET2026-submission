#!/usr/bin/env python3
"""Prepare nnUNet raw dataset from processed autoPET data.

Scans the processed nnUNet directory for complete cases (CT + PET + label),
then creates an nnUNet-compatible raw dataset directory with symlinks back
to the source files. Generates a correct dataset.json in the target directory.

Usage:
    python scripts/prepare_nnunet_dataset.py
    python scripts/prepare_nnunet_dataset.py --source data/processed/nnunet --target data/nnunet_raw/Dataset501_AutoPET2026
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CaseInfo:
    """Immutable record for a complete training case."""

    case_id: str
    ct_path: Path
    pet_path: Path
    label_path: Path


def discover_cases(source_dir: Path) -> tuple[list[CaseInfo], list[str]]:
    """Scan source directory and return (complete_cases, skipped_ids).

    A case is discovered from labelsTr: the case_id is the label filename
    minus the .nii.gz extension. A case is complete only when both
    {case_id}_0000.nii.gz (CT) and {case_id}_0001.nii.gz (PET) exist
    in imagesTr.

    Parameters
    ----------
    source_dir : Path
        Root of the processed nnUNet directory containing imagesTr/ and
        labelsTr/ subdirectories.

    Returns
    -------
    tuple[list[CaseInfo], list[str]]
        Sorted list of complete cases, and list of skipped case IDs.
    """
    labels_dir = source_dir / "labelsTr"
    images_dir = source_dir / "imagesTr"

    if not labels_dir.is_dir():
        print(f"Error: labelsTr directory not found at {labels_dir}", file=sys.stderr)
        sys.exit(1)
    if not images_dir.is_dir():
        print(f"Error: imagesTr directory not found at {images_dir}", file=sys.stderr)
        sys.exit(1)

    suffix = ".nii.gz"
    complete: list[CaseInfo] = []
    skipped: list[str] = []

    # Discover case IDs from label files
    label_files = sorted(labels_dir.glob(f"*{suffix}"))

    for label_path in label_files:
        # Extract case_id: remove .nii.gz suffix
        filename = label_path.name
        if not filename.endswith(suffix):
            continue
        case_id = filename[: -len(suffix)]

        ct_path = images_dir / f"{case_id}_0000{suffix}"
        pet_path = images_dir / f"{case_id}_0001{suffix}"

        if ct_path.exists() and pet_path.exists():
            complete.append(
                CaseInfo(
                    case_id=case_id,
                    ct_path=ct_path.resolve(),
                    pet_path=pet_path.resolve(),
                    label_path=label_path.resolve(),
                )
            )
        else:
            skipped.append(case_id)
            missing = []
            if not ct_path.exists():
                missing.append("CT (_0000)")
            if not pet_path.exists():
                missing.append("PET (_0001)")
            print(
                f"  Skipping '{case_id}': missing {', '.join(missing)}",
                file=sys.stderr,
            )

    return complete, skipped


def generate_dataset_json(num_training: int) -> dict:
    """Generate nnUNet-compatible dataset.json content.

    Parameters
    ----------
    num_training : int
        Number of training cases.

    Returns
    -------
    dict
        Dataset metadata dictionary ready for JSON serialisation.
    """
    return {
        "channel_names": {
            "0": "CT",
            "1": "PET",
        },
        "labels": {
            "background": 0,
            "tumor": 1,
        },
        "numTraining": num_training,
        "file_ending": ".nii.gz",
        "name": "Dataset501_AutoPET2026",
        "reference": "https://autopet-v.grand-challenge.org/",
        "release": "0.1",
        "description": "AutoPET V — Interactive Whole-Body PET/CT Lesion Segmentation",
    }


def create_dataset_structure(
    cases: list[CaseInfo],
    target_dir: Path,
    source_dir: Path,
) -> None:
    """Create nnUNet raw dataset directory with symlinks and dataset.json.

    Creates ``imagesTr/`` and ``labelsTr/`` subdirectories under *target_dir*,
    populates them with symlinks pointing to the resolved absolute source
    paths, and writes a ``dataset.json`` file.

    Parameters
    ----------
    cases : list[CaseInfo]
        Complete training cases to include.
    target_dir : Path
        Destination nnUNet raw dataset directory.
    source_dir : Path
        Original processed data root (used only for logging).
    """
    suffix = ".nii.gz"
    target_images = target_dir / "imagesTr"
    target_labels = target_dir / "labelsTr"

    target_images.mkdir(parents=True, exist_ok=True)
    target_labels.mkdir(parents=True, exist_ok=True)

    for case in cases:
        # Image symlinks
        ct_link = target_images / f"{case.case_id}_0000{suffix}"
        pet_link = target_images / f"{case.case_id}_0001{suffix}"
        label_link = target_labels / f"{case.case_id}{suffix}"

        for link_path, real_path in [
            (ct_link, case.ct_path),
            (pet_link, case.pet_path),
            (label_link, case.label_path),
        ]:
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            link_path.symlink_to(real_path)

    # Write dataset.json
    ds_json = generate_dataset_json(num_training=len(cases))
    json_path = target_dir / "dataset.json"
    json_path.write_text(json.dumps(ds_json, indent=4) + "\n", encoding="utf-8")

    print(f"  dataset.json written to {json_path}")


def main() -> None:
    """Entry point: parse arguments, discover cases, build dataset."""
    # Resolve project root relative to this script
    project_root = Path(__file__).resolve().parent.parent

    dataset_id = os.environ.get("NNUNET_DATASET_ID", "Dataset501_AutoPET2026")

    parser = argparse.ArgumentParser(
        description="Prepare nnUNet raw dataset from processed autoPET data.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=project_root / "data" / "processed" / "nnunet",
        help="Path to processed nnUNet directory (default: data/processed/nnunet)",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=project_root / "data" / "nnunet_raw" / dataset_id,
        help=(
            "Target nnUNet raw dataset directory "
            f"(default: data/nnunet_raw/{dataset_id})"
        ),
    )
    args = parser.parse_args()

    source_dir: Path = args.source.resolve()
    target_dir: Path = args.target.resolve()

    print(f"Source: {source_dir}")
    print(f"Target: {target_dir}")
    print()

    # --- Discover cases ---
    print("Discovering cases...")
    complete_cases, skipped_ids = discover_cases(source_dir)

    total_labels = len(complete_cases) + len(skipped_ids)

    if not complete_cases:
        print("Error: no complete cases found. Aborting.", file=sys.stderr)
        sys.exit(1)

    # --- Create dataset structure ---
    print()
    print("Creating dataset structure...")
    create_dataset_structure(complete_cases, target_dir, source_dir)

    # --- Summary ---
    print()
    print("=" * 60)
    print(f"  Total labels found : {total_labels}")
    print(f"  Complete cases     : {len(complete_cases)}")
    print(f"  Skipped (incomplete): {len(skipped_ids)}")
    print(f"  Target directory   : {target_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
