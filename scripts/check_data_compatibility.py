#!/usr/bin/env python3
"""Read-only dataset compatibility check for the 2026-04-20 re-release.

All expectations are PROVISIONAL and may change after the QIBA-aligned
re-release.  Never modifies files or directories.

Usage: python scripts/check_data_compatibility.py [--data-dir PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# PROVISIONAL: all constants below may change after 2026-04-20 re-release
# NOTE: official dataset.json has channel "1" labeled as "CT" — we treat this as a
# known quirk of the source data rather than a fatal error.
EXPECTED_CHANNEL_NAMES = {"0": "CT", "1": "PET"}
ACCEPTED_CHANNEL_NAMES = {"0": "CT", "1": "CT"}
EXPECTED_LABELS = {"background": 0, "tumor": 1}
# Relaxed pattern: fdg_ or psma_ prefix followed by any valid filename chars
CASE_ID_PATTERN = re.compile(r"^(fdg|psma)_[A-Za-z0-9_-]+.*$")
CT_SUFFIX = "_0000.nii.gz"
PET_SUFFIX = "_0001.nii.gz"
LABEL_SUFFIX = ".nii.gz"


def check_directories(data_dir: Path) -> list[str]:
    """Return list of errors for missing required subdirectories."""
    errors: list[str] = []
    for subdir in ("imagesTr", "labelsTr"):
        if not (data_dir / subdir).is_dir():
            errors.append(f"Missing required directory: {data_dir / subdir}")
    return errors


def discover_files(data_dir: Path) -> tuple[set[str], set[str], set[str]]:
    """Discover CT, PET, and label files. Return sets of case IDs per type."""
    images_dir = data_dir / "imagesTr"
    labels_dir = data_dir / "labelsTr"

    ct_ids: set[str] = set()
    pet_ids: set[str] = set()
    label_ids: set[str] = set()

    # PROVISIONAL: naming convention may change after 2026-04-20 re-release
    for f in sorted(images_dir.glob("*.nii.gz")):
        name = f.name
        if name.endswith(CT_SUFFIX):
            ct_ids.add(name[: -len(CT_SUFFIX)])
        elif name.endswith(PET_SUFFIX):
            pet_ids.add(name[: -len(PET_SUFFIX)])

    for f in sorted(labels_dir.glob("*.nii.gz")):
        name = f.name
        if name.endswith(LABEL_SUFFIX):
            label_ids.add(name[: -len(LABEL_SUFFIX)])

    return ct_ids, pet_ids, label_ids


def check_dataset_json(data_dir: Path) -> tuple[list[str], list[str]]:
    """Validate dataset.json. Return (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    json_path = data_dir / "dataset.json"

    if not json_path.is_file():
        warnings.append(f"dataset.json not found at {json_path}")
        return errors, warnings

    try:
        content = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        errors.append(f"Failed to parse dataset.json: {exc}")
        return errors, warnings

    # PROVISIONAL: expected channel_names may change after 2026-04-20 re-release
    channel_names = content.get("channel_names", {})
    if channel_names != EXPECTED_CHANNEL_NAMES:
        if channel_names == ACCEPTED_CHANNEL_NAMES:
            warnings.append(
                f"channel_names has known source-data quirk "
                f"(channel 1 labeled 'CT' instead of 'PET'); accepting anyway"
            )
        else:
            errors.append(
                f"channel_names mismatch: expected {EXPECTED_CHANNEL_NAMES}, "
                f"got {channel_names}"
            )

    # PROVISIONAL: expected labels may change after 2026-04-20 re-release
    labels = content.get("labels", {})
    if labels != EXPECTED_LABELS:
        warnings.append(
            f"labels mismatch: expected {EXPECTED_LABELS}, got {labels}"
        )

    return errors, warnings


def run_checks(data_dir: Path) -> int:
    """Run all checks and print a report. Return exit code (0=ok, 1=severe)."""
    severe = False

    print(f"Data directory: {data_dir}")
    print("=" * 60)

    # --- 1. Directory structure ---
    print("\n[1/5] Directory structure")
    dir_errors = check_directories(data_dir)
    if dir_errors:
        severe = True
        for err in dir_errors:
            print(f"  FAIL  {err}")
        # Cannot continue without directories
        print("\nAborting: required directories are missing.")
        return 1

    print("  OK    imagesTr/ exists")
    print("  OK    labelsTr/ exists")

    # --- 2. File discovery & naming ---
    print("\n[2/5] File naming conventions")
    ct_ids, pet_ids, label_ids = discover_files(data_dir)
    print(f"  CT  files (*_0000.nii.gz): {len(ct_ids)}")
    print(f"  PET files (*_0001.nii.gz): {len(pet_ids)}")
    print(f"  Label files (*.nii.gz)   : {len(label_ids)}")

    # --- 3. Case completeness ---
    print("\n[3/5] Case completeness")
    complete_ids = ct_ids & pet_ids & label_ids
    ct_only = ct_ids - pet_ids - label_ids
    pet_only = pet_ids - ct_ids - label_ids
    label_only = label_ids - ct_ids - pet_ids
    print(f"  Complete cases (CT + PET + label): {len(complete_ids)}")
    if ct_only:
        print(f"  CT-only (missing PET/label)      : {len(ct_only)}")
    if pet_only:
        print(f"  PET-only (missing CT/label)       : {len(pet_only)}")
    if label_only:
        print(f"  Label-only (missing CT/PET)       : {len(label_only)}")
    if not complete_ids:
        severe = True
        print("  FAIL  No complete cases found!")

    # --- 4. Tracer distribution ---
    # PROVISIONAL: tracer prefixes may change after 2026-04-20 re-release
    print("\n[4/5] Tracer distribution (PROVISIONAL naming)")
    fdg_count = sum(1 for cid in complete_ids if cid.startswith("fdg_"))
    psma_count = sum(1 for cid in complete_ids if cid.startswith("psma_"))
    other_count = len(complete_ids) - fdg_count - psma_count
    print(f"  FDG  : {fdg_count}")
    print(f"  PSMA : {psma_count}")
    if other_count:
        print(f"  Other: {other_count}")

    # PROVISIONAL: case ID pattern may change after 2026-04-20 re-release
    unmatched = [cid for cid in sorted(complete_ids) if not CASE_ID_PATTERN.match(cid)]
    if unmatched:
        print(f"  WARN  {len(unmatched)} case IDs do not match expected pattern")
        for cid in unmatched[:5]:
            print(f"         {cid}")
        if len(unmatched) > 5:
            print(f"         ... and {len(unmatched) - 5} more")

    # --- 5. dataset.json ---
    print("\n[5/5] dataset.json validation")
    json_errors, json_warnings = check_dataset_json(data_dir)
    for err in json_errors:
        severe = True
        print(f"  FAIL  {err}")
    for warn in json_warnings:
        print(f"  WARN  {warn}")
    if not json_errors and not json_warnings:
        print("  OK    dataset.json is valid")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Complete cases : {len(complete_ids)}")
    print(f"  Severe issues  : {'YES' if severe else 'none'}")
    print(
        "  NOTE: All expectations are PROVISIONAL and may change "
        "after the 2026-04-20 QIBA-aligned re-release."
    )

    return 1 if severe else 0


def main() -> None:
    """Entry point."""
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Read-only dataset compatibility check.")
    parser.add_argument(
        "--data-dir", type=Path, default=root / "data" / "processed" / "nnunet",
        help="Path to nnUNet data directory (default: data/processed/nnunet)",
    )
    sys.exit(run_checks(parser.parse_args().data_dir.resolve()))


if __name__ == "__main__":
    main()
