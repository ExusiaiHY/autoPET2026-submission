#!/usr/bin/env python3
"""
Generate a unified inventory of all datasets in the project.

Datasets covered:
  1. autoPET V nnUNet (FDG + PSMA)  -> data/nnunet_raw/Dataset501_AutoPET2026/
  2. Longitudinal CT                -> data/longct/
  3. DeepPSMA                       -> data/deeppsma/
  4. Original FDG TCIA (optional)   -> data/fdg-pet-ct-lesions.zip

Usage:
  python scripts/generate_dataset_inventory.py --output outputs/data_reports/dataset_inventory.json
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def count_niftis(directory: Path) -> dict[str, int]:
    """Count .nii.gz files under a directory, grouped by immediate subdir."""
    if not directory.exists():
        return {}
    counts = {}
    for subdir in sorted(directory.iterdir()):
        if subdir.is_dir():
            counts[subdir.name] = len(list(subdir.rglob("*.nii.gz")))
    return counts


def inventory_nnunet(nnunet_dir: Path) -> dict[str, Any]:
    """Inventory the nnUNet-format FDG+PSMA dataset."""
    result: dict[str, Any] = {
        "path": str(nnunet_dir),
        "exists": nnunet_dir.exists(),
    }
    if not nnunet_dir.exists():
        return result

    images_tr = nnunet_dir / "imagesTr"
    labels_tr = nnunet_dir / "labelsTr"
    dataset_json = nnunet_dir / "dataset.json"
    fingerprint_json = nnunet_dir / "dataset_fingerprint.json"
    splits_json = nnunet_dir / "splits_final.json"

    if images_tr.exists():
        fdg_images = sorted(images_tr.glob("fdg_*_0000.nii.gz"))
        psma_images = sorted(images_tr.glob("psma_*_0000.nii.gz"))
        result["imagesTr"] = {
            "total_files": len(list(images_tr.glob("*.nii.gz"))),
            "fdg_cases": len(fdg_images),
            "psma_cases": len(psma_images),
        }
    else:
        result["imagesTr"] = None

    if labels_tr.exists():
        fdg_labels = sorted(labels_tr.glob("fdg_*.nii.gz"))
        psma_labels = sorted(labels_tr.glob("psma_*.nii.gz"))
        result["labelsTr"] = {
            "total_files": len(list(labels_tr.glob("*.nii.gz"))),
            "fdg_labels": len(fdg_labels),
            "psma_labels": len(psma_labels),
        }
    else:
        result["labelsTr"] = None

    # Authoritative counts from dataset.json and splits_final.json
    if dataset_json.exists():
        try:
            import json as _json
            with open(dataset_json, "r", encoding="utf-8") as f:
                dj = _json.load(f)
            result["numTraining"] = dj.get("numTraining")
            result["numTest"] = dj.get("numTest")
            result["dataset_name"] = dj.get("name")
            result["file_ending"] = dj.get("file_ending")
        except Exception:
            pass
    if splits_json.exists():
        try:
            import json as _json
            with open(splits_json, "r", encoding="utf-8") as f:
                sj = _json.load(f)
            result["num_splits"] = len(sj)
            if sj:
                result["split_fold0_train"] = len(sj[0].get("train", []))
                result["split_fold0_val"] = len(sj[0].get("val", []))
        except Exception:
            pass

    result["dataset_json"] = dataset_json.exists()
    result["dataset_fingerprint_json"] = fingerprint_json.exists()
    result["splits_final_json"] = splits_json.exists()

    # metadata CSVs
    fdg_meta = nnunet_dir / "fdg_metadata.csv"
    psma_meta = nnunet_dir / "psma_metadata.csv"
    result["fdg_metadata_csv"] = fdg_meta.exists()
    result["psma_metadata_csv"] = psma_meta.exists()

    return result


def inventory_longct(longct_dir: Path) -> dict[str, Any]:
    """Inventory the Longitudinal CT dataset."""
    result: dict[str, Any] = {
        "path": str(longct_dir),
        "exists": longct_dir.exists(),
    }
    if not longct_dir.exists():
        return result

    inputs_tr = longct_dir / "inputsTr"
    targets_tr = longct_dir / "targetsTr"
    data_split = longct_dir / "data_split.json"

    if inputs_tr.exists():
        nii_files = list(inputs_tr.rglob("*.nii.gz"))
        csv_files = list(inputs_tr.rglob("*.csv"))
        json_files = list(inputs_tr.rglob("*.json"))
        result["inputsTr"] = {
            "nii.gz_count": len(nii_files),
            "csv_count": len(csv_files),
            "json_count": len(json_files),
        }
    else:
        result["inputsTr"] = None

    if targets_tr.exists():
        nii_files = list(targets_tr.rglob("*.nii.gz"))
        result["targetsTr"] = {
            "nii.gz_count": len(nii_files),
        }
    else:
        result["targetsTr"] = None

    result["data_split_json"] = data_split.exists()
    return result


def inventory_deeppsma(deeppsma_dir: Path) -> dict[str, Any]:
    """Inventory the DeepPSMA dataset."""
    result: dict[str, Any] = {
        "path": str(deeppsma_dir),
        "exists": deeppsma_dir.exists(),
    }
    if not deeppsma_dir.exists():
        return result

    # DeepPSMA is organized in batches: 0001-0020, 0021-0040, etc.
    batches = [d for d in sorted(deeppsma_dir.iterdir()) if d.is_dir() and not d.name.endswith(".zip")]
    total_cases = 0
    batch_info = {}
    for batch in batches:
        cases = [d for d in sorted(batch.iterdir()) if d.is_dir() and d.name.startswith("train_")]
        batch_info[batch.name] = len(cases)
        total_cases += len(cases)

    result["batches"] = batch_info
    result["total_cases"] = total_cases
    result["has_psma_fdg_pairs"] = total_cases > 0
    return result


def inventory_raw_fdg_zip(zip_path: Path) -> dict[str, Any]:
    """Inventory the original FDG TCIA zip (if present)."""
    result: dict[str, Any] = {
        "path": str(zip_path),
        "exists": zip_path.exists(),
        "size_bytes": zip_path.stat().st_size if zip_path.exists() else 0,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate unified dataset inventory")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/data_reports/dataset_inventory.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Project data root directory",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    inventory = {
        "data_root": str(data_root.resolve()),
        "datasets": {
            "autopet_v_nnunet": inventory_nnunet(data_root / "nnunet_raw" / "Dataset501_AutoPET2026"),
            "longitudinal_ct": inventory_longct(data_root / "longct"),
            "deeppsma": inventory_deeppsma(data_root / "deeppsma"),
            "original_fdg_tcia_zip": inventory_raw_fdg_zip(data_root / "fdg-pet-ct-lesions.zip"),
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2, ensure_ascii=False)

    print(f"Dataset inventory written to: {output_path}")
    # Print summary
    print("\n=== Dataset Summary ===")
    for name, info in inventory["datasets"].items():
        status = "OK" if info.get("exists") else "MISSING"
        print(f"  [{status}] {name}: {info.get('path', 'N/A')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
