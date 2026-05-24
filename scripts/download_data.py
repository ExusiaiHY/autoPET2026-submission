#!/usr/bin/env python3
"""
Script to download autoPET 2026 Challenge datasets.

Datasets available from:
- fdat: https://fdat.nci.nih.gov/ (merged FDG+PSMA, nnUNet format, 120GB)
- TCIA FDG: https://www.cancerimagingarchive.net/collection/FDG-PET-CT-Lesions/
- TCIA PSMA: https://www.cancerimagingarchive.net/collection/PSMA-PET-CT-Lesions/
- DeepPSMA: Additional PSMA dataset (optional)
- Longitudinal CT: Auxiliary CT data (optional, 54GB)

Usage:
    python scripts/download_data.py --output data/raw --dataset fdat
"""

import argparse
import os
import subprocess
from pathlib import Path
from typing import Optional


def download_with_aria2(url: str, output_path: Path, num_connections: int = 8) -> bool:
    """
    Download file using aria2c for faster downloads.
    
    Args:
        url: Download URL
        output_path: Where to save the file
        num_connections: Number of parallel connections
        
    Returns:
        True if successful
    """
    try:
        cmd = [
            "aria2c",
            "-x", str(num_connections),
            "-s", str(num_connections),
            "-o", str(output_path.name),
            "-d", str(output_path.parent),
            url
        ]
        subprocess.run(cmd, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def download_with_wget(url: str, output_path: Path) -> bool:
    """
    Download file using wget.
    
    Args:
        url: Download URL
        output_path: Where to save the file
        
    Returns:
        True if successful
    """
    try:
        cmd = [
            "wget",
            "-O", str(output_path),
            url
        ]
        subprocess.run(cmd, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def download_fdat(output_dir: Path) -> None:
    """
    Download merged FDG+PSMA dataset from fdat.
    
    Note: Requires registration at https://fdat.nci.nih.gov/
    """
    print("=" * 60)
    print("Downloading autoPET dataset from fdat")
    print("=" * 60)
    print()
    print("⚠️  IMPORTANT: You need to register at https://fdat.nci.nih.gov/")
    print("   and obtain download credentials first.")
    print()
    print("Dataset information:")
    print("  - Size: ~120 GB")
    print("  - Format: NIfTI (nnUNet)")
    print("  - Content: FDG (1,014 studies) + PSMA (597 studies)")
    print()
    print("Manual download steps:")
    print("  1. Visit https://fdat.nci.nih.gov/")
    print("  2. Search for 'autoPET' or navigate to the challenge dataset")
    print("  3. Download the nnUNet-format dataset")
    print("  4. Extract to:", output_dir)
    print()
    print("Expected directory structure after extraction:")
    print("  data/raw/")
    print("  ├── imagesTr/          # CT and PET images")
    print("  ├── labelsTr/          # Lesion masks")
    print("  ├── dataset.json       # nnUNet dataset description")
    print("  ├── splits_final.json  # 5-fold split")
    print("  ├── fdg_metadata.csv   # FDG metadata")
    print("  └── psma_metadata.csv  # PSMA metadata")
    print()


def download_deeppsma(output_dir: Path) -> None:
    """Download DeepPSMA dataset (optional)."""
    print("=" * 60)
    print("Downloading DeepPSMA dataset (optional)")
    print("=" * 60)
    print()
    print("DeepPSMA is an optional auxiliary dataset.")
    print("Visit: https://github.com/boreshisan/deeppsma")
    print()


def download_longitudinal_ct(output_dir: Path) -> None:
    """Download longitudinal CT dataset (optional)."""
    print("=" * 60)
    print("Downloading Longitudinal CT dataset (optional)")
    print("=" * 60)
    print()
    print("This is auxiliary data (54GB) not part of primary evaluation.")
    print("Available from fdat.")
    print()


def verify_download(data_dir: Path) -> bool:
    """
    Verify downloaded data structure.
    
    Args:
        data_dir: Root data directory
        
    Returns:
        True if structure is valid
    """
    print("\nVerifying data structure...")
    
    required_dirs = ["imagesTr", "labelsTr"]
    required_files = ["dataset.json"]
    
    for dir_name in required_dirs:
        dir_path = data_dir / dir_name
        if not dir_path.exists():
            print(f"  ❌ Missing directory: {dir_name}")
            return False
        print(f"  ✓ Found directory: {dir_name}")
    
    for file_name in required_files:
        file_path = data_dir / file_name
        if not file_path.exists():
            print(f"  ⚠ Missing file: {file_name} (optional but recommended)")
        else:
            print(f"  ✓ Found file: {file_name}")
    
    # Count images and labels
    n_images = len(list((data_dir / "imagesTr").glob("*.nii.gz")))
    n_labels = len(list((data_dir / "labelsTr").glob("*.nii.gz")))
    
    print(f"\n  Images: {n_images}")
    print(f"  Labels: {n_labels}")
    
    if n_images == 0 or n_labels == 0:
        print("\n  ❌ No data found!")
        return False
    
    print("\n  ✓ Data structure looks good!")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Download autoPET 2026 Challenge datasets"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw",
        help="Output directory for downloaded data"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["fdat", "deeppsma", "longitudinal_ct", "all"],
        default="fdat",
        help="Which dataset to download"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing download"
    )
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.verify:
        verify_download(output_dir)
        return
    
    print("\n" + "=" * 60)
    print("autoPET 2026 Challenge - Data Download")
    print("=" * 60)
    print()
    
    if args.dataset in ["fdat", "all"]:
        download_fdat(output_dir)
    
    if args.dataset in ["deeppsma", "all"]:
        download_deeppsma(output_dir)
    
    if args.dataset in ["longitudinal_ct", "all"]:
        download_longitudinal_ct(output_dir)
    
    print("\n" + "=" * 60)
    print("Next steps:")
    print("=" * 60)
    print("1. Complete manual download from fdat.nci.nih.gov")
    print("2. Extract data to:", output_dir)
    print("3. Run verification: python scripts/download_data.py --verify")
    print("4. Start data exploration: jupyter notebook notebooks/01_data_exploration.ipynb")
    print()


if __name__ == "__main__":
    main()
