#!/usr/bin/env python3
"""Validate the local nnU-Net v2 installation and path configuration."""

from importlib import metadata
import os
from pathlib import Path
import shutil
import sys


def main() -> int:
    print(f"Python executable: {sys.executable}")
    try:
        version = metadata.version("nnunetv2")
    except metadata.PackageNotFoundError:
        print("nnunetv2 is not installed in the current interpreter.")
        return 1

    print(f"nnunetv2 version: {version}")

    env_names = ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
    missing_paths = []
    for name in env_names:
        value = os.environ.get(name, "")
        path = Path(value).expanduser() if value else None
        exists = bool(path and path.is_dir())
        status = "ok" if exists else "missing"
        print(f"{name}: {value or '<unset>'} [{status}]")
        if not exists:
            missing_paths.append(name)

    cli_names = (
        "nnUNetv2_plan_and_preprocess",
        "nnUNetv2_train",
        "nnUNetv2_predict",
    )
    missing_clis = []
    for cli_name in cli_names:
        location = shutil.which(cli_name)
        status = location or "missing"
        print(f"{cli_name}: {status}")
        if location is None:
            missing_clis.append(cli_name)

    if missing_paths or missing_clis:
        print("nnU-Net v2 setup is incomplete.")
        return 1

    print("nnU-Net v2 setup looks good.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
