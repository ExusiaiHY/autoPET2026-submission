"""Tests for scripts/check_data_compatibility.py.

Uses tmp_path with synthetic files — no real data needed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent / "scripts" / "check_data_compatibility.py"
)


def _run_script(data_dir: Path) -> subprocess.CompletedProcess[str]:
    """Run the check script and return the completed process."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--data-dir", str(data_dir)],
        capture_output=True,
        text=True,
    )


def _create_case(
    data_dir: Path,
    case_id: str,
    *,
    ct: bool = True,
    pet: bool = True,
    label: bool = True,
) -> None:
    """Create synthetic .nii.gz files for a case."""
    images_dir = data_dir / "imagesTr"
    labels_dir = data_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    if ct:
        (images_dir / f"{case_id}_0000.nii.gz").write_bytes(b"")
    if pet:
        (images_dir / f"{case_id}_0001.nii.gz").write_bytes(b"")
    if label:
        (labels_dir / f"{case_id}.nii.gz").write_bytes(b"")


def _write_dataset_json(data_dir: Path, content: dict) -> None:
    """Write a dataset.json into the data directory."""
    (data_dir / "dataset.json").write_text(
        json.dumps(content, indent=2), encoding="utf-8"
    )


# -- Tests for missing directories ----------------------------------------


class TestMissingDirectories:
    """Script should exit non-zero when required directories are missing."""

    def test_empty_dir_exits_nonzero(self, tmp_path: Path) -> None:
        result = _run_script(tmp_path)
        assert result.returncode != 0
        assert "Missing required directory" in result.stdout

    def test_missing_images_tr(self, tmp_path: Path) -> None:
        (tmp_path / "labelsTr").mkdir()
        result = _run_script(tmp_path)
        assert result.returncode != 0
        assert "imagesTr" in result.stdout

    def test_missing_labels_tr(self, tmp_path: Path) -> None:
        (tmp_path / "imagesTr").mkdir()
        result = _run_script(tmp_path)
        assert result.returncode != 0
        assert "labelsTr" in result.stdout


# -- Tests for correct structure -------------------------------------------


class TestCorrectStructure:
    """Script should exit zero when the structure is valid."""

    def test_single_complete_fdg_case(self, tmp_path: Path) -> None:
        _create_case(tmp_path, "fdg_0001_date-NA-desc-00001")
        _write_dataset_json(
            tmp_path,
            {
                "channel_names": {"0": "CT", "1": "PET"},
                "labels": {"background": 0, "tumor": 1},
                "numTraining": 1,
                "file_ending": ".nii.gz",
            },
        )
        result = _run_script(tmp_path)
        assert result.returncode == 0
        assert "Complete cases (CT + PET + label): 1" in result.stdout
        assert "FDG  : 1" in result.stdout

    def test_mixed_fdg_and_psma_cases(self, tmp_path: Path) -> None:
        _create_case(tmp_path, "fdg_0001_date-NA-desc-00001")
        _create_case(tmp_path, "fdg_0002_date-NA-desc-00002")
        _create_case(tmp_path, "psma_0001_date-NA-desc-00001")
        _write_dataset_json(
            tmp_path,
            {
                "channel_names": {"0": "CT", "1": "PET"},
                "labels": {"background": 0, "tumor": 1},
                "numTraining": 3,
                "file_ending": ".nii.gz",
            },
        )
        result = _run_script(tmp_path)
        assert result.returncode == 0
        assert "Complete cases (CT + PET + label): 3" in result.stdout
        assert "FDG  : 2" in result.stdout
        assert "PSMA : 1" in result.stdout


# -- Tests for incomplete cases --------------------------------------------


class TestIncompleteCases:
    """Script should report incomplete cases but not fail for them alone."""

    def test_missing_pet_still_counts_complete_cases(
        self, tmp_path: Path
    ) -> None:
        _create_case(tmp_path, "fdg_0001_date-NA-desc-00001")
        _create_case(tmp_path, "fdg_0002_date-NA-desc-00002", pet=False)
        _write_dataset_json(
            tmp_path,
            {
                "channel_names": {"0": "CT", "1": "PET"},
                "labels": {"background": 0, "tumor": 1},
                "numTraining": 1,
                "file_ending": ".nii.gz",
            },
        )
        result = _run_script(tmp_path)
        assert result.returncode == 0
        assert "Complete cases (CT + PET + label): 1" in result.stdout

    def test_no_complete_cases_exits_nonzero(self, tmp_path: Path) -> None:
        _create_case(tmp_path, "fdg_0001_date-NA-desc-00001", label=False)
        _write_dataset_json(
            tmp_path,
            {
                "channel_names": {"0": "CT", "1": "PET"},
                "labels": {"background": 0, "tumor": 1},
                "numTraining": 0,
                "file_ending": ".nii.gz",
            },
        )
        result = _run_script(tmp_path)
        assert result.returncode != 0
        assert "No complete cases found" in result.stdout


# -- Tests for dataset.json validation -------------------------------------


class TestDatasetJson:
    """Script should detect wrong channel_names."""

    def test_wrong_channel_names_exits_nonzero(self, tmp_path: Path) -> None:
        _create_case(tmp_path, "fdg_0001_date-NA-desc-00001")
        _write_dataset_json(
            tmp_path,
            {
                "channel_names": {"0": "PET", "1": "CT"},  # swapped
                "labels": {"background": 0, "tumor": 1},
                "numTraining": 1,
                "file_ending": ".nii.gz",
            },
        )
        result = _run_script(tmp_path)
        assert result.returncode != 0
        assert "channel_names mismatch" in result.stdout

    def test_missing_dataset_json_warns_but_passes(
        self, tmp_path: Path
    ) -> None:
        _create_case(tmp_path, "fdg_0001_date-NA-desc-00001")
        result = _run_script(tmp_path)
        assert result.returncode == 0
        assert "dataset.json not found" in result.stdout
