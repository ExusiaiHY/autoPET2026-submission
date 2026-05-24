"""Tests for scripts/check_longitudinal_ct_inventory.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile


SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "check_longitudinal_ct_inventory.py"
)


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
    )


def test_directory_inventory_reports_imaging_and_metadata(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "longct"
    (dataset_dir / "inputsTr").mkdir(parents=True)
    (dataset_dir / "targetsTr").mkdir(parents=True)
    (dataset_dir / "inputsTr" / "0123456789.csv").write_text(
        "case_id\n0123456789\n", encoding="utf-8"
    )
    (dataset_dir / "inputsTr" / "0123456789_BL_00.json").write_text(
        '{"phase":"BL"}', encoding="utf-8"
    )
    (dataset_dir / "inputsTr" / "0123456789_FU_00.json").write_text(
        '{"phase":"FU"}', encoding="utf-8"
    )
    (dataset_dir / "inputsTr" / "0123456789_BL_img_00.nii.gz").write_bytes(b"ct0")
    (dataset_dir / "inputsTr" / "0123456789_BL_mask_00.nii.gz").write_bytes(b"mask0")
    (dataset_dir / "inputsTr" / "0123456789_FU_img_00.nii.gz").write_bytes(b"ct1")
    (dataset_dir / "targetsTr" / "0123456789_FU_mask_00.nii.gz").write_bytes(b"target1")
    (dataset_dir / "data_split.json").write_text(
        json.dumps({"train": ["0123456789"], "val": [], "test": []}),
        encoding="utf-8",
    )

    output_json = tmp_path / "summary.json"
    manifest_csv = tmp_path / "manifest.csv"
    result = _run_script(
        "--path",
        str(dataset_dir),
        "--output-json",
        str(output_json),
        "--output-case-manifest-csv",
        str(manifest_csv),
    )

    assert result.returncode == 0
    assert "Input type     : directory" in result.stdout
    assert "Imaging files  : 4" in result.stdout
    assert "Metadata files : 4" in result.stdout
    assert "Cases          : 1" in result.stdout
    assert "Split summary:" in result.stdout
    assert output_json.is_file()
    assert manifest_csv.is_file()
    manifest_text = manifest_csv.read_text(encoding="utf-8")
    assert "case_id,split,inputs_csv,BL_img,BL_mask,BL_json,FU_img,FU_mask,FU_json,targets_FU_mask" in manifest_text
    assert "0123456789,train,1,1,1,1,1,0,1,1" in manifest_text

    content = json.loads(output_json.read_text(encoding="utf-8"))
    assert content["imaging_file_count"] == 4
    assert content["metadata_file_count"] == 4
    assert content["case_count"] == 1
    assert content["timepoint_pattern_hits"]["BL"] == 3
    assert content["timepoint_pattern_hits"]["FU"] == 3
    assert content["category_counts"]["inputsTr_img"] == 2
    assert content["category_counts"]["inputsTr_mask"] == 1
    assert content["category_counts"]["targetsTr_mask"] == 1
    assert content["split_summary"]["train"] == 1
    assert content["case_manifest"][0]["case_id"] == "0123456789"


def test_zip_inventory_reports_zip_input(tmp_path: Path) -> None:
    zip_path = tmp_path / "Longitudinal_CT_v2.zip"
    with ZipFile(zip_path, "w") as archive:
        archive.writestr("data_split.json", json.dumps({"train": ["0123456789"]}))
        archive.writestr("inputsTr/0123456789.csv", "case_id\n0123456789\n")
        archive.writestr("inputsTr/0123456789_BL_00.json", '{"phase":"BL"}')
        archive.writestr("inputsTr/0123456789_FU_00.json", '{"phase":"FU"}')
        archive.writestr("inputsTr/0123456789_BL_img_00.nii.gz", b"ct0")
        archive.writestr("inputsTr/0123456789_BL_mask_00.nii.gz", b"mask0")
        archive.writestr("inputsTr/0123456789_FU_img_00.nii.gz", b"ct1")
        archive.writestr("targetsTr/0123456789_FU_mask_00.nii.gz", b"target1")

    result = _run_script("--path", str(zip_path))

    assert result.returncode == 0
    assert "Input type     : zip" in result.stdout
    assert "Imaging files  : 4" in result.stdout
    assert "Metadata files : 4" in result.stdout
    assert "train      1" in result.stdout
    assert "0123456789" in result.stdout


def test_missing_path_exits_nonzero(tmp_path: Path) -> None:
    result = _run_script("--path", str(tmp_path / "missing"))

    assert result.returncode != 0
    assert "path does not exist" in result.stderr


def test_empty_directory_exits_nonzero(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_longct"
    empty_dir.mkdir()

    result = _run_script("--path", str(empty_dir))

    assert result.returncode != 0
    assert "WARN: no files found" in result.stdout
