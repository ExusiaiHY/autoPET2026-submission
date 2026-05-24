#!/usr/bin/env python3
"""Read-only inventory report for the Longitudinal CT auxiliary dataset.

The script accepts either:
  1. a downloaded zip archive, or
  2. an extracted dataset directory.

It prints a compact human-readable report and can optionally write the same
summary as JSON.  The script is intentionally generic: it does not hard-code a
final case layout for Longitudinal CT and only reports observable structure.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Iterable
from zipfile import BadZipFile, ZipFile


IMAGING_SUFFIXES = (
    ".nii.gz",
    ".nii",
    ".mha",
    ".mhd",
    ".nrrd",
    ".dcm",
)
METADATA_SUFFIXES = (
    ".csv",
    ".json",
    ".tsv",
    ".txt",
    ".xlsx",
    ".xls",
    ".md",
)
TIMEPOINT_KEYWORDS = (
    "baseline",
    "followup",
    "follow-up",
    "follow_up",
    "visit",
    "timepoint",
    "tp1",
    "tp2",
)
TIMEPOINT_PATTERNS = {
    "baseline_long": re.compile(r"baseline", re.IGNORECASE),
    "followup_long": re.compile(r"follow(?:_|-)?up", re.IGNORECASE),
    "BL": re.compile(r"(?:^|[_/])BL(?:[_./]|$)"),
    "FU": re.compile(r"(?:^|[_/])FU(?:[_./]|$)"),
}
CASE_PREFIX_PATTERN = re.compile(r"^([0-9a-f]{10})(?:[._]|$)", re.IGNORECASE)
INPUT_NIFTI_PATTERN = re.compile(
    r"^(?P<cid>[0-9a-f]{10})_(?P<tp>BL|FU)_(?P<kind>img|mask)_(?P<idx>\d+)\.nii\.gz$",
    re.IGNORECASE,
)
INPUT_JSON_PATTERN = re.compile(
    r"^(?P<cid>[0-9a-f]{10})_(?P<tp>BL|FU)_(?P<idx>\d+)\.json$",
    re.IGNORECASE,
)
TARGET_NIFTI_PATTERN = re.compile(
    r"^(?P<cid>[0-9a-f]{10})_(?P<tp>BL|FU)_(?P<kind>mask)_(?P<idx>\d+)\.nii\.gz$",
    re.IGNORECASE,
)


def detect_suffix(name: str) -> str:
    """Return a normalised file suffix with special handling for .nii.gz."""
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    if lower == "dicomdir":
        return "DICOMDIR"
    return Path(lower).suffix or "<no_ext>"


def is_imaging_file(name: str) -> bool:
    """Return True when the filename looks like an imaging asset."""
    lower = name.lower()
    return lower.endswith(IMAGING_SUFFIXES) or lower == "dicomdir"


def is_metadata_file(name: str) -> bool:
    """Return True when the filename looks like a metadata sidecar."""
    return name.lower().endswith(METADATA_SUFFIXES)


def human_size(num_bytes: int) -> str:
    """Format a byte count using binary units."""
    value = float(num_bytes)
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


def summarise_paths(
    file_paths: list[str],
    *,
    total_bytes: int,
    input_type: str,
    source_path: Path,
    split_summary: dict[str, int] | None = None,
    case_manifest: list[dict[str, int | str]] | None = None,
) -> dict:
    """Build a serialisable summary from a list of relative file paths."""
    suffix_counts = Counter(detect_suffix(path) for path in file_paths)
    top_level_entries = sorted(
        {
            PurePosixPath(path).parts[0]
            for path in file_paths
            if PurePosixPath(path).parts
        }
    )
    keyword_hits = {
        keyword: sum(1 for path in file_paths if keyword in path.lower())
        for keyword in TIMEPOINT_KEYWORDS
    }
    timepoint_pattern_hits = {
        name: sum(1 for path in file_paths if pattern.search(path))
        for name, pattern in TIMEPOINT_PATTERNS.items()
    }
    imaging_files = [path for path in file_paths if is_imaging_file(path)]
    metadata_files = [path for path in file_paths if is_metadata_file(path)]
    case_ids = {
        match.group(1)
        for path in file_paths
        if (match := CASE_PREFIX_PATTERN.match(PurePosixPath(path).name))
    }
    category_counts = Counter()
    for path in file_paths:
        parts = PurePosixPath(path).parts
        if not parts:
            continue
        top_level = parts[0]
        filename = parts[-1]
        if top_level == "inputsTr" and filename.endswith(".csv"):
            category_counts["inputsTr_case_csv"] += 1
        elif top_level == "inputsTr" and filename.endswith(".json"):
            category_counts["inputsTr_json"] += 1
        elif top_level == "inputsTr" and "_img_" in filename and is_imaging_file(filename):
            category_counts["inputsTr_img"] += 1
        elif top_level == "inputsTr" and "_mask_" in filename and is_imaging_file(filename):
            category_counts["inputsTr_mask"] += 1
        elif top_level == "targetsTr" and "_mask_" in filename and is_imaging_file(filename):
            category_counts["targetsTr_mask"] += 1

    return {
        "source_path": str(source_path),
        "input_type": input_type,
        "total_files": len(file_paths),
        "total_bytes": total_bytes,
        "top_level_entries": top_level_entries,
        "top_level_entry_count": len(top_level_entries),
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "imaging_file_count": len(imaging_files),
        "metadata_file_count": len(metadata_files),
        "case_count": len(case_ids),
        "sample_case_ids": sorted(case_ids)[:10],
        "category_counts": dict(sorted(category_counts.items())),
        "sample_imaging_files": imaging_files[:10],
        "sample_metadata_files": metadata_files[:10],
        "timepoint_keyword_hits": keyword_hits,
        "timepoint_pattern_hits": timepoint_pattern_hits,
        "split_summary": split_summary or {},
        "case_manifest": case_manifest or [],
        "case_manifest_sample": (case_manifest or [])[:10],
    }


def scan_directory(root: Path) -> dict:
    """Scan an extracted dataset directory."""
    file_paths: list[str] = []
    total_bytes = 0
    split_summary: dict[str, int] | None = None
    split_map: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_path = path.relative_to(root).as_posix()
        file_paths.append(rel_path)
        total_bytes += path.stat().st_size
        if path.name == "data_split.json":
            split_summary, split_map = parse_data_split(path.read_text(encoding="utf-8"))
    case_manifest = build_case_manifest(file_paths, split_map)
    return summarise_paths(
        file_paths,
        total_bytes=total_bytes,
        input_type="directory",
        source_path=root,
        split_summary=split_summary,
        case_manifest=case_manifest,
    )


def scan_zip(zip_path: Path) -> dict:
    """Scan a zip archive without extracting it."""
    try:
        with ZipFile(zip_path) as archive:
            file_paths: list[str] = []
            total_bytes = 0
            split_summary: dict[str, int] | None = None
            split_map: dict[str, str] = {}
            for info in archive.infolist():
                if info.is_dir():
                    continue
                file_paths.append(info.filename)
                total_bytes += info.file_size
                if PurePosixPath(info.filename).name == "data_split.json":
                    split_summary, split_map = parse_data_split(
                        archive.read(info.filename).decode("utf-8")
                    )
    except BadZipFile as exc:
        raise ValueError(f"Invalid zip archive: {exc}") from exc

    case_manifest = build_case_manifest(file_paths, split_map)
    return summarise_paths(
        file_paths,
        total_bytes=total_bytes,
        input_type="zip",
        source_path=zip_path,
        split_summary=split_summary,
        case_manifest=case_manifest,
    )


def parse_data_split(raw_text: str) -> tuple[dict[str, int], dict[str, str]]:
    """Parse data_split.json and return split sizes plus case->split map."""
    try:
        content = json.loads(raw_text)
    except json.JSONDecodeError:
        return {}, {}
    if not isinstance(content, dict):
        return {}, {}
    summary: dict[str, int] = {}
    split_map: dict[str, str] = {}
    for key, value in content.items():
        if isinstance(value, list):
            summary[key] = len(value)
            for case_id in value:
                if isinstance(case_id, str):
                    split_map[case_id] = key
    return dict(sorted(summary.items())), split_map


def build_case_manifest(
    file_paths: list[str],
    split_map: dict[str, str],
) -> list[dict[str, int | str]]:
    """Build a per-case manifest from observed file names."""
    rows: dict[str, Counter[str]] = {}

    def ensure_row(case_id: str) -> Counter[str]:
        if case_id not in rows:
            rows[case_id] = Counter()
        return rows[case_id]

    for path in file_paths:
        parts = PurePosixPath(path).parts
        if not parts:
            continue
        top_level = parts[0]
        filename = parts[-1]

        if top_level == "inputsTr" and filename.endswith(".csv"):
            case_id = filename[:-4]
            ensure_row(case_id)["inputs_csv"] += 1
            continue

        if top_level == "inputsTr":
            if match := INPUT_NIFTI_PATTERN.match(filename):
                row = ensure_row(match["cid"])
                row[f"{match['tp'].upper()}_{match['kind'].lower()}"] += 1
                continue
            if match := INPUT_JSON_PATTERN.match(filename):
                row = ensure_row(match["cid"])
                row[f"{match['tp'].upper()}_json"] += 1
                continue

        if top_level == "targetsTr" and (match := TARGET_NIFTI_PATTERN.match(filename)):
            row = ensure_row(match["cid"])
            row[f"targets_{match['tp'].upper()}_{match['kind'].lower()}"] += 1

    manifest: list[dict[str, int | str]] = []
    for case_id in sorted(rows):
        row = rows[case_id]
        manifest.append(
            {
                "case_id": case_id,
                "split": split_map.get(case_id, "unknown"),
                "inputs_csv": row.get("inputs_csv", 0),
                "BL_img": row.get("BL_img", 0),
                "BL_mask": row.get("BL_mask", 0),
                "BL_json": row.get("BL_json", 0),
                "FU_img": row.get("FU_img", 0),
                "FU_mask": row.get("FU_mask", 0),
                "FU_json": row.get("FU_json", 0),
                "targets_FU_mask": row.get("targets_FU_mask", 0),
            }
        )
    return manifest


def write_case_manifest_csv(rows: list[dict[str, int | str]], output_path: Path) -> None:
    """Write the per-case manifest as CSV."""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_top_counts(counter_dict: dict[str, int], *, limit: int = 8) -> Iterable[str]:
    """Yield compact lines for the most common suffixes."""
    counter = Counter(counter_dict)
    for suffix, count in counter.most_common(limit):
        yield f"  {suffix:<10} {count}"


def print_report(summary: dict) -> None:
    """Render a human-readable report."""
    print(f"Source path    : {summary['source_path']}")
    print(f"Input type     : {summary['input_type']}")
    print(f"Total files    : {summary['total_files']}")
    print(f"Total size     : {human_size(summary['total_bytes'])}")
    print(f"Top-level entries: {summary['top_level_entry_count']}")
    print(f"Imaging files  : {summary['imaging_file_count']}")
    print(f"Metadata files : {summary['metadata_file_count']}")
    print(f"Cases          : {summary['case_count']}")

    if summary["top_level_entries"]:
        print("\nTop-level entries:")
        for entry in summary["top_level_entries"][:10]:
            print(f"  - {entry}")

    if summary["suffix_counts"]:
        print("\nSuffix counts:")
        for line in format_top_counts(summary["suffix_counts"]):
            print(line)

    if summary["category_counts"]:
        print("\nCategory counts:")
        for line in format_top_counts(summary["category_counts"]):
            print(line)

    print("\nTimepoint keyword hits:")
    for keyword, count in summary["timepoint_keyword_hits"].items():
        print(f"  {keyword:<10} {count}")

    print("\nTimepoint pattern hits:")
    for keyword, count in summary["timepoint_pattern_hits"].items():
        print(f"  {keyword:<13} {count}")

    if summary["split_summary"]:
        print("\nSplit summary:")
        for split_name, count in summary["split_summary"].items():
            print(f"  {split_name:<10} {count}")

    if summary["sample_case_ids"]:
        print("\nSample case IDs:")
        for case_id in summary["sample_case_ids"][:5]:
            print(f"  - {case_id}")

    if summary["case_manifest_sample"]:
        print("\nSample case manifest rows:")
        for row in summary["case_manifest_sample"][:3]:
            print(f"  - {row}")

    if summary["sample_imaging_files"]:
        print("\nSample imaging files:")
        for path in summary["sample_imaging_files"][:5]:
            print(f"  - {path}")

    if summary["sample_metadata_files"]:
        print("\nSample metadata files:")
        for path in summary["sample_metadata_files"][:5]:
            print(f"  - {path}")

    if summary["total_files"] == 0:
        print("\nWARN: no files found under the provided path")
    if summary["imaging_file_count"] == 0:
        print("\nWARN: no recognised imaging files were found; inspect manually")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only inventory report for the Longitudinal CT dataset."
    )
    parser.add_argument(
        "--path",
        type=Path,
        required=True,
        help="Path to Longitudinal_CT_v2.zip or an extracted dataset directory",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional path to save the summary as JSON",
    )
    parser.add_argument(
        "--output-case-manifest-csv",
        type=Path,
        help="Optional path to save a per-case manifest as CSV",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_path = args.path.expanduser().resolve()

    if not source_path.exists():
        print(f"ERROR: path does not exist: {source_path}", file=sys.stderr)
        return 1

    if source_path.is_file():
        summary = scan_zip(source_path)
    elif source_path.is_dir():
        summary = scan_directory(source_path)
    else:
        print(f"ERROR: unsupported path type: {source_path}", file=sys.stderr)
        return 1

    print_report(summary)

    if args.output_json:
        output_path = args.output_json.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        print(f"\nJSON summary written to: {output_path}")

    if args.output_case_manifest_csv:
        output_path = args.output_case_manifest_csv.expanduser().resolve()
        write_case_manifest_csv(summary["case_manifest"], output_path)
        print(f"Case manifest CSV written to: {output_path}")

    if summary["total_files"] == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
