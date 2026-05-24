"""Tests for the predict.py CLI argument parsing and dry-run routing."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.inference.predict import _parse_folds, main, parse_args


# ---------------------------------------------------------------------------
# _parse_folds
# ---------------------------------------------------------------------------


class TestParseFolds:
    def test_single_fold(self) -> None:
        assert _parse_folds("0") == (0,)

    def test_multiple_folds(self) -> None:
        assert _parse_folds("0,1,2") == (0, 1, 2)

    def test_folds_with_spaces(self) -> None:
        assert _parse_folds(" 0 , 1 , 2 ") == (0, 1, 2)

    def test_folds_trailing_comma(self) -> None:
        assert _parse_folds("0,1,") == (0, 1)

    def test_invalid_fold_raises(self) -> None:
        with pytest.raises(ValueError):
            _parse_folds("a,b")


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------


_REQUIRED_ARGS = ["--ct", "ct.mha", "--pet", "pet.mha", "--output", "out.mha"]


class TestParseArgs:
    def test_required_args_only(self) -> None:
        args = parse_args(_REQUIRED_ARGS)
        assert args.ct == "ct.mha"
        assert args.pet == "pet.mha"
        assert args.output == "out.mha"
        assert args.clicks is None
        assert args.checkpoint is None
        assert args.nnunet_model_folder is None
        assert args.nnunet_folds_parsed == (0,)

    def test_nnunet_model_folder(self) -> None:
        args = parse_args([*_REQUIRED_ARGS, "--nnunet-model-folder", "/models/nnunet"])
        assert args.nnunet_model_folder == "/models/nnunet"

    def test_nnunet_folds_default(self) -> None:
        args = parse_args(_REQUIRED_ARGS)
        assert args.nnunet_folds == "0"
        assert args.nnunet_folds_parsed == (0,)

    def test_nnunet_folds_custom(self) -> None:
        args = parse_args([*_REQUIRED_ARGS, "--nnunet-folds", "0,1,2,3,4"])
        assert args.nnunet_folds_parsed == (0, 1, 2, 3, 4)

    def test_checkpoint_flag(self) -> None:
        args = parse_args([*_REQUIRED_ARGS, "--checkpoint", "model.pt"])
        assert args.checkpoint == "model.pt"

    def test_allow_random_init_flag(self) -> None:
        args = parse_args([*_REQUIRED_ARGS, "--allow-random-init"])
        assert args.allow_random_init is True

    def test_dry_run_flag(self) -> None:
        args = parse_args([*_REQUIRED_ARGS, "--dry-run"])
        assert args.dry_run is True

    def test_all_new_flags_together(self) -> None:
        args = parse_args([
            *_REQUIRED_ARGS,
            "--nnunet-model-folder", "/models/nnunet",
            "--nnunet-folds", "0,2,4",
            "--checkpoint", "model.pt",
            "--dry-run",
        ])
        assert args.nnunet_model_folder == "/models/nnunet"
        assert args.nnunet_folds_parsed == (0, 2, 4)
        assert args.checkpoint == "model.pt"
        assert args.dry_run is True


# ---------------------------------------------------------------------------
# dry-run integration (main with --dry-run)
# ---------------------------------------------------------------------------


def _make_dummy_files(tmp: Path) -> dict[str, str]:
    """Create empty .mha stubs and return CLI path args."""
    ct = tmp / "ct.mha"
    pet = tmp / "pet.mha"
    out = tmp / "out.mha"
    ct.touch()
    pet.touch()
    return {
        "ct": str(ct),
        "pet": str(pet),
        "output": str(out),
    }


class TestDryRun:
    def test_dry_run_step_zero_no_clicks(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        paths = _make_dummy_files(tmp_path)
        rc = main([
            "--ct", paths["ct"],
            "--pet", paths["pet"],
            "--output", paths["output"],
            "--dry-run",
        ])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "'step': 0" in captured

    def test_dry_run_step_one_with_clicks(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        paths = _make_dummy_files(tmp_path)
        click_file = tmp_path / "clicks.json"
        click_file.write_text(json.dumps({
            "foreground": [[10, 20, 30]],
            "background": [[40, 50, 60]],
        }))
        rc = main([
            "--ct", paths["ct"],
            "--pet", paths["pet"],
            "--output", paths["output"],
            "--clicks", str(click_file),
            "--dry-run",
        ])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "'step': '1+'" in captured

    def test_dry_run_reports_route_fallback_when_no_nnunet(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Without --nnunet-model-folder, Step 0 should report fallback route."""
        paths = _make_dummy_files(tmp_path)
        rc = main([
            "--ct", paths["ct"],
            "--pet", paths["pet"],
            "--output", paths["output"],
            "--dry-run",
        ])
        assert rc == 0
        captured = capsys.readouterr().out
        # Step 0 without auto predictor => fallback
        assert "fallback" in captured or "interactive" in captured

    def test_dry_run_includes_nnunet_fields(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        paths = _make_dummy_files(tmp_path)
        rc = main([
            "--ct", paths["ct"],
            "--pet", paths["pet"],
            "--output", paths["output"],
            "--nnunet-model-folder", "/some/model",
            "--nnunet-folds", "0,1",
            "--dry-run",
        ])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "nnunet_available" in captured
        assert "/some/model" in captured
        assert "[0, 1]" in captured
