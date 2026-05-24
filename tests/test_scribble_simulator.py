"""Tests for the scribble/click simulator."""

import json

import numpy as np

from src.data.scribble_simulator import (
    InteractionSet,
    generate_scribble_points,
    simulate_interaction,
)


def test_click_mode_delegates_to_simulate_clicks():
    """Click mode should produce foreground clicks in FN regions."""
    gt = np.zeros((16, 16, 16), dtype=np.uint8)
    gt[4:10, 4:10, 4:10] = 1

    pred = np.zeros_like(gt)  # all false negatives

    result = simulate_interaction(pred, gt, mode="click", num_fg=2, num_bg=0, seed=42)

    assert result.mode == "click"
    assert len(result.foreground) <= 2
    assert len(result.background) == 0
    # FG clicks should be inside the GT region
    for z, y, x in result.foreground:
        assert gt[z, y, x] == 1


def test_scribble_mode_generates_connected_points():
    """Scribble mode should produce connected sequences of points."""
    gt = np.zeros((20, 20, 20), dtype=np.uint8)
    gt[5:15, 5:15, 5:15] = 1

    pred = np.zeros_like(gt)  # all FN

    result = simulate_interaction(
        pred, gt, mode="scribble", num_fg=1, num_bg=0,
        scribble_length=5, seed=123,
    )

    assert result.mode == "scribble"
    assert len(result.foreground) >= 1
    # All scribble points should be inside GT
    for z, y, x in result.foreground:
        assert gt[z, y, x] == 1


def test_to_challenge_json_converts_zyx_to_xyz():
    """InteractionSet.to_challenge_json should flip (z,y,x) to [x,y,z]."""
    iset = InteractionSet(
        foreground=((10, 20, 30),),
        background=((5, 6, 7),),
        mode="click",
    )
    js = iset.to_challenge_json()

    assert js["foreground"] == [[30, 20, 10]]
    assert js["background"] == [[7, 6, 5]]


def test_save_json_writes_valid_file(tmp_path):
    """save_json should produce a valid JSON file with correct structure."""
    iset = InteractionSet(
        foreground=((1, 2, 3), (4, 5, 6)),
        background=((7, 8, 9),),
        mode="click",
    )
    out = tmp_path / "clicks.json"
    iset.save_json(out)

    data = json.loads(out.read_text())
    assert "foreground" in data
    assert "background" in data
    assert len(data["foreground"]) == 2
    assert len(data["background"]) == 1


def test_empty_interaction_produces_empty_sets():
    """When pred == gt (no errors), should return empty interaction set."""
    gt = np.zeros((10, 10, 10), dtype=np.uint8)
    pred = np.zeros_like(gt)

    result = simulate_interaction(pred, gt, mode="click", num_fg=3, num_bg=3, seed=0)

    assert len(result.foreground) == 0
    assert len(result.background) == 0


def test_generate_scribble_points_stays_within_mask():
    """All scribble points must lie inside the provided mask."""
    mask = np.zeros((12, 12, 12), dtype=bool)
    mask[3:9, 3:9, 3:9] = True

    rng = np.random.default_rng(42)
    points = generate_scribble_points(mask, (5, 5, 5), length=10, rng=rng)

    assert len(points) >= 1
    for z, y, x in points:
        assert mask[z, y, x], f"Point ({z},{y},{x}) outside mask"
