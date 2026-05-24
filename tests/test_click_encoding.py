import numpy as np

from src.data.click_encoding import (
    compute_edt_sphere,
    encode_clicks_edt,
    place_click,
    simulate_clicks,
)


def test_compute_edt_sphere_has_expected_center_and_boundary():
    sphere = compute_edt_sphere(radius=2)

    assert sphere.shape == (5, 5, 5)
    assert sphere[2, 2, 2] == 1.0
    assert sphere[0, 0, 0] == 0.0
    assert sphere.dtype == np.float32


def test_place_click_at_volume_border_is_clipped_in_bounds():
    interaction_map = np.zeros((5, 5, 5), dtype=np.float32)

    result = place_click((0, 0, 0), interaction_map, radius=2)

    assert result.shape == (5, 5, 5)
    assert result[0, 0, 0] > 0.0
    assert np.all(result >= 0.0)
    assert np.all(result <= 1.0)


def test_encode_and_simulate_clicks_target_error_regions():
    gt = np.zeros((9, 9, 9), dtype=np.uint8)
    pred = np.zeros_like(gt)
    pet = np.zeros_like(gt, dtype=np.float32)

    gt[1:4, 1:4, 1:4] = 1
    pred[5:8, 5:8, 5:8] = 1
    pet[5:8, 5:8, 5:8] = 42.0

    fg_clicks, bg_clicks = simulate_clicks(pred, gt, pet=pet, num_fg=1, num_bg=1)

    assert len(fg_clicks) == 1
    assert len(bg_clicks) == 1
    assert gt[fg_clicks[0]] == 1
    assert pred[bg_clicks[0]] == 1

    pos_edt, neg_edt = encode_clicks_edt(fg_clicks, bg_clicks, gt.shape, radius=2)

    assert pos_edt[fg_clicks[0]] == 1.0
    assert neg_edt[bg_clicks[0]] == 1.0
