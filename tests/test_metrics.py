import numpy as np

from src.utils.metrics import (
    compute_auc,
    compute_ranking_score,
    detection_matching_metric,
    dice_score,
    evaluate_interactive_segmentation,
)


def test_basic_metrics_handle_empty_and_perfect_cases():
    empty = np.zeros((8, 8, 8), dtype=np.uint8)
    lesion = np.zeros_like(empty)
    lesion[2:5, 2:5, 2:5] = 1

    assert dice_score(empty, empty) == 1.0
    assert detection_matching_metric(empty, empty) == 1.0
    assert dice_score(lesion, lesion) == 1.0
    assert detection_matching_metric(lesion, lesion) == 1.0


def test_interactive_evaluation_reports_auc_and_final_scores():
    target = np.zeros((8, 8, 8), dtype=np.uint8)
    target[2:5, 2:5, 2:5] = 1

    step0 = np.zeros_like(target)
    step1 = np.zeros_like(target)
    step1[2:4, 2:4, 2:4] = 1
    step2 = target.copy()

    result = evaluate_interactive_segmentation([step0, step1, step2], target)

    assert result["dice_scores"][0] < result["dice_scores"][-1]
    assert result["dmm_scores"][0] < result["dmm_scores"][-1]
    assert result["final_dice"] == 1.0
    assert result["final_dmm"] == 1.0
    assert result["auc_dice"] == compute_auc(result["dice_scores"])
    assert result["auc_dmm"] == compute_auc(result["dmm_scores"])
    assert compute_ranking_score(result["auc_dice"], result["auc_dmm"]) >= 0.0
