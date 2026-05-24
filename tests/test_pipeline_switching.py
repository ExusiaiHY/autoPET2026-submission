"""Tests for Step 0 / Step 1+ predictor routing in InferencePipeline."""

from pathlib import Path

import numpy as np
import pytest

from src.inference.clicks import ClickSet
from src.inference.pipeline import InferenceConfig, InferencePipeline, InferenceRequest


class _ConstantPredictor:
    """Test double that returns a constant value for every voxel."""

    def __init__(self, fill_value: float):
        self._fill = fill_value

    def predict(self, model_input: np.ndarray, request: InferenceRequest) -> np.ndarray:
        shape = model_input.shape[1:]  # drop channel dim
        return np.full(shape, self._fill, dtype=np.float32)


def _make_request(has_clicks: bool) -> InferenceRequest:
    clicks = ClickSet(foreground=[(2, 2, 2)]) if has_clicks else ClickSet()
    return InferenceRequest(
        ct_path=Path("/tmp/ct.mha"),
        pet_path=Path("/tmp/pet.mha"),
        output_path=Path("/tmp/out.mha"),
        clicks=clicks,
    )


def test_step_zero_routes_to_auto_predictor():
    """Step 0 (no clicks) should use auto_predictor when available."""
    auto = _ConstantPredictor(fill_value=1.0)
    interactive = _ConstantPredictor(fill_value=0.0)

    pipeline = InferencePipeline(
        config=InferenceConfig(probability_threshold=0.5),
        auto_predictor=auto,
        interactive_predictor=interactive,
    )

    ct = np.zeros((8, 8, 8), dtype=np.float32)
    pet = np.zeros((8, 8, 8), dtype=np.float32)
    request = _make_request(has_clicks=False)

    result = pipeline.predict_volume(ct, pet, request)

    # auto returns 1.0 → above threshold → all ones
    assert result.sum() > 0, "Step 0 should have used auto_predictor (fill=1.0)"


def test_step_one_routes_to_interactive_predictor():
    """Step 1+ (with clicks) should use interactive_predictor when available."""
    auto = _ConstantPredictor(fill_value=1.0)
    interactive = _ConstantPredictor(fill_value=0.0)

    pipeline = InferencePipeline(
        config=InferenceConfig(probability_threshold=0.5),
        auto_predictor=auto,
        interactive_predictor=interactive,
    )

    ct = np.zeros((8, 8, 8), dtype=np.float32)
    pet = np.zeros((8, 8, 8), dtype=np.float32)
    request = _make_request(has_clicks=True)

    result = pipeline.predict_volume(ct, pet, request)

    # interactive returns 0.0 → below threshold → all zeros
    assert result.sum() == 0, "Step 1+ should have used interactive_predictor (fill=0.0)"


def test_single_predictor_backward_compatibility():
    """Old-style single predictor= usage should still work."""
    single = _ConstantPredictor(fill_value=1.0)

    pipeline = InferencePipeline(
        config=InferenceConfig(probability_threshold=0.5),
        predictor=single,
    )

    ct = np.zeros((8, 8, 8), dtype=np.float32)
    pet = np.zeros((8, 8, 8), dtype=np.float32)

    # Should work for both step 0 and step 1+
    for has_clicks in (False, True):
        request = _make_request(has_clicks=has_clicks)
        result = pipeline.predict_volume(ct, pet, request)
        assert result.sum() > 0


def test_no_predictor_raises_runtime_error():
    """Pipeline with no predictors at all should raise on predict."""
    pipeline = InferencePipeline(config=InferenceConfig())

    ct = np.zeros((8, 8, 8), dtype=np.float32)
    pet = np.zeros((8, 8, 8), dtype=np.float32)
    request = _make_request(has_clicks=False)

    with pytest.raises(RuntimeError, match="requires a predictor"):
        pipeline.predict_volume(ct, pet, request)
