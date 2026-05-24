import numpy as np

from src.inference.clicks import ClickSet
from src.inference.pipeline import InferenceConfig, InferencePipeline


def test_pipeline_builds_zero_interaction_maps_for_step_zero():
    pipeline = InferencePipeline(config=InferenceConfig(click_radius=2))

    pos_edt, neg_edt = pipeline.build_interaction_maps((6, 6, 6), ClickSet())

    assert pos_edt.shape == (6, 6, 6)
    assert neg_edt.shape == (6, 6, 6)
    assert np.count_nonzero(pos_edt) == 0
    assert np.count_nonzero(neg_edt) == 0


def test_pipeline_encodes_clicks_into_step_one_interaction_maps():
    pipeline = InferencePipeline(config=InferenceConfig(click_radius=2))
    clicks = ClickSet(foreground=[(2, 2, 2)], background=[(4, 4, 4)])

    pos_edt, neg_edt = pipeline.build_interaction_maps((7, 7, 7), clicks)

    assert pos_edt[2, 2, 2] == 1.0
    assert neg_edt[4, 4, 4] == 1.0


def test_pipeline_prepare_inputs_stacks_modalities_and_click_channels():
    pipeline = InferencePipeline(config=InferenceConfig(click_radius=2))
    ct = np.ones((5, 5, 5), dtype=np.float32)
    pet = np.full((5, 5, 5), 2.0, dtype=np.float32)
    clicks = ClickSet(foreground=[(2, 2, 2)])

    model_input = pipeline.prepare_model_input(ct, pet, clicks)

    assert model_input.shape == (4, 5, 5, 5)
    assert np.allclose(model_input[0], 1.0)
    assert np.allclose(model_input[1], 2.0)
    assert model_input[2, 2, 2, 2] == 1.0
    assert np.count_nonzero(model_input[3]) == 0
