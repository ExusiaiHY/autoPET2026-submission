import numpy as np

from src.inference.postprocess import remove_small_components


def test_remove_small_components_filters_tiny_islands():
    mask = np.zeros((6, 6, 6), dtype=np.uint8)
    mask[0, 0, 0] = 1
    mask[2:5, 2:5, 2:5] = 1

    filtered = remove_small_components(mask, min_component_size=4)

    assert filtered[0, 0, 0] == 0
    assert filtered[3, 3, 3] == 1
