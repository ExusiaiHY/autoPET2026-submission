import numpy as np
import torch

from src.data.transforms import AutoPETTransform


def test_transform_preserves_raw_pet_before_normalization():
    pet = np.arange(64, dtype=np.float32).reshape(4, 4, 4) + 10.0
    sample = {
        "ct": torch.ones((1, 4, 4, 4), dtype=torch.float32) * 100.0,
        "pet": torch.from_numpy(pet).unsqueeze(0),
        "mask": torch.zeros((1, 4, 4, 4), dtype=torch.float32),
        "case_id": "case_001",
    }

    transform = AutoPETTransform(
        patch_size=(4, 4, 4),
        foreground_prob=0.0,
    )

    transformed = transform(sample)

    np.testing.assert_allclose(
        transformed["pet_raw"].squeeze(0).numpy(),
        pet,
    )
    assert not np.allclose(
        transformed["pet"].squeeze(0).numpy(),
        pet,
    )
