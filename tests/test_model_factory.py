import torch

from src.training.trainer import TrainingRunConfig, build_model


def test_build_model_supports_resenc_l_forward():
    run_config = TrainingRunConfig(
        experiment_name="resenc_test",
        data_dir="data/processed/nnunet",
        nnunet_dataset_id="Dataset501_AutoPET2026",
        model_name="resenc_l_interactive",
        model_channels=(8, 16, 24, 32, 40, 40),
        model_strides=(2, 2, 2, 2, 2),
    )

    model = build_model(run_config)
    model.eval()
    logits = model(
        torch.zeros(1, 1, 64, 64, 64),
        torch.zeros(1, 1, 64, 64, 64),
        torch.zeros(1, 1, 64, 64, 64),
        torch.zeros(1, 1, 64, 64, 64),
    )

    assert logits.shape == (1, 2, 64, 64, 64)
