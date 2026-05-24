from pathlib import Path

from src.training.train import load_run_config


def test_load_run_config_resolves_env_and_overrides(monkeypatch):
    monkeypatch.setenv("DATA_ROOT", "./alt_data")
    monkeypatch.setenv("NNUNET_DATASET_ID", "Dataset999_Debug")

    run_config = load_run_config(
        Path("configs/default.yaml"),
        overrides=[
            "device=cpu",
            "training.num_epochs=3",
            "training.batch_size=1",
        ],
    )

    assert run_config.device == "cpu"
    assert run_config.num_epochs == 3
    assert run_config.batch_size == 1
    assert run_config.data_dir.endswith("alt_data/nnunet_raw/Dataset501_AutoPET2026")
    assert run_config.nnunet_dataset_id == "Dataset999_Debug"


def test_load_run_config_supports_resenc_l_model_overrides():
    run_config = load_run_config(
        Path("configs/default.yaml"),
        overrides=[
            "interactive_model.name=resenc_l_interactive",
            "interactive_model.features=[32,64,128,256,320,320]",
            "interactive_model.strides=[2,2,2,2,2]",
        ],
    )

    assert run_config.model_name == "resenc_l_interactive"
    assert run_config.model_channels == (32, 64, 128, 256, 320, 320)
    assert run_config.model_strides == (2, 2, 2, 2, 2)
