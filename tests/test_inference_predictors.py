import numpy as np
import torch

from src.inference.clicks import ClickSet
from src.inference.pipeline import InferenceRequest
from src.inference.predictors import TorchInteractivePredictor, extract_model_state_dict
from src.training.trainer import TrainingRunConfig, build_model


class FakeInteractiveModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_shapes = None

    def forward(self, ct, pet, pos_edt, neg_edt):
        self.seen_shapes = (ct.shape, pet.shape, pos_edt.shape, neg_edt.shape)
        background_logits = torch.zeros_like(ct)
        foreground_logits = torch.ones_like(ct) * 10.0
        return torch.cat([background_logits, foreground_logits], dim=1)


def test_torch_interactive_predictor_splits_stacked_input_and_returns_foreground_probability(tmp_path):
    model = FakeInteractiveModel()
    predictor = TorchInteractivePredictor(model=model, device="cpu")
    model_input = np.zeros((4, 3, 4, 5), dtype=np.float32)
    request = InferenceRequest(
        ct_path=tmp_path / "ct.mha",
        pet_path=tmp_path / "pet.mha",
        output_path=tmp_path / "mask.mha",
        clicks=ClickSet(),
    )

    prediction = predictor.predict(model_input, request)

    assert model.seen_shapes == (
        torch.Size([1, 1, 3, 4, 5]),
        torch.Size([1, 1, 3, 4, 5]),
        torch.Size([1, 1, 3, 4, 5]),
        torch.Size([1, 1, 3, 4, 5]),
    )
    assert prediction.shape == (3, 4, 5)
    assert prediction.dtype == np.float32
    assert prediction.min() > 0.99


def test_extract_model_state_dict_supports_training_checkpoint_format():
    raw_state = {"layer.weight": torch.tensor([1.0])}
    checkpoint = {"epoch": 3, "model_state_dict": raw_state}

    assert extract_model_state_dict(checkpoint) == raw_state


def test_torch_interactive_predictor_from_checkpoint_uses_checkpoint_model_config(tmp_path):
    run_config = TrainingRunConfig(
        experiment_name="resenc_ckpt",
        data_dir="data/processed/nnunet",
        nnunet_dataset_id="Dataset501_AutoPET2026",
        model_name="resenc_l_interactive",
        model_channels=(8, 16, 24, 32, 40, 40),
        model_strides=(2, 2, 2, 2, 2),
    )
    model = build_model(run_config)
    checkpoint_path = tmp_path / "resenc_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "run_config": run_config.to_dict(),
        },
        checkpoint_path,
    )

    predictor = TorchInteractivePredictor.from_checkpoint(checkpoint_path, device="cpu")
    model_input = np.zeros((4, 64, 64, 64), dtype=np.float32)
    request = InferenceRequest(
        ct_path=tmp_path / "ct.mha",
        pet_path=tmp_path / "pet.mha",
        output_path=tmp_path / "mask.mha",
        clicks=ClickSet(),
    )

    prediction = predictor.predict(model_input, request)

    assert prediction.shape == (64, 64, 64)
    assert prediction.dtype == np.float32
