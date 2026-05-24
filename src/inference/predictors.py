"""Model predictor adapters for inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from src.inference.pipeline import InferenceRequest
from src.models.factory import build_interactive_model, resolve_interactive_model_config


def extract_model_state_dict(checkpoint: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Extract a model state_dict from common checkpoint formats."""
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
        return checkpoint
    raise ValueError("Checkpoint does not contain a recognizable model state_dict")


def extract_model_config(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve model construction kwargs from checkpoint metadata."""
    raw_run_config = checkpoint.get("run_config", {})
    if raw_run_config is not None and not isinstance(raw_run_config, dict):
        raise ValueError("Checkpoint run_config must be a dict when present")
    return resolve_interactive_model_config(raw_run_config)


class NnUNetAutoPredictor:
    """Step 0 predictor using nnUNet for automatic segmentation (no clicks)."""

    def __init__(self, model_folder: Path, folds: tuple = (0,), device: str = "cpu"):
        self._model_folder = model_folder
        self._folds = folds
        self._device = device
        self._predictor = None  # lazy init

    @staticmethod
    def is_available() -> bool:
        """Check if nnunetv2 is installed."""
        try:
            import importlib
            importlib.import_module("nnunetv2")
            return True
        except ImportError:
            return False

    def _ensure_initialized(self) -> None:
        """Lazy-initialize the nnUNet predictor on first use."""
        if self._predictor is not None:
            return
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        self._predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_mirroring=True,
            device=torch.device(self._device),
        )
        self._predictor.initialize_from_trained_model_folder(
            str(self._model_folder),
            use_folds=self._folds,
        )

    @torch.no_grad()
    def predict(self, model_input: np.ndarray, request: InferenceRequest) -> np.ndarray:
        """Run nnUNet prediction using only CT and PET channels (ignoring EDT channels)."""
        self._ensure_initialized()
        # model_input shape: [4, D, H, W], use only channels 0-1 (CT, PET)
        ct_pet = model_input[:2]  # [2, D, H, W]

        # PROVISIONAL: Use real spacing from request metadata when available.
        # Falls back to [1.0, 1.0, 1.0] if metadata is absent (e.g. unit tests
        # or callers that bypass InferencePipeline.run()).
        # TODO: validate that nnUNet resampling behaves correctly with real
        # patient spacing once end-to-end inference is tested on GPU.
        fallback_spacing = [1.0, 1.0, 1.0]
        if request.metadata and "spacing" in request.metadata:
            spacing = list(request.metadata["spacing"])
        else:
            spacing = fallback_spacing
        properties = {"spacing": spacing}

        prediction = self._predictor.predict_single_npy_array(
            ct_pet, properties, None, None, False
        )
        # nnUNet returns segmentation array directly
        if prediction.ndim == 4:
            # Softmax output: take foreground channel probability
            return prediction[1].astype(np.float32)
        return (prediction > 0).astype(np.float32)


class TorchInteractivePredictor:
    """Run an InteractiveSegModel-like PyTorch module on a stacked 4-channel volume."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cpu",
        checkpoint_path: Optional[Path] = None,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        device: str = "cpu",
        model_name: str = "unet_interactive",
        channels=None,
        strides=None,
        num_res_units: Optional[int] = None,
    ) -> "TorchInteractivePredictor":
        checkpoint = torch.load(checkpoint_path, map_location=torch.device(device))
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Unsupported checkpoint type: {type(checkpoint)!r}")
        model_config = resolve_interactive_model_config(
            checkpoint.get("run_config") if isinstance(checkpoint.get("run_config"), dict) else None,
            model_name=model_name,
            channels=channels,
            strides=strides,
            num_res_units=num_res_units,
        )
        model = build_interactive_model(
            model_name=model_config["model_name"],
            channels=model_config["channels"],
            strides=model_config["strides"],
            num_res_units=model_config["num_res_units"],
        )
        predictor = cls(model=model, device=device)
        predictor.model.load_state_dict(extract_model_state_dict(checkpoint))
        predictor.model.eval()
        return predictor

    @classmethod
    def random_initialized(
        cls,
        device: str = "cpu",
        model_name: str = "unet_interactive",
        channels=None,
        strides=None,
        num_res_units: Optional[int] = None,
    ) -> "TorchInteractivePredictor":
        model_config = resolve_interactive_model_config(
            None,
            model_name=model_name,
            channels=channels,
            strides=strides,
            num_res_units=num_res_units,
        )
        model = build_interactive_model(
            model_name=model_config["model_name"],
            channels=model_config["channels"],
            strides=model_config["strides"],
            num_res_units=model_config["num_res_units"],
        )
        return cls(model=model, device=device)

    def load_checkpoint(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Unsupported checkpoint type: {type(checkpoint)!r}")
        self.model.load_state_dict(extract_model_state_dict(checkpoint))

    @torch.no_grad()
    def predict(self, model_input: np.ndarray, request: InferenceRequest) -> np.ndarray:
        if model_input.ndim != 4 or model_input.shape[0] != 4:
            raise ValueError(f"Expected model_input shape [4, D, H, W], got {model_input.shape}")

        tensor = torch.from_numpy(model_input.astype(np.float32, copy=False)).unsqueeze(0).to(self.device)
        ct = tensor[:, 0:1]
        pet = tensor[:, 1:2]
        pos_edt = tensor[:, 2:3]
        neg_edt = tensor[:, 3:4]

        output = self.model(ct, pet, pos_edt, neg_edt)
        probability = self._foreground_probability(output)
        return probability.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)

    @staticmethod
    def _foreground_probability(output: torch.Tensor) -> torch.Tensor:
        if output.ndim == 4:
            output = output.unsqueeze(1)
        if output.ndim != 5:
            raise ValueError(f"Expected model output [B, C, D, H, W], got {tuple(output.shape)}")
        if output.shape[1] == 1:
            return torch.sigmoid(output)
        if output.shape[1] >= 2:
            return torch.softmax(output, dim=1)[:, 1:2]
        raise ValueError(f"Model output must have at least one channel, got {tuple(output.shape)}")
