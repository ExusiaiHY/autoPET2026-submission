"""Core inference pipeline orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Tuple

import numpy as np

from src.data.click_encoding import encode_clicks_edt
from src.inference.clicks import ClickSet, load_clicks
from src.inference.io import read_mha, write_mask_mha
from src.inference.postprocess import postprocess_mask


@dataclass
class InferenceConfig:
    """Resolved inference-time settings."""

    click_radius: int = 2
    coordinate_order: str = "xyz"
    probability_threshold: float = 0.5
    min_component_size: int = 0
    device: str = "cpu"


@dataclass
class InferenceRequest:
    """One challenge inference request."""

    ct_path: Path
    pet_path: Path
    output_path: Path
    click_path: Optional[Path] = None
    clicks: Optional[ClickSet] = None
    metadata: Optional[dict] = None

    @property
    def is_step_zero(self) -> bool:
        return not self.resolved_clicks.has_clicks

    @property
    def resolved_clicks(self) -> ClickSet:
        return self.clicks or ClickSet()

    @classmethod
    def from_paths(
        cls,
        ct_path: Path,
        pet_path: Path,
        output_path: Path,
        click_path: Optional[Path] = None,
        coordinate_order: str = "xyz",
    ) -> "InferenceRequest":
        clicks = load_clicks(click_path, coordinate_order=coordinate_order) if click_path else ClickSet()
        return cls(
            ct_path=Path(ct_path),
            pet_path=Path(pet_path),
            output_path=Path(output_path),
            click_path=Path(click_path) if click_path else None,
            clicks=clicks,
        )


class Predictor(Protocol):
    """Predictor abstraction so the pipeline can stay model-agnostic."""

    def predict(self, model_input: np.ndarray, request: InferenceRequest) -> np.ndarray:
        ...


class InferencePipeline:
    """Build interaction channels, call the predictor, and export masks."""

    def __init__(
        self,
        config: Optional[InferenceConfig] = None,
        predictor: Optional[Predictor] = None,
        *,
        auto_predictor: Optional[Predictor] = None,
        interactive_predictor: Optional[Predictor] = None,
    ):
        self.config = config or InferenceConfig()
        self.predictor = predictor
        self.auto_predictor = auto_predictor
        self.interactive_predictor = interactive_predictor

    def build_interaction_maps(
        self,
        volume_shape: Tuple[int, int, int],
        clicks: ClickSet,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not clicks.has_clicks:
            zeros = np.zeros(volume_shape, dtype=np.float32)
            return zeros, zeros.copy()
        return encode_clicks_edt(
            clicks.foreground,
            clicks.background,
            volume_shape=volume_shape,
            radius=self.config.click_radius,
        )

    def prepare_model_input(self, ct: np.ndarray, pet: np.ndarray, clicks: ClickSet) -> np.ndarray:
        pos_edt, neg_edt = self.build_interaction_maps(ct.shape, clicks)
        return np.stack(
            [
                ct.astype(np.float32, copy=False),
                pet.astype(np.float32, copy=False),
                pos_edt,
                neg_edt,
            ],
            axis=0,
        )

    def _select_predictor(self, request: InferenceRequest) -> Predictor:
        """Route to the appropriate predictor based on request type."""
        if request.is_step_zero and self.auto_predictor is not None:
            return self.auto_predictor
        if not request.is_step_zero and self.interactive_predictor is not None:
            return self.interactive_predictor
        if self.predictor is not None:
            return self.predictor
        raise RuntimeError("InferencePipeline requires a predictor to run predictions")

    def predict_volume(self, ct: np.ndarray, pet: np.ndarray, request: InferenceRequest) -> np.ndarray:
        selected = self._select_predictor(request)
        model_input = self.prepare_model_input(ct, pet, request.resolved_clicks)
        prediction = selected.predict(model_input, request)
        return postprocess_mask(
            prediction,
            threshold=self.config.probability_threshold,
            min_component_size=self.config.min_component_size,
        )

    def run(self, request: InferenceRequest) -> np.ndarray:
        ct = read_mha(request.ct_path)
        pet = read_mha(request.pet_path)

        # Populate request metadata with real spatial geometry from the CT
        # so that downstream predictors (e.g. nnUNet) can use actual spacing.
        if request.metadata is None:
            request.metadata = {}
        request.metadata.setdefault("spacing", list(ct.spacing))
        request.metadata.setdefault("origin", list(ct.origin))
        request.metadata.setdefault("direction", list(ct.direction))

        prediction = self.predict_volume(ct.array, pet.array, request)
        write_mask_mha(prediction, ct.image, request.output_path)
        return prediction
