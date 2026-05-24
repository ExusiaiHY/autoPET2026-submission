"""Factory helpers for interactive segmentation backbones."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch.nn as nn

from src.models.resenc_l_interactive import ResEncLInteractiveSegModel
from src.models.unet_interactive import InteractiveSegModel


INTERACTIVE_MODEL_DEFAULTS = {
    "unet_interactive": {
        "channels": (32, 64, 128, 256),
        "strides": (2, 2, 2),
        "num_res_units": 2,
    },
    "resenc_l_interactive": {
        "channels": (32, 64, 128, 256, 320, 320),
        "strides": (2, 2, 2, 2, 2),
        "num_res_units": 2,
    },
}


def get_interactive_model_defaults(model_name: str) -> dict[str, Any]:
    if model_name not in INTERACTIVE_MODEL_DEFAULTS:
        supported = ", ".join(sorted(INTERACTIVE_MODEL_DEFAULTS))
        raise ValueError(f"Unsupported interactive model '{model_name}'. Expected one of: {supported}")
    return INTERACTIVE_MODEL_DEFAULTS[model_name]


def _tuple_of_ints(values: Sequence[Any]) -> tuple[int, ...]:
    return tuple(int(v) for v in values)


def resolve_interactive_model_config(
    config: Optional[Mapping[str, Any]] = None,
    *,
    model_name: str = "unet_interactive",
    channels: Optional[Sequence[int]] = None,
    strides: Optional[Sequence[int]] = None,
    num_res_units: Optional[int] = None,
) -> dict[str, Any]:
    config = dict(config or {})
    resolved_name = str(config.get("model_name") or config.get("name") or model_name)
    defaults = get_interactive_model_defaults(resolved_name)

    source_channels = config.get("model_channels")
    if source_channels is None:
        source_channels = config.get("features")
    if source_channels is None:
        source_channels = channels
    if source_channels is None:
        source_channels = defaults["channels"]

    source_strides = config.get("model_strides")
    if source_strides is None:
        source_strides = config.get("strides")
    if source_strides is None:
        source_strides = strides
    if source_strides is None:
        source_strides = defaults["strides"]

    source_num_res_units = config.get("model_num_res_units")
    if source_num_res_units is None:
        source_num_res_units = config.get("num_res_units")
    if source_num_res_units is None:
        source_num_res_units = num_res_units
    if source_num_res_units is None:
        source_num_res_units = defaults["num_res_units"]

    return {
        "model_name": resolved_name,
        "channels": _tuple_of_ints(source_channels),
        "strides": _tuple_of_ints(source_strides),
        "num_res_units": int(source_num_res_units),
    }


def build_interactive_model(
    config: Optional[Mapping[str, Any]] = None,
    *,
    model_name: str = "unet_interactive",
    channels: Optional[Sequence[int]] = None,
    strides: Optional[Sequence[int]] = None,
    num_res_units: Optional[int] = None,
) -> nn.Module:
    resolved = resolve_interactive_model_config(
        config,
        model_name=model_name,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
    )

    if resolved["model_name"] == "unet_interactive":
        return InteractiveSegModel(
            channels=resolved["channels"],
            strides=resolved["strides"],
            num_res_units=resolved["num_res_units"],
        )

    if resolved["model_name"] == "resenc_l_interactive":
        return ResEncLInteractiveSegModel(
            features=resolved["channels"],
            strides=resolved["strides"],
            deep_supervision=False,
        )

    raise AssertionError(f"Unhandled interactive model: {resolved['model_name']}")
