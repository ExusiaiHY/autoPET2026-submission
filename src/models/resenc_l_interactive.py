"""Residual-encoder interactive segmentation model."""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn

try:
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    from dynamic_network_architectures.building_blocks.residual import BasicBlockD
    _RESENC_IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover - covered by runtime error path
    ResidualEncoderUNet = None  # type: ignore[assignment]
    BasicBlockD = None  # type: ignore[assignment]
    _RESENC_IMPORT_ERROR = exc


StageSpec = Union[int, Sequence[int]]


def _as_3tuple(value: StageSpec) -> Tuple[int, int, int]:
    if isinstance(value, int):
        return (value, value, value)
    items = tuple(int(v) for v in value)
    if len(items) != 3:
        raise ValueError(f"Expected a 3D stage spec, got {value!r}")
    return items


class ResEncLInteractiveSegModel(nn.Module):
    """4-channel wrapper around dynamic-network-architectures ResidualEncoderUNet."""

    DEFAULT_FEATURES = (32, 64, 128, 256, 320, 320)
    DEFAULT_STRIDES = (2, 2, 2, 2, 2)
    DEFAULT_BLOCKS_PER_STAGE = (1, 3, 4, 6, 6, 6)
    DEFAULT_DECODER_CONVS = (1, 1, 1, 1, 1)

    def __init__(
        self,
        features: Sequence[int] = DEFAULT_FEATURES,
        strides: Sequence[StageSpec] = DEFAULT_STRIDES,
        deep_supervision: bool = False,
    ) -> None:
        super().__init__()
        if _RESENC_IMPORT_ERROR is not None:
            raise ImportError(
                "resenc_l_interactive requires dynamic_network_architectures/nnunetv2 to be installed"
            ) from _RESENC_IMPORT_ERROR
        if deep_supervision:
            raise ValueError("deep_supervision=True is not supported by the current training/inference stack")

        features = tuple(int(v) for v in features)
        if len(features) != len(self.DEFAULT_FEATURES):
            raise ValueError(
                f"resenc_l_interactive expects {len(self.DEFAULT_FEATURES)} feature stages, got {len(features)}"
            )

        strides = tuple(_as_3tuple(v) for v in strides)
        if len(strides) != len(features) - 1:
            raise ValueError(f"Expected {len(features) - 1} downsampling strides, got {len(strides)}")

        kernel_sizes = tuple((3, 3, 3) for _ in features)
        stage_strides = ((1, 1, 1),) + strides

        self.network = ResidualEncoderUNet(
            input_channels=4,
            n_stages=len(features),
            features_per_stage=features,
            conv_op=torch.nn.Conv3d,
            kernel_sizes=kernel_sizes,
            strides=stage_strides,
            n_blocks_per_stage=self.DEFAULT_BLOCKS_PER_STAGE,
            num_classes=2,
            n_conv_per_stage_decoder=self.DEFAULT_DECODER_CONVS,
            conv_bias=True,
            norm_op=torch.nn.InstanceNorm3d,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            nonlin=torch.nn.LeakyReLU,
            nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
            deep_supervision=False,
            block=BasicBlockD,
        )

    def forward(
        self,
        ct: torch.Tensor,
        pet: torch.Tensor,
        pos_edt: torch.Tensor,
        neg_edt: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([ct, pet, pos_edt, neg_edt], dim=1)
        return self.network(x)
