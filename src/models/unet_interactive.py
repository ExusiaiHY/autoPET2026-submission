"""
Lightweight interactive segmentation model for autoPET micro-training.

4-channel input: [CT, PET, pos_EDT, neg_EDT] → 2-class output [background, lesion].
Uses MONAI UNet as backbone.
"""

import torch
import torch.nn as nn
from monai.networks.nets import UNet


class InteractiveSegModel(nn.Module):
    """
    Interactive segmentation model wrapping MONAI UNet.

    Input: ct [B,1,D,H,W], pet [B,1,D,H,W], pos_edt [B,1,D,H,W], neg_edt [B,1,D,H,W]
    Output: logits [B, 2, D, H, W]
    """

    def __init__(
        self,
        channels=(32, 64, 128, 256),
        strides=(2, 2, 2),
        num_res_units: int = 2,
    ):
        super().__init__()
        self.unet = UNet(
            spatial_dims=3,
            in_channels=4,   # CT + PET + pos_EDT + neg_EDT
            out_channels=2,  # background + lesion
            channels=channels,
            strides=strides,
            num_res_units=num_res_units,
        )

    def forward(
        self,
        ct: torch.Tensor,
        pet: torch.Tensor,
        pos_edt: torch.Tensor,
        neg_edt: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([ct, pet, pos_edt, neg_edt], dim=1)  # [B, 4, D, H, W]
        return self.unet(x)
