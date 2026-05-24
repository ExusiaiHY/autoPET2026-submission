"""Auto-segmentation model with lesion classification head.

Built on PlainConvUNet (same architecture as nnUNet baseline) with an added
case-level classification branch to suppress false positives on empty cases.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from dynamic_network_architectures.architectures.unet import PlainConvUNet


class NNUnetAutoSegModel(nn.Module):
    """
    2-channel auto-segmentation model: CT + PET -> segmentation + classification.

    The classification head branches from the encoder bottleneck (last skip)
    and predicts whether the case contains any lesion voxels.  At inference
    time this probability can be used to zero-out the entire segmentation
    when the model is confident the case is negative.

    Args:
        features: Number of features per encoder stage (e.g. [32, 64, 128, 256, 320, 320]).
        strides: Downsampling strides per stage (first is typically (1,1,1)).
        n_conv_per_stage: Conv blocks per encoder stage.
        n_conv_per_stage_decoder: Conv blocks per decoder stage.
        num_classes: Segmentation classes (default 2 for bg/lesion).
        conv_bias: Whether conv layers use bias.
        norm_op: Normalization layer class.
        norm_op_kwargs: kwargs for norm_op.
        nonlin: Nonlinearity class.
        nonlin_kwargs: kwargs for nonlin.
        deep_supervision: Whether decoder returns multi-scale outputs.
        dropout: Optional dropout probability for the classification head.
        cls_channels: Hidden dim of the classification MLP.
    """

    DEFAULT_FEATURES = (32, 64, 128, 256, 320, 320)
    DEFAULT_STRIDES = ((1, 1, 1), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2), (1, 2, 2))
    DEFAULT_N_CONV = (2, 2, 2, 2, 2, 2)
    DEFAULT_N_CONV_DECODER = (2, 2, 2, 2, 2)

    def __init__(
        self,
        features: Sequence[int] = DEFAULT_FEATURES,
        strides: Optional[Sequence[Tuple[int, ...]]] = None,
        n_conv_per_stage: Sequence[int] = DEFAULT_N_CONV,
        n_conv_per_stage_decoder: Sequence[int] = DEFAULT_N_CONV_DECODER,
        num_classes: int = 2,
        conv_bias: bool = True,
        norm_op: type = nn.InstanceNorm3d,
        norm_op_kwargs: Optional[Dict] = None,
        nonlin: type = nn.LeakyReLU,
        nonlin_kwargs: Optional[Dict] = None,
        deep_supervision: bool = False,
        dropout: float = 0.5,
        cls_channels: int = 256,
    ) -> None:
        super().__init__()

        if norm_op_kwargs is None:
            norm_op_kwargs = {"eps": 1e-5, "affine": True}
        if nonlin_kwargs is None:
            nonlin_kwargs = {"negative_slope": 1e-2, "inplace": True}
        if strides is None:
            strides = self.DEFAULT_STRIDES

        features = tuple(int(v) for v in features)
        strides = tuple(tuple(int(s) for s in st) for st in strides)
        kernel_sizes = tuple((3, 3, 3) for _ in features)

        self.unet = PlainConvUNet(
            input_channels=2,  # CT + PET
            n_stages=len(features),
            features_per_stage=features,
            conv_op=nn.Conv3d,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_conv_per_stage=n_conv_per_stage,
            num_classes=num_classes,
            n_conv_per_stage_decoder=n_conv_per_stage_decoder,
            conv_bias=conv_bias,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
            deep_supervision=deep_supervision,
        )

        bottleneck_channels = features[-1]

        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(bottleneck_channels, cls_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(cls_channels, 1),
        )

        self._deep_supervision = deep_supervision

    def forward(
        self, ct: torch.Tensor, pet: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            ct:  [B, 1, D, H, W]
            pet: [B, 1, D, H, W]

        Returns:
            seg_logits: [B, num_classes, D, H, W] (or list if deep_supervision=True)
            cls_logits: [B, 1]  (raw logit, apply sigmoid externally)
        """
        x = torch.cat([ct, pet], dim=1)  # [B, 2, D, H, W]
        skips = self.unet.encoder(x)
        seg_logits = self.unet.decoder(skips)
        cls_logits = self.cls_head(skips[-1])
        return seg_logits, cls_logits

    def load_from_nnunet_checkpoint(
        self, checkpoint_path: str, strict: bool = True
    ) -> None:
        """
        Load encoder/decoder weights from a standard nnUNetv2 checkpoint.
        The classification head is left randomly initialized.

        Args:
            checkpoint_path: Path to nnUNet checkpoint_best.pth or checkpoint_final.pth.
            strict: If False, ignores missing/extra keys (useful when the checkpoint
                wraps the network in a 'network' or 'module' key).
        """
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        # nnUNet checkpoints may store weights under different keys
        state_dict = None
        for key in ("network_weights", "state_dict", "model_state_dict", "network"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state_dict = ckpt[key]
                break

        if state_dict is None:
            # Sometimes the checkpoint *is* the state dict directly
            state_dict = ckpt

        # Strip common prefixes added by DDP or nnUNet wrappers
        cleaned: Dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            new_k = k
            for prefix in ("module.", "network.", "model."):
                if new_k.startswith(prefix):
                    new_k = new_k[len(prefix) :]
            cleaned[new_k] = v

        # Load only matching keys (skip cls_head which is new)
        missing, unexpected = self.unet.load_state_dict(cleaned, strict=False)

        if missing:
            print(f"[NNUnetAutoSegModel] Missing keys in UNet (expected): {missing}")
        if unexpected:
            print(f"[NNUnetAutoSegModel] Unexpected keys ignored: {unexpected}")

        print(
            f"[NNUnetAutoSegModel] Loaded nnUNet weights from {checkpoint_path}. "
            "Classification head remains randomly initialized."
        )


class AutoSegLoss(nn.Module):
    """
    Joint segmentation + classification loss.

    Segmentation: Dice + CE (identical to nnUNet default).
    Classification: BCE with logits.
    """

    def __init__(
        self,
        seg_loss_weight: float = 1.0,
        cls_loss_weight: float = 0.5,
        dice_weight: float = 0.5,
        ce_weight: float = 0.5,
        batch_dice: bool = True,
    ):
        super().__init__()
        self.seg_loss_weight = seg_loss_weight
        self.cls_loss_weight = cls_loss_weight

        from monai.losses import DiceCELoss

        self.seg_loss = DiceCELoss(
            to_onehot_y=True,
            softmax=True,
            lambda_dice=dice_weight,
            lambda_ce=ce_weight,
            batch=batch_dice,
        )
        self.cls_loss = nn.BCEWithLogitsLoss()

    def forward(
        self,
        seg_logits: torch.Tensor,
        seg_target: torch.Tensor,
        cls_logits: torch.Tensor,
        cls_target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            seg_logits: [B, C, D, H, W]
            seg_target: [B, 1, D, H, W]
            cls_logits: [B, 1]
            cls_target: [B] or [B, 1]  (binary float)

        Returns:
            total_loss, dict of component losses
        """
        loss_seg = self.seg_loss(seg_logits, seg_target.long())

        # Ensure cls_target is float [B, 1]
        if cls_target.dim() == 1:
            cls_target = cls_target.unsqueeze(1)
        cls_target_f = cls_target.float()

        loss_cls = self.cls_loss(cls_logits, cls_target_f)

        total = self.seg_loss_weight * loss_seg + self.cls_loss_weight * loss_cls

        return total, {
            "loss": total.item(),
            "loss_seg": loss_seg.item(),
            "loss_cls": loss_cls.item(),
        }
