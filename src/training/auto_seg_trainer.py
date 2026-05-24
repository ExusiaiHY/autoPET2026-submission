"""Trainer for joint segmentation + classification auto-segmentation model."""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.dataset import AutoPETDataset, get_train_val_split
from src.data.transforms import AutoPETTransform
from src.models.nnunet_auto_seg import AutoSegLoss, NNUnetAutoSegModel
from src.utils.metrics import dice_score


@dataclass
class AutoSegRunConfig:
    """Configuration for auto-segmentation with classification training."""

    experiment_name: str
    data_dir: str
    device: str = "cpu"
    batch_size: int = 1
    num_epochs: int = 50
    num_workers: int = 0
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    clip_grad: float = 12.0
    patch_size: Tuple[int, int, int] = (112, 160, 128)
    foreground_prob: float = 0.5
    ct_clip: Tuple[float, float] = (-1000.0, 1000.0)
    val_ratio: float = 0.2
    seed: int = 42
    log_every_n_steps: int = 5
    max_cases: Optional[int] = None
    checkpoint_root: str = "outputs/checkpoints"
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-4
    nnunet_checkpoint: Optional[str] = None  # path to pretrained nnUNet weights
    freeze_encoder_epochs: int = 0  # freeze encoder for N epochs to warm up cls head
    cls_gate_threshold: float = 0.3  # inference: zero-out seg if cls_prob < threshold
    seg_loss_weight: float = 1.0
    cls_loss_weight: float = 0.5

    @property
    def run_dir(self) -> Path:
        return Path(self.checkpoint_root) / self.experiment_name

    def to_dict(self) -> Dict:
        payload = asdict(self)
        payload["run_dir"] = str(self.run_dir)
        return payload


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_as_list(batch: List[Dict]) -> List[Dict]:
    return batch


def find_complete_case_indices(dataset: Dataset) -> List[int]:
    valid_indices = []
    for idx in range(len(dataset)):
        info = dataset.get_case_info(idx)
        if info["ct"].exists() and info["pet"].exists() and info["mask"].exists():
            valid_indices.append(idx)
    return valid_indices


def limit_case_indices(
    indices: List[int], max_cases: Optional[int], seed: int
) -> List[int]:
    if max_cases is None or len(indices) <= max_cases:
        return list(indices)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(indices, size=max_cases, replace=False)
    return [int(idx) for idx in chosen]


class AutoSegTrainer:
    """Trainer for joint segmentation + classification."""

    def __init__(
        self,
        model: NNUnetAutoSegModel,
        optimizer: torch.optim.Optimizer,
        loss_fn: AutoSegLoss,
        device: torch.device,
        transform: AutoPETTransform,
        run_config: AutoSegRunConfig,
    ):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.transform = transform
        self.run_config = run_config
        self.global_step = 0

        self.run_config.run_dir.mkdir(parents=True, exist_ok=True)

    def _core_model(self) -> NNUnetAutoSegModel:
        """Return the wrapped model when DataParallel is used."""
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _prepare_batch(
        self, samples: List[Dict]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prepared = [self.transform(sample) for sample in samples]
        ct = torch.stack([item["ct"] for item in prepared], dim=0).to(self.device)
        pet = torch.stack([item["pet"] for item in prepared], dim=0).to(self.device)
        mask = torch.stack([item["mask"] for item in prepared], dim=0).to(self.device)
        return ct, pet, mask

    def fit(
        self, train_loader: DataLoader, val_loader: DataLoader
    ) -> List[Dict[str, float]]:
        history: List[Dict[str, float]] = []
        best_val_dice = -1.0
        best_val_auc = -1.0
        patience_counter = 0

        for epoch in range(self.run_config.num_epochs):
            started = time.time()

            # Optionally freeze encoder for warm-up
            if epoch < self.run_config.freeze_encoder_epochs:
                self._set_encoder_requires_grad(False)
            else:
                self._set_encoder_requires_grad(True)

            train_metrics = self.train_one_epoch(train_loader, epoch)
            val_metrics = self.validate(val_loader)
            elapsed = time.time() - started

            metrics = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_loss_seg": train_metrics["loss_seg"],
                "train_loss_cls": train_metrics["loss_cls"],
                "val_dice": val_metrics["dice"],
                "val_dice_gated": val_metrics["dice_gated"],
                "val_auc": val_metrics["auc"],
                "val_cls_acc": val_metrics["cls_acc"],
                "elapsed": elapsed,
            }
            history.append(metrics)

            print(
                f"Epoch {epoch:03d}/{self.run_config.num_epochs - 1}  "
                f"train_loss={metrics['train_loss']:.4f}  "
                f"val_dice={metrics['val_dice']:.4f}  "
                f"val_dice_gated={metrics['val_dice_gated']:.4f}  "
                f"val_auc={metrics['val_auc']:.4f}  "
                f"({elapsed:.1f}s)"
            )

            # Save best model (by gated dice)
            if metrics["val_dice_gated"] > best_val_dice + self.run_config.early_stopping_min_delta:
                best_val_dice = metrics["val_dice_gated"]
                patience_counter = 0
                self._save_checkpoint("best_model.pth", metrics)
                print(f"  -> New best val_dice_gated: {best_val_dice:.4f}")
            else:
                patience_counter += 1

            # Also save if AUC improves
            if metrics["val_auc"] > best_val_auc:
                best_val_auc = metrics["val_auc"]
                self._save_checkpoint("best_auc_model.pth", metrics)

            # Always save latest
            self._save_checkpoint("latest_model.pth", metrics)

            if patience_counter >= self.run_config.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break

        return history

    def train_one_epoch(
        self, dataloader: DataLoader, epoch: int
    ) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_loss_seg = 0.0
        total_loss_cls = 0.0
        n_batches = 0

        for batch in dataloader:
            samples = batch if isinstance(batch, list) else [batch]
            self.optimizer.zero_grad()

            if not samples:
                continue

            ct, pet, mask = self._prepare_batch(samples)
            batch_loss, losses_dict = self._compute_loss_batch(ct, pet, mask)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.run_config.clip_grad
            )
            self.optimizer.step()

            total_loss += losses_dict["loss"]
            total_loss_seg += losses_dict["loss_seg"]
            total_loss_cls += losses_dict["loss_cls"]
            n_batches += 1
            self.global_step += 1

            if n_batches % self.run_config.log_every_n_steps == 0:
                print(
                    f"  [Epoch {epoch}] batch {n_batches}: "
                    f"loss={losses_dict['loss']:.4f} "
                    f"(seg={losses_dict['loss_seg']:.4f}, "
                    f"cls={losses_dict['loss_cls']:.4f})"
                )

        denom = max(n_batches, 1)
        return {
            "loss": total_loss / denom,
            "loss_seg": total_loss_seg / denom,
            "loss_cls": total_loss_cls / denom,
        }

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()

        dice_scores = []
        dice_gated_scores = []
        cls_probs = []
        cls_labels = []

        for batch in dataloader:
            samples = batch if isinstance(batch, list) else [batch]
            if not samples:
                continue

            ct, pet, mask = self._prepare_batch(samples)
            seg_logits, cls_logits = self.model(ct, pet)
            preds = torch.argmax(seg_logits, dim=1).cpu().numpy()
            gts = mask.squeeze(1).cpu().numpy()
            cls_prob_values = torch.sigmoid(cls_logits).view(-1).detach().cpu().numpy()

            for pred, gt, cls_prob_value in zip(preds, gts, cls_prob_values):
                dice_scores.append(dice_score(pred, gt))

                cls_prob = float(cls_prob_value)
                cls_label = 1.0 if gt.sum() > 0 else 0.0
                cls_probs.append(cls_prob)
                cls_labels.append(cls_label)

                if cls_prob < self.run_config.cls_gate_threshold:
                    pred_gated = np.zeros_like(pred)
                else:
                    pred_gated = pred
                dice_gated_scores.append(dice_score(pred_gated, gt))

        # Compute AUC for classification
        from sklearn.metrics import roc_auc_score

        auc = 0.0
        if len(set(cls_labels)) > 1:
            try:
                auc = roc_auc_score(cls_labels, cls_probs)
            except ValueError:
                auc = 0.0

        cls_acc = np.mean(
            [
                (p >= 0.5) == (l == 1.0)
                for p, l in zip(cls_probs, cls_labels)
            ]
        )

        return {
            "dice": float(np.mean(dice_scores)) if dice_scores else 0.0,
            "dice_gated": float(np.mean(dice_gated_scores)) if dice_gated_scores else 0.0,
            "auc": float(auc),
            "cls_acc": float(cls_acc),
        }

    def _compute_loss(
        self, prepared: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ct = prepared["ct"].unsqueeze(0).to(self.device)
        pet = prepared["pet"].unsqueeze(0).to(self.device)
        mask = prepared["mask"].unsqueeze(0).to(self.device)
        return self._compute_loss_batch(ct, pet, mask)

    def _compute_loss_batch(
        self,
        ct: torch.Tensor,
        pet: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute loss for a stacked batch."""

        seg_logits, cls_logits = self.model(ct, pet)

        # Classification target: does each patch contain any foreground?
        cls_target = (mask.flatten(start_dim=1).sum(dim=1) > 0).float().unsqueeze(1)

        loss, losses_dict = self.loss_fn(
            seg_logits, mask, cls_logits, cls_target
        )
        return loss, losses_dict

    def _set_encoder_requires_grad(self, requires_grad: bool) -> None:
        for param in self._core_model().unet.encoder.parameters():
            param.requires_grad = requires_grad

    def _save_checkpoint(self, filename: str, metrics: Dict[str, float]) -> None:
        path = self.run_config.run_dir / filename
        torch.save(
            {
                "model_state_dict": self._core_model().state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "run_config": self.run_config.to_dict(),
                "metrics": metrics,
            },
            path,
        )
