"""Reusable training utilities for interactive PET/CT segmentation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.click_encoding import encode_clicks_edt, simulate_clicks
from src.data.dataset import AutoPETDataset, get_train_val_split
from src.data.transforms import AutoPETTransform
from src.models.factory import build_interactive_model
from src.training.callbacks import CallbackList, EpochMetrics
from src.utils.metrics import compute_auc, detection_matching_metric, dice_score


@dataclass
class TrainingRunConfig:
    """Resolved runtime configuration for training."""

    experiment_name: str
    data_dir: str
    nnunet_dataset_id: str
    device: str = "cpu"
    batch_size: int = 1
    num_epochs: int = 5
    num_workers: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    clip_grad: float = 12.0
    patch_size: Tuple[int, int, int] = (64, 64, 64)
    foreground_prob: float = 0.5
    ct_clip: Tuple[float, float] = (-1000.0, 1000.0)
    val_ratio: float = 0.2
    seed: int = 42
    log_every_n_steps: int = 5
    interactive_eval_steps: int = 3
    max_cases: Optional[int] = None
    max_eval_cases: int = 5
    checkpoint_root: str = "outputs/checkpoints"
    early_stopping_patience: int = 100
    early_stopping_min_delta: float = 1e-4
    model_name: str = "unet_interactive"
    model_channels: Tuple[int, ...] = (32, 64, 128, 256)
    model_strides: Tuple[int, ...] = (2, 2, 2)
    model_num_res_units: int = 2

    @property
    def run_dir(self) -> Path:
        return Path(self.checkpoint_root) / self.experiment_name

    def to_dict(self) -> Dict[str, object]:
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
    """Preserve raw samples so transforms can crop them per-sample later."""
    return batch


def find_complete_case_indices(dataset: Dataset) -> List[int]:
    """Filter dataset to cases where CT, PET, and label are all present."""
    valid_indices = []
    for idx in range(len(dataset)):
        info = dataset.get_case_info(idx)
        if info["ct"].exists() and info["pet"].exists() and info["mask"].exists():
            valid_indices.append(idx)
    return valid_indices


def limit_case_indices(indices: Sequence[int], max_cases: Optional[int], seed: int) -> List[int]:
    if max_cases is None or len(indices) <= max_cases:
        return list(indices)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(indices, size=max_cases, replace=False)
    return [int(idx) for idx in chosen]


def build_datasets(run_config: TrainingRunConfig) -> Tuple[Dataset, Dataset, int]:
    dataset = AutoPETDataset(run_config.data_dir)
    valid_indices = find_complete_case_indices(dataset)
    valid_indices = limit_case_indices(valid_indices, run_config.max_cases, run_config.seed)
    subset = Subset(dataset, valid_indices)
    train_set, val_set = get_train_val_split(
        subset,
        val_ratio=run_config.val_ratio,
        random_seed=run_config.seed,
    )
    return train_set, val_set, len(valid_indices)


def build_dataloaders(
    train_set: Dataset,
    val_set: Dataset,
    run_config: TrainingRunConfig,
) -> Tuple[DataLoader, DataLoader]:
    loader_kwargs = {
        "batch_size": run_config.batch_size,
        "num_workers": run_config.num_workers,
        "collate_fn": collate_as_list,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def build_transform(run_config: TrainingRunConfig) -> AutoPETTransform:
    return AutoPETTransform(
        patch_size=run_config.patch_size,
        foreground_prob=run_config.foreground_prob,
        ct_clip=run_config.ct_clip,
    )


def build_model(run_config: TrainingRunConfig) -> torch.nn.Module:
    return build_interactive_model(
        model_name=run_config.model_name,
        channels=run_config.model_channels,
        strides=run_config.model_strides,
        num_res_units=run_config.model_num_res_units,
    )


class InteractiveTrainer:
    """Encapsulates the micro-training loop for interactive segmentation."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: torch.nn.Module,
        device: torch.device,
        transform: AutoPETTransform,
        run_config: TrainingRunConfig,
        callbacks: Optional[CallbackList] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.transform = transform
        self.run_config = run_config
        self.callbacks = callbacks or CallbackList()

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> List[Dict[str, object]]:
        history: List[Dict[str, object]] = []

        for epoch in range(self.run_config.num_epochs):
            started = time.time()
            train_loss = self.train_one_epoch(train_loader, epoch)
            val_dice = self.validate(val_loader)
            interactive = self.evaluate_interactive(
                val_loader,
                n_steps=self.run_config.interactive_eval_steps,
                max_cases=self.run_config.max_eval_cases,
            )
            elapsed_seconds = time.time() - started

            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_dice=val_dice,
                elapsed_seconds=elapsed_seconds,
                val_dmm=interactive["dmm_per_step"][-1],
                auc_dice=interactive["auc_dice"],
                auc_dmm=interactive["auc_dmm"],
                final_score=interactive["final_score"],
                extra={
                    "final_dice": interactive["dice_per_step"][-1],
                    "final_dmm": interactive["dmm_per_step"][-1],
                },
            )
            history.append(metrics.to_dict())

            print(
                f"Epoch {epoch}/{self.run_config.num_epochs - 1}: "
                f"train_loss={train_loss:.4f}, val_dice={val_dice:.4f}, "
                f"auc_dice={interactive['auc_dice']:.4f}, auc_dmm={interactive['auc_dmm']:.4f}, "
                f"score={interactive['final_score']:.4f} ({elapsed_seconds:.1f}s)"
            )

            checkpoint_state = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "run_config": self.run_config.to_dict(),
                "metrics": metrics.to_dict(),
            }
            should_stop = self.callbacks.on_epoch_end(metrics, checkpoint_state)
            if should_stop:
                print(f"Early stopping triggered at epoch {epoch}")
                break

        return history

    def train_one_epoch(self, dataloader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            samples = self._batch_to_samples(batch)
            self.optimizer.zero_grad()
            batch_loss = None
            step0_losses = []
            step1_losses = []
            click_counts = []

            for sample in samples:
                prepared = self.transform(sample)
                loss, loss_step0, loss_step1, click_count = self._compute_training_loss(prepared)
                batch_loss = loss if batch_loss is None else batch_loss + loss
                step0_losses.append(loss_step0)
                step1_losses.append(loss_step1)
                click_counts.append(click_count)

            if batch_loss is None:
                continue

            batch_loss = batch_loss / len(samples)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.run_config.clip_grad)
            self.optimizer.step()

            total_loss += float(batch_loss.item())
            n_batches += 1

            if n_batches % self.run_config.log_every_n_steps == 0:
                mean_step0 = sum(step0_losses) / len(step0_losses)
                mean_step1 = sum(step1_losses) / len(step1_losses)
                fg_clicks = sum(count[0] for count in click_counts)
                bg_clicks = sum(count[1] for count in click_counts)
                print(
                    f"  [Epoch {epoch}] batch {n_batches}: loss={batch_loss.item():.4f} "
                    f"(step0={mean_step0:.4f}, step1={mean_step1:.4f}), "
                    f"clicks: {fg_clicks}fg/{bg_clicks}bg"
                )

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> float:
        self.model.eval()
        dice_scores = []

        for batch in dataloader:
            for sample in self._batch_to_samples(batch):
                prepared = self.transform(sample)
                ct, pet, mask, zeros, _, _ = self._prepare_tensors(prepared)
                logits = self.model(ct, pet, zeros, zeros)
                pred = torch.argmax(logits, dim=1).squeeze().cpu().numpy()
                gt = mask.squeeze().cpu().numpy()
                dice_scores.append(dice_score(pred, gt))

        return float(np.mean(dice_scores)) if dice_scores else 0.0

    @torch.no_grad()
    def evaluate_interactive(
        self,
        dataloader: DataLoader,
        n_steps: Optional[int] = None,
        max_cases: Optional[int] = None,
    ) -> Dict[str, object]:
        self.model.eval()
        n_steps = self.run_config.interactive_eval_steps if n_steps is None else n_steps
        max_cases = self.run_config.max_eval_cases if max_cases is None else max_cases

        all_dice_per_step = [[] for _ in range(n_steps + 1)]
        all_dmm_per_step = [[] for _ in range(n_steps + 1)]

        count = 0
        for batch in dataloader:
            for sample in self._batch_to_samples(batch):
                prepared = self.transform(sample)
                ct, pet, mask, zeros, patch_shape, pet_np = self._prepare_tensors(prepared)
                gt_np = mask.squeeze().cpu().numpy()

                accumulated_fg = []
                accumulated_bg = []

                for step in range(n_steps + 1):
                    if step == 0:
                        pos_edt_t = zeros
                        neg_edt_t = zeros
                    else:
                        pos_edt, neg_edt = encode_clicks_edt(
                            accumulated_fg,
                            accumulated_bg,
                            tuple(patch_shape),
                        )
                        pos_edt_t = torch.from_numpy(pos_edt).unsqueeze(0).unsqueeze(0).to(self.device)
                        neg_edt_t = torch.from_numpy(neg_edt).unsqueeze(0).unsqueeze(0).to(self.device)

                    logits = self.model(ct, pet, pos_edt_t, neg_edt_t)
                    pred_np = torch.argmax(logits, dim=1).squeeze().cpu().numpy()
                    all_dice_per_step[step].append(dice_score(pred_np, gt_np))
                    all_dmm_per_step[step].append(detection_matching_metric(pred_np, gt_np))

                    if step < n_steps:
                        fg, bg = simulate_clicks(pred_np, gt_np, pet_np, num_fg=2, num_bg=2)
                        accumulated_fg.extend(fg)
                        accumulated_bg.extend(bg)

                count += 1
                if max_cases is not None and count >= max_cases:
                    break
            if max_cases is not None and count >= max_cases:
                break

        mean_dice_per_step = [float(np.mean(scores)) if scores else 0.0 for scores in all_dice_per_step]
        mean_dmm_per_step = [float(np.mean(scores)) if scores else 0.0 for scores in all_dmm_per_step]
        auc_dice = compute_auc(mean_dice_per_step)
        auc_dmm = compute_auc(mean_dmm_per_step)
        final_score = 0.5 * auc_dice + 0.5 * auc_dmm

        return {
            "dice_per_step": mean_dice_per_step,
            "dmm_per_step": mean_dmm_per_step,
            "auc_dice": auc_dice,
            "auc_dmm": auc_dmm,
            "final_score": final_score,
        }

    def _compute_training_loss(self, sample: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, float, float, Tuple[int, int]]:
        ct, pet, mask, zeros, patch_shape, pet_np = self._prepare_tensors(sample)

        logits = self.model(ct, pet, zeros, zeros)
        target = mask.long()
        loss_step0 = self.loss_fn(logits, target)

        with torch.no_grad():
            pred_prob = torch.softmax(logits, dim=1)[:, 1]
            pred_np = pred_prob.squeeze().cpu().numpy()
            gt_np = mask.squeeze().cpu().numpy()

        fg_clicks, bg_clicks = simulate_clicks(pred_np, gt_np, pet_np, num_fg=3, num_bg=3)
        pos_edt, neg_edt = encode_clicks_edt(fg_clicks, bg_clicks, tuple(patch_shape))
        pos_edt_t = torch.from_numpy(pos_edt).unsqueeze(0).unsqueeze(0).to(self.device)
        neg_edt_t = torch.from_numpy(neg_edt).unsqueeze(0).unsqueeze(0).to(self.device)

        logits_step1 = self.model(ct, pet, pos_edt_t, neg_edt_t)
        loss_step1 = self.loss_fn(logits_step1, target)
        loss = 0.5 * loss_step0 + 0.5 * loss_step1

        return loss, float(loss_step0.item()), float(loss_step1.item()), (len(fg_clicks), len(bg_clicks))

    def _prepare_tensors(
        self,
        sample: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Size, Optional[np.ndarray]]:
        ct = sample["ct"].unsqueeze(0).to(self.device)
        pet = sample["pet"].unsqueeze(0).to(self.device)
        mask = sample["mask"].unsqueeze(0).to(self.device)
        zeros = torch.zeros_like(ct)
        patch_shape = ct.shape[2:]
        pet_raw = sample.get("pet_raw")
        pet_np = pet_raw.squeeze().numpy() if pet_raw is not None else None
        return ct, pet, mask, zeros, patch_shape, pet_np

    @staticmethod
    def _batch_to_samples(batch: Iterable[Dict]) -> List[Dict]:
        if isinstance(batch, list):
            return batch
        return [batch]
