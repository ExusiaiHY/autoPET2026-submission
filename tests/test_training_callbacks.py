import json

import torch

from src.training.callbacks import (
    CheckpointCallback,
    EarlyStoppingCallback,
    EpochMetrics,
)


def make_metrics(epoch: int, val_dice: float, train_loss: float = 1.0) -> EpochMetrics:
    return EpochMetrics(
        epoch=epoch,
        train_loss=train_loss,
        val_dice=val_dice,
        elapsed_seconds=1.0,
    )


def test_early_stopping_stops_after_patience_is_exceeded():
    callback = EarlyStoppingCallback(
        monitor="val_dice",
        mode="max",
        patience=2,
        min_delta=0.01,
    )

    assert callback.on_epoch_end(make_metrics(0, 0.50), state=None) is False
    assert callback.on_epoch_end(make_metrics(1, 0.505), state=None) is False
    assert callback.on_epoch_end(make_metrics(2, 0.506), state=None) is False
    assert callback.on_epoch_end(make_metrics(3, 0.507), state=None) is True


def test_checkpoint_callback_writes_latest_and_best_artifacts(tmp_path):
    callback = CheckpointCallback(tmp_path, monitor="val_dice", mode="max")

    callback.on_epoch_end(
        make_metrics(0, 0.40),
        state={"epoch": 0, "weights": torch.tensor([1.0])},
    )

    latest_metrics = json.loads((tmp_path / "latest_metrics.json").read_text())
    best_metrics = json.loads((tmp_path / "best_metrics.json").read_text())

    assert latest_metrics["epoch"] == 0
    assert best_metrics["epoch"] == 0
    assert (tmp_path / "latest_checkpoint.pt").exists()
    assert (tmp_path / "best_checkpoint.pt").exists()

    callback.on_epoch_end(
        make_metrics(1, 0.30),
        state={"epoch": 1, "weights": torch.tensor([2.0])},
    )

    latest_metrics = json.loads((tmp_path / "latest_metrics.json").read_text())
    best_metrics = json.loads((tmp_path / "best_metrics.json").read_text())

    assert latest_metrics["epoch"] == 1
    assert best_metrics["epoch"] == 0
