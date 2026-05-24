"""Training callbacks for checkpointing, history, and early stopping."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch


@dataclass
class EpochMetrics:
    """Per-epoch metrics emitted by the trainer."""

    epoch: int
    train_loss: float
    val_dice: float
    elapsed_seconds: float
    val_dmm: Optional[float] = None
    auc_dice: Optional[float] = None
    auc_dmm: Optional[float] = None
    final_score: Optional[float] = None
    extra: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def get(self, name: str) -> Optional[float]:
        if hasattr(self, name):
            return getattr(self, name)
        return self.extra.get(name)


def _is_improved(
    current: Optional[float],
    best: Optional[float],
    mode: str,
    min_delta: float,
) -> bool:
    if current is None:
        return False
    if best is None:
        return True
    if mode == "max":
        return current > best + min_delta
    if mode == "min":
        return current < best - min_delta
    raise ValueError(f"Unsupported mode: {mode}")


class Callback:
    """Base callback interface."""

    def on_epoch_end(self, metrics: EpochMetrics, state: Optional[Dict[str, Any]]) -> bool:
        return False


class CallbackList(Callback):
    """Run a list of callbacks and aggregate stop signals."""

    def __init__(self, callbacks: Optional[Iterable[Callback]] = None):
        self.callbacks = list(callbacks or [])

    def on_epoch_end(self, metrics: EpochMetrics, state: Optional[Dict[str, Any]]) -> bool:
        should_stop = False
        for callback in self.callbacks:
            should_stop = callback.on_epoch_end(metrics, state) or should_stop
        return should_stop


class HistoryCallback(Callback):
    """Collect epoch metrics in memory."""

    def __init__(self):
        self.history = []

    def on_epoch_end(self, metrics: EpochMetrics, state: Optional[Dict[str, Any]]) -> bool:
        self.history.append(metrics.to_dict())
        return False


class EarlyStoppingCallback(Callback):
    """Stop training when a monitored metric stops improving."""

    def __init__(
        self,
        monitor: str = "val_dice",
        mode: str = "max",
        patience: int = 20,
        min_delta: float = 0.0,
    ):
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best_value: Optional[float] = None
        self.num_bad_epochs = 0

    def on_epoch_end(self, metrics: EpochMetrics, state: Optional[Dict[str, Any]]) -> bool:
        current = metrics.get(self.monitor)
        if _is_improved(current, self.best_value, self.mode, self.min_delta):
            self.best_value = current
            self.num_bad_epochs = 0
            return False

        self.num_bad_epochs += 1
        return self.num_bad_epochs > self.patience


class CheckpointCallback(Callback):
    """Persist latest and best metrics/checkpoints."""

    def __init__(
        self,
        directory: Path,
        monitor: str = "val_dice",
        mode: str = "max",
        min_delta: float = 0.0,
    ):
        self.directory = Path(directory)
        self.monitor = monitor
        self.mode = mode
        self.min_delta = min_delta
        self.directory.mkdir(parents=True, exist_ok=True)
        self.best_value: Optional[float] = None

    def on_epoch_end(self, metrics: EpochMetrics, state: Optional[Dict[str, Any]]) -> bool:
        metrics_dict = metrics.to_dict()
        self._write_json(self.directory / "latest_metrics.json", metrics_dict)
        if state is not None:
            torch.save(state, self.directory / "latest_checkpoint.pt")

        current = metrics.get(self.monitor)
        if _is_improved(current, self.best_value, self.mode, self.min_delta):
            self.best_value = current
            self._write_json(self.directory / "best_metrics.json", metrics_dict)
            if state is not None:
                torch.save(state, self.directory / "best_checkpoint.pt")
        elif not (self.directory / "best_metrics.json").exists():
            self._write_json(self.directory / "best_metrics.json", metrics_dict)
            if state is not None:
                torch.save(state, self.directory / "best_checkpoint.pt")

        return False

    @staticmethod
    def _write_json(path: Path, payload: Dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))
