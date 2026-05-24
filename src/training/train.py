"""CLI entrypoint for interactive segmentation training."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from monai.losses import DiceCELoss
from omegaconf import OmegaConf
import torch

from src.models.factory import resolve_interactive_model_config
from src.training.callbacks import CallbackList, CheckpointCallback, EarlyStoppingCallback, HistoryCallback
from src.training.trainer import (
    InteractiveTrainer,
    TrainingRunConfig,
    build_dataloaders,
    build_datasets,
    build_model,
    build_transform,
    seed_everything,
)


ENV_INTERPOLATIONS = (
    "DATA_ROOT",
    "NNUNET_RAW",
    "NNUNET_PREPROCESSED",
    "NNUNET_RESULTS",
    "NNUNET_DATASET_ID",
    "NNUNET_CONFIGURATION",
    "NNUNET_TRAINER",
    "NNUNET_PLANS",
    "NNUNET_FOLD",
)


def load_run_config(config_path: Path, overrides: Optional[List[str]] = None) -> TrainingRunConfig:
    """Load YAML config with env-style interpolation and dotlist overrides."""
    load_dotenv(override=False)
    _register_env_resolvers()

    config = OmegaConf.load(str(config_path))
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))

    resolved = OmegaConf.to_container(config, resolve=True)
    assert isinstance(resolved, dict)

    training_cfg = resolved.get("training", {})
    optimizer_cfg = training_cfg.get("optimizer", {})
    data_cfg = resolved.get("data", {})
    validation_cfg = resolved.get("validation", {})
    logging_cfg = resolved.get("logging", {})
    early_cfg = training_cfg.get("early_stopping", {})

    # Interactive model config (new location, with backward-compat fallback).
    # Old configs stored these under "model"; new configs use "interactive_model".
    interactive_model_cfg = resolved.get("interactive_model") or resolved.get("model") or {}
    model_cfg = resolve_interactive_model_config(interactive_model_cfg)

    # nnUNet dataset ID: new location is auto_model.nnunet.dataset_id,
    # falling back to the old data.nnunet_dataset_id for backward compat.
    auto_model_cfg = resolved.get("auto_model", {})
    nnunet_dataset_id = (
        auto_model_cfg.get("nnunet", {}).get("dataset_id")
        or data_cfg.get("nnunet_dataset_id")
        or "Dataset501_AutoPET2026"
    )

    patch_size = tuple(int(v) for v in training_cfg.get("patch_size", [64, 64, 64]))
    ct_clip = tuple(float(v) for v in data_cfg.get("clip_ct", [-1000, 1000]))

    return TrainingRunConfig(
        experiment_name=str(resolved.get("experiment_name", "autopet_baseline")),
        data_dir=str(data_cfg.get("data_dir", "data/processed/nnunet")),
        nnunet_dataset_id=str(nnunet_dataset_id),
        device=str(resolved.get("device", "cpu")),
        batch_size=int(training_cfg.get("batch_size", 1)),
        num_epochs=int(training_cfg.get("num_epochs", 5)),
        num_workers=int(training_cfg.get("num_workers", 0)),
        learning_rate=float(optimizer_cfg.get("lr", 1e-3)),
        weight_decay=float(optimizer_cfg.get("weight_decay", 1e-4)),
        clip_grad=float(training_cfg.get("clip_grad", 12.0)),
        patch_size=patch_size,
        foreground_prob=float(data_cfg.get("foreground_prob", 0.5)),
        ct_clip=ct_clip,
        val_ratio=float(validation_cfg.get("val_ratio", 0.2)),
        seed=int(resolved.get("seed", 42)),
        log_every_n_steps=int(logging_cfg.get("log_freq", 5)),
        interactive_eval_steps=int(resolved.get("interactive", {}).get("max_iterations", 3)),
        max_cases=_optional_int(training_cfg.get("max_cases")),
        max_eval_cases=int(validation_cfg.get("max_eval_cases", 5)),
        checkpoint_root=str(logging_cfg.get("checkpoint_dir", "outputs/checkpoints")),
        early_stopping_patience=int(early_cfg.get("patience", 100)),
        early_stopping_min_delta=float(early_cfg.get("min_delta", 1e-4)),
        model_name=str(model_cfg["model_name"]),
        model_channels=tuple(int(v) for v in model_cfg["channels"]),
        model_strides=tuple(int(v) for v in model_cfg["strides"]),
        model_num_res_units=int(model_cfg["num_res_units"]),
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="autoPET training entrypoint")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--device", help="Override device, for example cpu or cuda")
    parser.add_argument("--epochs", type=int, help="Override number of training epochs")
    parser.add_argument("--batch-size", type=int, help="Override dataloader batch size")
    parser.add_argument("--data-dir", help="Override dataset directory")
    parser.add_argument("--max-cases", type=int, help="Limit training to a subset of complete cases")
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        metavar=("D", "H", "W"),
        help="Override random crop patch size",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Additional OmegaConf dotlist override, e.g. training.num_workers=0",
    )
    parser.add_argument("--dry-run", action="store_true", help="Resolve config and exit")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    overrides = list(args.set)
    if args.device:
        overrides.append(f"device={args.device}")
    if args.epochs is not None:
        overrides.append(f"training.num_epochs={args.epochs}")
    if args.batch_size is not None:
        overrides.append(f"training.batch_size={args.batch_size}")
    if args.data_dir:
        overrides.append(f"data.data_dir={args.data_dir}")
    if args.max_cases is not None:
        overrides.append(f"training.max_cases={args.max_cases}")
    if args.patch_size:
        overrides.append(f"training.patch_size=[{args.patch_size[0]},{args.patch_size[1]},{args.patch_size[2]}]")

    run_config = load_run_config(Path(args.config), overrides=overrides)
    if run_config.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU")
        run_config.device = "cpu"

    print(f"Resolved run config: {run_config.to_dict()}")
    if args.dry_run:
        return 0

    seed_everything(run_config.seed)
    train_set, val_set, n_complete_cases = build_datasets(run_config)
    if n_complete_cases == 0:
        raise RuntimeError(f"No complete cases found in {run_config.data_dir}")

    train_loader, val_loader = build_dataloaders(train_set, val_set, run_config)
    model = build_model(run_config).to(torch.device(run_config.device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=run_config.learning_rate,
        weight_decay=run_config.weight_decay,
    )
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    transform = build_transform(run_config)

    history_callback = HistoryCallback()
    callbacks = CallbackList(
        [
            history_callback,
            CheckpointCallback(run_config.run_dir, monitor="val_dice", mode="max"),
            EarlyStoppingCallback(
                monitor="val_dice",
                mode="max",
                patience=run_config.early_stopping_patience,
                min_delta=run_config.early_stopping_min_delta,
            ),
        ]
    )
    trainer = InteractiveTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=torch.device(run_config.device),
        transform=transform,
        run_config=run_config,
        callbacks=callbacks,
    )
    trainer.fit(train_loader, val_loader)
    print(f"Training history entries: {len(history_callback.history)}")
    return 0


def _register_env_resolvers() -> None:
    for env_name in ENV_INTERPOLATIONS:
        if not OmegaConf.has_resolver(env_name):
            OmegaConf.register_new_resolver(
                env_name,
                lambda default, _env_name=env_name: os.getenv(_env_name, default),
            )


def _optional_int(value: Optional[object]) -> Optional[int]:
    if value in (None, "null"):
        return None
    return int(value)


if __name__ == "__main__":
    raise SystemExit(main())
