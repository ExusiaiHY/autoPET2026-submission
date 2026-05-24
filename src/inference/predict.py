"""CLI entrypoint for challenge-style inference."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

from src.inference.pipeline import InferenceConfig, InferencePipeline, InferenceRequest
from src.inference.predictors import NnUNetAutoPredictor, TorchInteractivePredictor


def _parse_folds(raw: str) -> Tuple[int, ...]:
    """Parse a comma-separated string of fold numbers into a tuple of ints."""
    return tuple(int(f.strip()) for f in raw.split(",") if f.strip())


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="autoPET challenge inference")
    parser.add_argument("--ct", required=True, help="Path to CT .mha")
    parser.add_argument("--pet", required=True, help="Path to PET .mha")
    parser.add_argument("--output", required=True, help="Path to output lesion mask .mha")
    parser.add_argument("--clicks", help="Path to click JSON file")
    parser.add_argument("--coordinate-order", default="xyz", help="Coordinate order for list-based click entries")
    parser.add_argument("--click-radius", type=int, default=2, help="EDT radius for click encoding")
    parser.add_argument("--threshold", type=float, default=0.5, help="Mask threshold")
    parser.add_argument("--min-component-size", type=int, default=0, help="Minimum connected component size")
    parser.add_argument("--checkpoint", help="Path to model checkpoint")
    parser.add_argument("--device", default="cpu", help="Torch device, for example cpu or cuda")
    parser.add_argument(
        "--allow-random-init",
        action="store_true",
        help="Allow running with randomly initialized weights for smoke tests only",
    )
    parser.add_argument(
        "--nnunet-model-folder",
        help="Path to a trained nnUNet model folder for Step 0 auto segmentation",
    )
    parser.add_argument(
        "--nnunet-folds",
        default="0",
        help="Comma-separated fold numbers for nnUNet ensemble (default: '0')",
    )
    parser.add_argument("--dry-run", action="store_true", help="Resolve request/config and exit")
    args = parser.parse_args(argv)
    # Parse folds eagerly so errors surface at argument time.
    args.nnunet_folds_parsed = _parse_folds(args.nnunet_folds)
    return args


def _resolve_route(request: InferenceRequest, has_auto: bool) -> str:
    """Return a human-readable label for the predictor that will be selected."""
    if request.is_step_zero and has_auto:
        return "auto (nnUNet)"
    if request.is_step_zero and not has_auto:
        return "interactive (fallback, no auto predictor)"
    return "interactive"


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    config = InferenceConfig(
        click_radius=args.click_radius,
        coordinate_order=args.coordinate_order,
        probability_threshold=args.threshold,
        min_component_size=args.min_component_size,
        device=args.device,
    )
    request = InferenceRequest.from_paths(
        ct_path=Path(args.ct),
        pet_path=Path(args.pet),
        output_path=Path(args.output),
        click_path=Path(args.clicks) if args.clicks else None,
        coordinate_order=args.coordinate_order,
    )

    # Determine whether an nnUNet auto predictor can be created.
    nnunet_available = NnUNetAutoPredictor.is_available()
    use_auto = args.nnunet_model_folder is not None and nnunet_available
    route = _resolve_route(request, has_auto=use_auto)

    print(
        "Resolved inference request:",
        {
            "ct_path": str(request.ct_path),
            "pet_path": str(request.pet_path),
            "output_path": str(request.output_path),
            "click_path": str(request.click_path) if request.click_path else None,
            "step": 0 if request.is_step_zero else "1+",
            "num_fg_clicks": len(request.resolved_clicks.foreground),
            "num_bg_clicks": len(request.resolved_clicks.background),
            "route": route,
            "nnunet_available": nnunet_available,
            "nnunet_model_folder": args.nnunet_model_folder,
            "nnunet_folds": list(args.nnunet_folds_parsed),
        },
    )
    if args.dry_run:
        return 0

    # Build the interactive predictor (always needed as fallback).
    if args.checkpoint:
        interactive = TorchInteractivePredictor.from_checkpoint(Path(args.checkpoint), device=args.device)
    elif args.allow_random_init:
        interactive = TorchInteractivePredictor.random_initialized(device=args.device)
    else:
        raise ValueError("Inference requires --checkpoint unless --allow-random-init is set for smoke tests")

    # Optionally build the nnUNet auto predictor for Step 0.
    if use_auto:
        auto = NnUNetAutoPredictor(
            model_folder=Path(args.nnunet_model_folder),
            folds=args.nnunet_folds_parsed,
            device=args.device,
        )
        pipeline = InferencePipeline(
            config=config,
            auto_predictor=auto,
            interactive_predictor=interactive,
        )
    else:
        pipeline = InferencePipeline(config=config, predictor=interactive)

    pipeline.run(request)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
