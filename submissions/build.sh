#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
IMAGE_TAG="${1:-autopet2026-preliminary:latest}"
WEIGHT="$SCRIPT_DIR/weights/autopet_fdg_psma_nnunet_4gpu_best_model.pth"
if [[ ! -s "$WEIGHT" ]]; then
  echo "ERROR: missing model weight: $WEIGHT" >&2
  exit 1
fi
cd "$REPO_ROOT"
docker build --platform linux/amd64 -f submissions/Dockerfile -t "$IMAGE_TAG" .
