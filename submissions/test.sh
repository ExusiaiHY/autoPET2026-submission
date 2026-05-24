#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
IMAGE_TAG="${1:-autopet2026-preliminary:latest}"
INPUT_DIR="${2:-$REPO_ROOT/submissions/test_input}"
OUTPUT_DIR="${3:-$REPO_ROOT/submissions/test_output}"
MEM_LIMIT="${MEM_LIMIT:-30g}"
mkdir -p "$OUTPUT_DIR"
"$SCRIPT_DIR/build.sh" "$IMAGE_TAG"
docker run --rm \
  --memory="$MEM_LIMIT" \
  --memory-swap="$MEM_LIMIT" \
  --network=none \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --shm-size=2g \
  --gpus=all \
  -v "$INPUT_DIR:/input:ro" \
  -v "$OUTPUT_DIR:/output" \
  "$IMAGE_TAG"
find "$OUTPUT_DIR" -maxdepth 4 -type f -print
