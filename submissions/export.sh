#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
IMAGE_TAG="${1:-autopet2026-preliminary:latest}"
OUTPUT="${2:-$SCRIPT_DIR/autopet2026_preliminary.tar.gz}"
"$SCRIPT_DIR/build.sh" "$IMAGE_TAG"
docker save "$IMAGE_TAG" | gzip -c > "$OUTPUT"
ls -lh "$OUTPUT"
