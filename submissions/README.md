# autoPET V Preliminary Test Phase Docker Submission

This directory contains the Grand Challenge-ready Docker delivery for the current autoPET2026 baseline.

## Official Interface

The entrypoint follows the official autoPET V baseline interface:

```text
/input/
├── images/
│   ├── ct/*.mha
│   └── pet/*.mha
└── lesion-clicks.json

/output/
└── images/
    └── tumor-lesion-segmentation/
        └── <ct-input-stem>.mha
```

Notes:
- The preliminary container reads `lesion-clicks.json` and applies scribble-aware refinement at inference time.
- Foreground scribbles force a small positive core, keep touched predicted components, and locally grow PET-hot missed regions.
- Background scribbles suppress a local region around negative interactions.
- Model weights are bundled in the image at `/opt/algorithm/weights/autopet_fdg_psma_nnunet_4gpu_best_model.pth`.

## Included Model

- Experiment: `autopet_fdg_psma_nnunet_4gpu`
- Checkpoint: `best_model.pth`
- Training data: QIBA-aligned FDG+PSMA, 1611 complete cases
- Inference parameters:
  - `patch_size=(112, 160, 128)`
  - `overlap=0.25`
  - `gate_threshold=0.7` for no-scribble predictions
  - `disable_gate_on_scribbles=True`
  - `scribble_radius=3`
  - `background_radius=5`
  - `foreground_roi_radius=14`
  - `foreground_pet_percentile=90`
  - `foreground_pet_min_fraction=0.65`
  - `max_scribble_component_voxels=4000`
  - `min_component_voxels=0`

Runtime parameters can be overridden with environment variables:

```bash
AUTOPET_DEVICE=cuda
AUTOPET_PATCH_SIZE=112,160,128
AUTOPET_OVERLAP=0.25
AUTOPET_GATE_THRESHOLD=0.7
AUTOPET_MIN_COMPONENT_VOXELS=0
AUTOPET_USE_SCRIBBLES=1
AUTOPET_DISABLE_GATE_ON_SCRIBBLES=1
AUTOPET_SCRIBBLE_RADIUS=3
AUTOPET_BACKGROUND_RADIUS=5
AUTOPET_FOREGROUND_ROI_RADIUS=14
AUTOPET_FOREGROUND_PET_PERCENTILE=90
AUTOPET_FOREGROUND_PET_MIN_FRACTION=0.65
AUTOPET_MAX_SCRIBBLE_COMPONENT_VOXELS=4000
```

## Build

From the repository root:

```bash
./submissions/build.sh autopet2026-preliminary:latest
```

This builds a `linux/amd64` image, which is the expected platform for Grand Challenge GPU execution.

## Local Test

The local smoke test mirrors the Grand Challenge security constraints as much as possible:

```bash
./submissions/test.sh autopet2026-preliminary:latest \
  ./submissions/test_input \
  ./submissions/test_output
```

On a machine without NVIDIA Docker/GPU, run a CPU interface test manually:

```bash
docker run --rm --platform linux/amd64 \
  --memory=30g --memory-swap=30g \
  --network=none --cap-drop=ALL \
  --security-opt=no-new-privileges --shm-size=2g \
  -e AUTOPET_DEVICE=cpu \
  -e AUTOPET_PATCH_SIZE=64,64,64 \
  -e AUTOPET_OVERLAP=0 \
  -v "$PWD/submissions/test_input:/input:ro" \
  -v "$PWD/submissions/test_output:/output" \
  autopet2026-preliminary:latest
```

Expected output location:

```text
submissions/test_output/images/tumor-lesion-segmentation/<case>.mha
```

## Export

```bash
./submissions/export.sh autopet2026-preliminary:latest submissions/autopet2026_preliminary_scribble_v2.tar.gz
```

Equivalent command:

```bash
docker save autopet2026-preliminary:latest | gzip -c > submissions/autopet2026_preliminary_scribble_v2.tar.gz
```

## Current Export

Create a fresh export after rebuilding; the older `submissions/autopet2026_preliminary.tar.gz` predates the scribble-aware refinement.

## Submission Steps

1. Log in to Grand Challenge with a verified account.
2. Open the autoPET V challenge page and go to `Submit`.
3. Select the `Preliminary Test Phase`.
4. Create or select your Algorithm entry; ensure you are listed as an editor.
5. In the Algorithm page, open `Containers` and choose `Upload a Container`.
6. Upload `submissions/autopet2026_preliminary.tar.gz`.
7. Configure resources: enable GPU, set memory to at least `30 GB`, and set runtime according to the phase limit.
8. Wait until the container import/validation status is `Active`.
9. Use `Try Out Algorithm` with a sample CT/PET + `lesion-clicks.json` case to confirm that the output appears under `tumor-lesion-segmentation`.
10. Return to the autoPET V `Submit` page, select the active Algorithm/container, and save the submission to the preliminary phase.

Important: uploading a new container does not automatically create a new challenge submission; after each update, explicitly submit the active algorithm to the phase again.
