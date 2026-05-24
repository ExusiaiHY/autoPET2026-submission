# autoPET2026 Submission

Preliminary autoPET V 2026 submission code for whole-body PET/CT lesion segmentation with scribble-aware inference refinement.

## Contents

- `src/`: model, data, inference, metrics, and training utilities.
- `scripts/`: dataset preparation, training, inference, and evaluation scripts.
- `submissions/`: Grand Challenge Docker entrypoint and build/export scripts.
- `docs/method_description_preliminary.md`: preliminary method description.

## Grand Challenge Docker Submission

The container follows the autoPET V preliminary test interface:

```text
/input/images/ct/*.mha
/input/images/pet/*.mha
/input/lesion-clicks.json
/output/images/tumor-lesion-segmentation/*.mha
```

Build locally after placing the trained checkpoint at:

```text
submissions/weights/autopet_fdg_psma_nnunet_4gpu_best_model.pth
```

Then run:

```bash
./submissions/build.sh autopet2026-preliminary:latest
./submissions/export.sh autopet2026-preliminary:latest submissions/autopet2026_preliminary_scribble_v2.tar.gz
```

## Preliminary Method

The current preliminary model is a 3D nnU-Net-style PET/CT segmentation model with an auxiliary lesion-presence classification head. The container now parses the official foreground/background scribble JSON input and applies deterministic refinement: foreground scribbles force local positive evidence and PET-hot recovery, while background scribbles suppress local false-positive regions.

See `docs/method_description_preliminary.md` for details.

## Data and Weights

Training data are governed by the autoPET V data terms and are not redistributed here. Model checkpoints are also not committed to Git because of file-size limits; release artifacts or external model-hosted weights can be added separately.

## License

MIT License. See `LICENSE`.
