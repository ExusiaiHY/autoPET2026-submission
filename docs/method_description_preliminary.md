# Preliminary Method Description for autoPET V 2026

This document describes the preliminary autoPET V submission used for sanity checking on the Preliminary Test Set. A full preprint will be prepared before the final test phase.

## Task

The algorithm performs whole-body PET/CT lesion segmentation for the autoPET V challenge. It follows the Grand Challenge container interface with CT and PET images in MHA format and writes a binary tumor-lesion segmentation mask in MHA format.

## Model

The preliminary model is a 3D nnU-Net-style encoder-decoder segmentation network with two image input channels:

1. CT image in HU units.
2. PET image in SUV units.

A lesion-presence classification head branches from the encoder bottleneck. During inference, the classification probability can gate the segmentation output to suppress false positives on likely negative cases.

## Training Data

The model was trained on the QIBA-aligned FDG and PSMA PET/CT training data released for autoPET V. The training set contained 1611 complete cases after conversion to nnU-Net-style CT/PET/label triplets.

## Training Setup

The preliminary checkpoint was trained for 50 epochs with random 3D patches of size `112 x 160 x 128`, AdamW optimization, learning rate `1e-4`, weight decay `1e-4`, segmentation loss weight `1.0`, classification loss weight `0.5`, and a validation split ratio of `0.2` with seed `42`.

## Inference

The container performs sliding-window inference with patch size `112 x 160 x 128`, overlap `0.25`, and classification gate threshold `0.3`. The output is saved to the official `tumor-lesion-segmentation` output interface.

## Current Limitations

This preliminary version reads `lesion-clicks.json` to satisfy the official interface but does not yet use scribbles for interactive refinement. Future versions will add scribble-aware refinement and improved handling of small lesions and PSMA cases.

## Code and Reproducibility

The code repository contains the Docker entrypoint, model definition, training and inference utilities, and submission scripts. Training data and challenge test data are not redistributed in this repository. Model weights are not committed to Git because of repository size limits; release artifacts or external model hosting can be added before the final submission.
