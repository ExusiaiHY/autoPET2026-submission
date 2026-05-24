# Preliminary Method Description for autoPET V 2026

This document describes the preliminary autoPET V submission used for the Preliminary Test Set. The current version adds scribble-aware inference refinement after the first low-scoring automatic-only submission.

## Task

The algorithm performs whole-body PET/CT lesion segmentation for the autoPET V challenge. It follows the Grand Challenge container interface with CT and PET images in MHA format plus `lesion-clicks.json`, and writes a binary tumor-lesion segmentation mask in MHA format.

## Model

The preliminary model is a 3D nnU-Net-style encoder-decoder segmentation network with two image input channels:

1. CT image in HU units.
2. PET image in SUV units.

A lesion-presence classification head branches from the encoder bottleneck. During no-scribble inference, the classification probability can gate the segmentation output to suppress false positives on likely negative cases. Once scribbles are present, this gate is disabled so explicit foreground/background interactions are not ignored.

## Training Data

The model was trained on the QIBA-aligned FDG and PSMA PET/CT training data released for autoPET V. The training set contained 1611 complete cases after conversion to nnU-Net-style CT/PET/label triplets.

## Training Setup

The preliminary checkpoint was trained for 50 epochs with random 3D patches of size `112 x 160 x 128`, AdamW optimization, learning rate `1e-4`, weight decay `1e-4`, segmentation loss weight `1.0`, classification loss weight `0.5`, and a validation split ratio of `0.2` with seed `42`.

## Inference

The container performs sliding-window inference with patch size `112 x 160 x 128`, overlap `0.25`, and no-scribble classification gate threshold `0.7`. If foreground scribbles are present, the output keeps components touching the scribbles, forces a small positive core, and locally grows PET-hot missed regions. If background scribbles are present, the output suppresses a local region around the negative scribbles. The output is saved to the official `tumor-lesion-segmentation` output interface.

## Current Limitations

This preliminary version uses deterministic post-processing rather than a neural network trained with scribble channels. It is expected to improve interactive AUC relative to the automatic-only submission, but the next major step is to train a true four-channel CT/PET/foreground/background model with simulated iterative corrections.

## Code and Reproducibility

The code repository contains the Docker entrypoint, model definition, training and inference utilities, and submission scripts. Training data and challenge test data are not redistributed in this repository. Model weights are not committed to Git because of repository size limits; release artifacts or external model hosting can be added before the final submission.
