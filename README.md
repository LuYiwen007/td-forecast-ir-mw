## Overview

This project investigates infrared and microwave satellite data fusion for tropical depression (TD) detection and forecasting.

Given observations available at and before time T, the models detect currently annotated TD centers and predict their locations and intensity categories at T + 24 hours.

The repository contains two independently runnable PyTorch implementations:

- **Early Fusion:** concatenate infrared and microwave inputs before feature extraction.
- **Dual-Branch Fusion:** extract modality-specific features separately, then fuse them for shared processing.

This is an ongoing university course project in Stochastic Signal Analysis.

## Model Design

### Fusion Architectures

| Model | Fusion strategy | Directory |
| --- | --- | --- |
| Early Fusion | Concatenate 7 infrared channels and 24 microwave image channels into a 31-channel input | `01_early_pytorch/` |
| Dual-Branch Fusion | Process infrared and microwave inputs with separate shallow encoders, then fuse their features | `02_dual_pytorch/` |

Both models use residual convolutional blocks, CBAM attention, and shallow/deep feature fusion.

Dual-branch fusion is performed at the feature level, rather than by combining independent final predictions.

### Inputs

The default spatial resolution is 640 × 640 pixels.

| Input | Tensor shape | Description |
| --- | --- | --- |
| Infrared sequence | `[B, 7, H, W]` | Current frame and six historical frames |
| Microwave images | `[B, 24, H, W]` | Eight microwave products represented as RGB images |
| Microwave validity masks | `[B, 8, H, W]` | One validity mask per microwave product |

The default infrared history spans 12 hours.

The 24 microwave channels are RGB values from eight pseudocolor products, not 24 independent physical measurement bands. Validity masks are supplied separately.

### Outputs

The models produce four dense output maps:

1. Current TD center heatmap logits.
2. Sub-cell offsets for current center localization.
3. Normalized 24-hour displacement vectors.
4. Future intensity category/state logits.

Future positions are calculated by adding predicted displacements to current centers.

Prediction visualizations display forecast locations and categories on the **current infrared image**. They are not synthesized future infrared observations.

## Repository Structure

```text
td-forecast-ir-mw/
├── 01_early_pytorch/
│   ├── tdforecast/          # Model, data, loss and evaluation code
│   ├── scripts/             # Dataset preparation utilities
│   ├── tests/               # Automated checks
│   ├── requirements.txt
│   ├── setup.sh
│   ├── prepare.sh
│   ├── train.sh
│   ├── evaluate.sh
│   ├── predict.sh
│   └── README.md
├── 02_dual_pytorch/          # Independent dual-branch implementation
├── README.md
└── README.zh-CN.md
```

Each model directory contains its own package and environment configuration. Run commands from the selected model directory.

Datasets, generated manifests, virtual environments, and training checkpoints are excluded from version control.

## Getting Started

### Requirements

- Python 3.10 or newer
- PyTorch
- NumPy
- Pillow

The setup script installs the dependencies listed in each model's `requirements.txt`.

### Environment and Data Preparation

From the repository root:

```bash
cd 01_early_pytorch
bash setup.sh
bash prepare.sh --data-root "/path/to/course/data"
```

Use the original course dataset directory structure. Dataset preparation generates local training, validation, and test manifests without modifying the source data.

To use the dual-branch model, perform the same setup inside `02_dual_pytorch/`.

### Automated Checks

```bash
bash test.sh
```

An optional short training and prediction check is available:

```bash
bash smoke_test.sh --output runs/smoke_seed1010
```

Smoke runs verify the execution pipeline, not forecasting accuracy.

### Training

```bash
bash train.sh \
  --epochs 50 \
  --batch-size 2 \
  --seed 1010 \
  --output runs/train_seed1010
```

Training automatically selects CUDA, Apple MPS, or CPU according to availability.

Supported random seeds range from 1010 to 1100. Use a new output directory for each experiment.

### Validation

```bash
bash evaluate.sh \
  --checkpoint runs/train_seed1010/best.pt \
  --manifest manifests/val.jsonl \
  --threshold 0.3 \
  --output runs/val_evaluation
```

The threshold above is an initial setting. Select thresholds on the validation set before final test evaluation.

### Prediction

```bash
bash predict.sh \
  --checkpoint runs/train_seed1010/best.pt \
  --manifest manifests/val.jsonl \
  --threshold 0.3 \
  --limit 5 \
  --output runs/val_predictions
```

Prediction outputs include JSON records and annotated PNG images.

## Training Experiments

The Early Fusion implementation additionally supports warm-start training experiments through the `compare-training` command:

- **A — Joint fine-tuning:** update all learnable model parameters.
- **B — Displacement-layer fine-tuning:** freeze other parameters and update the final displacement layer.

Both modes freeze BatchNorm running statistics and initialize a new optimizer.

Available options include:

- `--arms both`: run both modes.
- `--arms joint`: run mode A only.
- `--arms delta`: run mode B only.
- `--delta-scope all`: update the entire displacement head in mode B.

This command is currently available only in `01_early_pytorch/`. See that directory's README for complete examples.

## Evaluation and Saved Outputs

Evaluation includes:

- Current-center precision and recall within a 3° matching tolerance.
- Future-position mean distance error in kilometers.
- Future-category accuracy.
- Persistence baselines for position and category.

Forecast metrics evaluated at ground-truth current centers are reported separately from metrics evaluated on matched detections.

These center-based diagnostics do not replace the course's official AP/AR evaluation protocol.

Standard training saves:

- `last.pt`: final training checkpoint.
- `best.pt`: checkpoint with the lowest total validation loss.
- `history.jsonl`: training and validation history.
- `config.json`: experiment configuration.

Refinement experiments additionally save position-selected and detection-selected checkpoints. A checkpoint selected for one metric is not necessarily optimal for every task.

## Data and Project Status

The course dataset is not distributed with this repository. Users must obtain appropriate access separately.

The current task follows the course annotations for developing TDs. It does not represent exhaustive detection of all tropical cyclones or all lifecycle-stage TDs.

The output category space contains TD, TS, STS, TY, and ET. The current paired training subset provides examples only for TD, TS, and STS. ET denotes an extratropical lifecycle state rather than a tropical cyclone intensity level.

Model evaluation and optimization are ongoing. Small-subset fitting results should not be interpreted as held-out forecasting performance.

Planned experiments include improved output-layer initialization, spatial duplicate suppression, and detection-first staged training.
