# Baseline Modeling Plan

## Goal
Create a first-cut end-to-end pipeline that trains a GPU-accelerated classifier to predict the `opacity` label for each tile in `train_all.csv`.

## Key Components
1. **Data handling**
   - Convert multi-slice TIFFs to per-tile PNGs (`scripts/prepare_data.py`). Ensures every tile has a file path + metadata row.
   - Build a `TorchDataset` that:
     - Loads image paths from `data/processed/train_metadata.csv`.
     - Applies on-the-fly transforms (resize to 224², normalization, optional augmentations).
     - Returns image tensor + float label (binary opacity).
   - Create stratified train/validation splits (e.g., 80/20) using `sklearn.model_selection.StratifiedGroupKFold` to keep patient slices grouped.

2. **Model architecture**
   - Start with torchvision `resnet18` (pretrained on ImageNet). Replace final layer with single-logit head.
   - Use mixed precision (`torch.cuda.amp`) and AdamW optimizer, BCEWithLogits loss.
   - Track AUROC and accuracy on validation set via `torchmetrics` or custom functions.

3. **Training script**
   - Config-driven (YAML) to control data paths, batch size, lr, augmentations, epochs, etc.
   - CLI entry: `python train.py --config configs/baseline.yaml`.
   - Save best model checkpoint + validation metrics under `outputs/<timestamp>/`.

4. **Evaluation & logging**
   - After each epoch, compute validation loss + AUROC.
   - Optionally integrate TensorBoard or WandB for deeper monitoring.
   - Provide inference helper to generate submission-ready CSV once model is tuned.

## Immediate Next Actions
1. Implement dataset + dataloader utilities wrapping `train_metadata.csv` and `test_metadata.csv`.
2. Add `configs/baseline.yaml` capturing paths, transforms, model + optimizer hyperparameters.
3. Write `train.py` to parse config, build model, run training/validation loop, and save checkpoints + metrics.
4. Add README section describing how to run training and where outputs appear.








