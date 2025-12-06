# Model Improvements Guide

This document outlines the improvements made to the baseline model and how to use them.

## What's New

### 1. Better Model Architectures
- **EfficientNet-B0**: Lightweight but powerful, great for medical imaging
- **EfficientNet-B3**: Larger variant with better performance
- **ResNet50**: Deeper network with more capacity

### 2. Enhanced Data Augmentation
- Horizontal flips
- Rotation (±15 degrees)
- Brightness/contrast adjustments
- Gaussian noise
- Gaussian blur
- All using Albumentations library (medical imaging best practices)

### 3. Multi-Fold Training
- Train all 5 folds automatically
- Ensemble predictions across folds for better performance

### 4. Inference Pipeline
- Generate predictions from ensemble models
- Format for Kaggle submission

## Quick Start

### Train a Better Model (Single Fold)

**EfficientNet-B0:**
```powershell
.\.venv\Scripts\python.exe train.py --config configs/efficientnet_b0.yaml
```

**ResNet50:**
```powershell
.\.venv\Scripts\python.exe train.py --config configs/resnet50.yaml
```

### Train All Folds (Recommended)

This trains all 5 folds and creates an ensemble-ready setup:

```powershell
.\.venv\Scripts\python.exe scripts/train_all_folds.py --config configs/efficientnet_b0.yaml
```

### Generate Predictions

After training all folds, generate ensemble predictions:

```powershell
.\.venv\Scripts\python.exe scripts/inference.py --model_dir outputs/YYYYMMDD_HHMMSS --test_csv data/processed/test_metadata.csv
```

### Create Submission

Format predictions for Kaggle:

```powershell
.\.venv\Scripts\python.exe scripts/create_submission.py --predictions predictions.csv --output submission.csv
```

## Expected Improvements

- **Baseline (ResNet18)**: ~94% AUROC
- **EfficientNet-B0**: ~95-96% AUROC (estimated)
- **ResNet50**: ~95-96% AUROC (estimated)
- **Ensemble (5 folds)**: ~96-97% AUROC (estimated)

## Tips for Winning

1. **Train all folds** - Ensembling improves robustness
2. **Try multiple models** - Ensemble different architectures
3. **Tune hyperparameters** - Learning rate, batch size, epochs
4. **Test-time augmentation** - Average predictions with flipped/rotated images
5. **Pseudo-labeling** - Use confident test predictions to augment training

## File Structure

```
configs/
  baseline.yaml          # Original ResNet18 config
  efficientnet_b0.yaml   # EfficientNet-B0 config
  resnet50.yaml          # ResNet50 config

scripts/
  train_all_folds.py     # Train all folds automatically
  inference.py           # Generate ensemble predictions
  create_submission.py   # Format for Kaggle

outputs/
  YYYYMMDD_HHMMSS/       # Training run outputs
    best_model.pth       # Best model checkpoint
    model_epoch_*.pth    # All epoch checkpoints
    metrics.json         # Training metrics
```

## Next Steps

1. Train EfficientNet-B0 on all folds
2. Train ResNet50 on all folds  
3. Ensemble both models together
4. Submit to Kaggle and iterate!








