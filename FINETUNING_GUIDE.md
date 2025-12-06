# Fine-Tuning on COVID-19 Dataset - Quick Guide

This guide explains how to fine-tune your pre-trained pneumonia detection model on the COVID-19 dataset and generate ROC curves for evaluation.

## Overview

The fine-tuning pipeline consists of three main scripts:

1. **`scripts/prepare_covid19_dataset.py`** - Prepares metadata CSV from COVID-19 dataset
2. **`scripts/finetune_covid19.py`** - Fine-tunes the pre-trained model
3. **`scripts/compare_roc_curves.py`** - Compares ROC curves between original and fine-tuned models

## Prerequisites

1. **Activate your environment**:
   
   **Option A: Direct Python (if PowerShell scripts are blocked)**:
   ```powershell
   # Use the venv Python directly - no activation needed
   .\.venv\Scripts\python.exe scripts/prepare_covid19_dataset.py
   ```
   
   **Option B: Activate venv (if execution policy allows)**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   
   **Option C: Bypass execution policy for this session**:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
   .\.venv\Scripts\Activate.ps1
   ```

2. **Ensure COVID-19 dataset is extracted**:
   - The dataset should be at `data/external/covid19_extracted/COVID-19_Radiography_Dataset/`
   - If not, extract `archive.zip` from Downloads to this location

3. **Have a trained model checkpoint**:
   - Example: `outputs/20251126_122837/best_model.pth`

## Quick Start (All-in-One)

Run the complete pipeline:

**If you can activate the venv:**
```powershell
.\.venv\Scripts\Activate.ps1
python scripts/run_finetuning_pipeline.py --checkpoint outputs/20251126_122837/best_model.pth
```

**If PowerShell scripts are blocked, use Python directly:**
```powershell
.\.venv\Scripts\python.exe scripts/run_finetuning_pipeline.py --checkpoint outputs/20251126_122837/best_model.pth
```

This will:
1. Prepare the dataset metadata
2. Fine-tune the model
3. Generate ROC comparison plots

## Step-by-Step Instructions

### Step 1: Prepare Dataset Metadata

**If venv is activated:**
```powershell
python scripts/prepare_covid19_dataset.py --dataset_root data/external/covid19_extracted
```

**If using Python directly:**
```powershell
.\.venv\Scripts\python.exe scripts/prepare_covid19_dataset.py --dataset_root data/external/covid19_extracted
```

**What it does:**
- Finds all COVID-19 positive images (`COVID/images/*.png`)
- Finds all Normal images (`Normal/images/*.png`)
- Creates 80/20 train/validation split
- Saves metadata to `data/processed/covid19_metadata.csv`

**Output:**
```
Found 3611 COVID-19 positive images
Found 10192 Normal images

Dataset summary:
  Total images: 13803
    COVID-19: 3611
    Normal: 10192
  Train: 11042 (COVID: 2889, Normal: 8153)
  Validation: 2761 (COVID: 722, Normal: 2039)
```

### Step 2: Fine-Tune the Model

**If venv is activated:**
```powershell
python scripts/finetune_covid19.py --checkpoint outputs/20251126_122837/best_model.pth --epochs 10 --lr 1e-5
```

**If using Python directly:**
```powershell
.\.venv\Scripts\python.exe scripts/finetune_covid19.py --checkpoint outputs/20251126_122837/best_model.pth --epochs 10 --lr 1e-5
```

**Options:**
- `--checkpoint`: Path to pre-trained model (required)
- `--epochs`: Number of epochs (default: 10)
- `--lr`: Learning rate (default: 1e-5)
- `--batch_size`: Batch size (default: 32)
- `--freeze_backbone`: Only train classifier, freeze backbone
- `--output_dir`: Output directory (default: `outputs/finetuned_covid19`)

**What it does:**
- Loads your pre-trained model
- Fine-tunes on COVID-19 dataset
- Saves checkpoints and metrics
- Logs to Weights & Biases
- Generates ROC data for best model

**Output:**
```
Loading checkpoint: outputs/20251126_122837/best_model.pth
Loaded pre-trained model: resnet18
Fine-tuning all layers...

Dataset:
  Train: 11042 samples
  Validation: 2761 samples

Starting fine-tuning for 10 epochs...
Epoch 1/10: train_loss=0.2341 val_loss=0.1892 val_auc=0.9234
...
✓ Fine-tuning complete!
  Best validation AUC: 0.9456
  Model saved to: outputs/finetuned_covid19/20250101_120000
```

### Step 3: Compare ROC Curves

**If venv is activated:**
```powershell
python scripts/compare_roc_curves.py --original_checkpoint outputs/20251126_122837/best_model.pth --finetuned_checkpoint outputs/finetuned_covid19/20250101_120000/best_model.pth
```

**If using Python directly:**
```powershell
.\.venv\Scripts\python.exe scripts/compare_roc_curves.py --original_checkpoint outputs/20251126_122837/best_model.pth --finetuned_checkpoint outputs/finetuned_covid19/20250101_120000/best_model.pth
```

**What it does:**
- Evaluates both models on COVID-19 validation set
- Generates ROC curves
- Calculates AUC improvement
- Saves comparison plots

**Output:**
```
Evaluating original model...
  Original model AUC: 0.9123

Evaluating fine-tuned model...
  Fine-tuned model AUC: 0.9456

AUC Improvement: +0.0333 (+3.65%)

✓ Comparison complete!
  Plot saved to: visualizations/roc_comparison_original_vs_finetuned.png
```

## Output Files

After running the pipeline, you'll have:

### Fine-Tuned Model
- `outputs/finetuned_covid19/<timestamp>/best_model.pth` - Best model checkpoint
- `outputs/finetuned_covid19/<timestamp>/metrics.json` - Training history
- `outputs/finetuned_covid19/<timestamp>/roc_data.json` - ROC curve data

### Visualizations
- `visualizations/roc_comparison_original_vs_finetuned.png` - ROC comparison plot
- `visualizations/roc_comparison_summary.json` - Performance summary

### Dataset Metadata
- `data/processed/covid19_metadata.csv` - Dataset metadata with train/val split

## Tips for Best Results

1. **Learning Rate**: Start with 1e-5 (10x lower than initial training)
   - Too high: May forget original task
   - Too low: May not adapt enough

2. **Epochs**: Monitor validation AUC
   - Stop if validation AUC plateaus or decreases
   - Typically 5-15 epochs is sufficient

3. **Freeze Backbone**: Use `--freeze_backbone` if:
   - You want to preserve original features
   - You have limited COVID-19 data
   - You want faster training

4. **Batch Size**: Adjust based on GPU memory
   - Larger batches: More stable gradients
   - Smaller batches: More memory efficient

5. **Monitoring**: Check Weights & Biases dashboard
   - Watch for overfitting (val_loss increasing)
   - Compare train vs val AUC

## Troubleshooting

### "ModuleNotFoundError: No module named 'pandas'"
**Solution**: Activate your conda/venv environment first

### "Dataset root not found"
**Solution**: Ensure `archive.zip` is extracted to `data/external/covid19_extracted/`

### "Checkpoint not found"
**Solution**: Verify the checkpoint path is correct. Use full path if needed.

### "No images found"
**Solution**: Check that the dataset structure is:
```
data/external/covid19_extracted/
  COVID-19_Radiography_Dataset/
    COVID/
      images/
        *.png
    Normal/
      images/
        *.png
```

### CUDA Out of Memory
**Solution**: 
- Reduce `--batch_size` (e.g., 16 or 8)
- Use `--freeze_backbone` to reduce trainable parameters

## Example Workflow

```powershell
# 1. Activate environment (or use .\.venv\Scripts\python.exe directly)
.\.venv\Scripts\Activate.ps1
# OR if blocked: Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process

# 2. Prepare dataset (one-time)
python scripts/prepare_covid19_dataset.py
# OR: .\.venv\Scripts\python.exe scripts/prepare_covid19_dataset.py

# 3. Fine-tune with different settings
python scripts/finetune_covid19.py --checkpoint outputs/20251126_122837/best_model.pth --epochs 10 --lr 1e-5

# 4. Compare results
python scripts/compare_roc_curves.py --original_checkpoint outputs/20251126_122837/best_model.pth --finetuned_checkpoint outputs/finetuned_covid19/20250101_120000/best_model.pth

# 5. View results
# Open visualizations/roc_comparison_original_vs_finetuned.png
```

## Next Steps

After fine-tuning:
- Use the fine-tuned model for inference on new COVID-19 X-rays
- Compare performance on different external datasets
- Experiment with different hyperparameters
- Analyze which features the model learned during fine-tuning

