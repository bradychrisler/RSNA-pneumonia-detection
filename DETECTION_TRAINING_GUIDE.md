# RSNA Pneumonia Detection - Training Guide

This guide walks you through training an object detection model for the RSNA Pneumonia Detection Challenge.

## Prerequisites

1. ✅ Environment set up with PyTorch and CUDA
2. ✅ pydicom installed
3. ✅ Competition data downloaded

## Step-by-Step Training

### 1. Download Competition Data

If you haven't already:

```powershell
python scripts/download_detection_data.py
```

This downloads the data to `data/detection/raw/`.

### 2. Extract the Data

```powershell
cd data/detection/raw
Expand-Archive rsna-pneumonia-detection-challenge.zip -DestinationPath . -Force
```

### 3. Prepare Data for Training

Convert DICOM files to PNG and process annotations:

```powershell
python scripts/prepare_detection_data.py
```

This will:
- Convert DICOM files to PNG format
- Process bounding box annotations
- Create train/validation splits (80/20)
- Save processed data to `data/detection/processed/`

**Options:**
- `--max_images N`: Process only first N images (for testing)
- `--train_split 0.8`: Change train/val split ratio

### 4. Train the Model

Train Faster R-CNN model:

```powershell
python scripts/train_detection.py --config configs/detection_baseline.yaml
```

**What happens:**
- Loads Faster R-CNN with ResNet50-FPN backbone (pre-trained on COCO)
- Fine-tunes on pneumonia detection task
- Saves checkpoints to `outputs/detection/YYYYMMDD_HHMMSS/`
- Logs metrics to Weights & Biases

### 5. Monitor Training

Training progress is logged to:
- **Console**: Real-time loss updates
- **Weights & Biases**: Full metrics and visualizations
- **Checkpoints**: Saved after each epoch

Best model is saved as `best_model.pth` based on validation loss.

## Configuration

Edit `configs/detection_baseline.yaml` to adjust:

- **Model**: Change `model.name` to `"retinanet_resnet50_fpn"` for RetinaNet
- **Image size**: Adjust `data.image_size` (512 is default)
- **Batch size**: Adjust `data.batch_size` (4 is default, reduce if OOM)
- **Learning rate**: Adjust `training.lr` (0.0001 is default)
- **Epochs**: Adjust `training.epochs` (10 is default)

## Model Architecture

### Faster R-CNN (Default)
- **Backbone**: ResNet50 with Feature Pyramid Network (FPN)
- **Pre-trained**: COCO dataset
- **Output**: Bounding boxes + class predictions
- **Good for**: Balanced accuracy and speed

### RetinaNet (Alternative)
- **Backbone**: ResNet50 with FPN
- **Loss**: Focal Loss (handles class imbalance well)
- **Good for**: Dense object detection, class imbalance

## Expected Training Time

- **Per epoch**: ~30-60 minutes (depending on GPU and batch size)
- **Full training (10 epochs)**: ~5-10 hours

## Troubleshooting

### Out of Memory (OOM) Errors
- Reduce `batch_size` in config (try 2 or 1)
- Reduce `image_size` (try 384 or 256)
- Use gradient accumulation (not yet implemented)

### Slow Training
- Increase `num_workers` in config (but not more than CPU cores)
- Use mixed precision training (not yet implemented)
- Reduce `image_size`

### No Improvement
- Lower learning rate (try 0.00001)
- Train for more epochs
- Check data quality and annotations

## Next Steps

After training:
1. Evaluate model with mAP metric
2. Generate predictions on test set
3. Format predictions for Kaggle submission
4. Iterate and improve!

## File Structure

```
data/detection/
  raw/                          # Original competition data
    stage_2_train_images/       # DICOM files
    stage_2_train_labels.csv    # Bounding box annotations
  processed/                    # Processed data
    train_images/               # Converted PNG images
    train_metadata.csv          # Training metadata
    val_metadata.csv            # Validation metadata

outputs/detection/
  YYYYMMDD_HHMMSS/              # Training run
    best_model.pth              # Best model checkpoint
    checkpoint_epoch_*.pth      # Per-epoch checkpoints
    history.json                 # Training history
```

## Tips for Better Performance

1. **Data Augmentation**: Already included (horizontal flips, rotations, brightness)
2. **Class Balancing**: Consider weighted sampling for images with/without pneumonia
3. **Multi-scale Training**: Train with different image sizes
4. **Ensemble**: Train multiple models and ensemble predictions
5. **Test-time Augmentation**: Average predictions from multiple augmented versions

