# RSNA Pneumonia Detection Challenge - Setup Guide

This guide helps you set up the environment for the **RSNA Pneumonia Detection Challenge** (object detection task) using your existing environment.

## Competition Overview

- **Task**: Object Detection - Find and localize pneumonia in chest X-rays
- **Format**: DICOM files with bounding box annotations
- **Evaluation**: Mean Average Precision (mAP)
- **Dataset**: ~30,000 frontal-view chest radiographs from 26,684 patients

## Key Differences from Texture Analysis

1. **Task Type**: Object detection (bounding boxes) vs Classification
2. **File Format**: DICOM files vs TIFF/PNG
3. **Output**: Bounding box coordinates vs single probability
4. **Models**: Faster R-CNN, RetinaNet, YOLO vs ResNet/EfficientNet

## Environment Setup

### 1. Install Additional Dependencies

Your existing environment has most dependencies. Add these for object detection:

```powershell
# Activate your environment first
.\.venv\Scripts\Activate.ps1

# Install DICOM reader
pip install pydicom

# Optional: For better DICOM handling
pip install dicomsdl  # Alternative DICOM reader (faster)

# Verify torchvision has detection models (should already be installed)
python -c "from torchvision.models.detection import fasterrcnn_resnet50_fpn; print('Detection models available')"
```

### 2. Directory Structure

```
data/
  detection/              # New directory for detection challenge
    raw/                  # Original DICOM files and CSVs
      stage_2_train_images/
      stage_2_test_images/
      stage_2_train_labels.csv
      stage_2_detailed_class_info.csv
    processed/            # Converted images and processed annotations
      train_images/       # Converted PNG/JPG images
      train_annotations/  # Processed bounding box annotations
      test_images/
```

### 3. Download Competition Data

```powershell
# Download from Kaggle
kaggle competitions download -c rsna-pneumonia-detection-challenge -p data/detection/raw

# Extract the files
cd data/detection/raw
Expand-Archive rsna-pneumonia-detection-challenge.zip -DestinationPath . -Force
```

### 4. Data Format

**Training Labels CSV** (`stage_2_train_labels.csv`):
- `patientId`: Unique patient identifier
- `x`: Bounding box x coordinate
- `y`: Bounding box y coordinate  
- `width`: Bounding box width
- `height`: Bounding box height
- `Target`: 1 for pneumonia, 0 for no finding

**Class Info CSV** (`stage_2_detailed_class_info.csv`):
- `patientId`: Unique patient identifier
- `class`: "Normal", "No Lung Opacity / Not Normal", or "Lung Opacity"

**Submission Format**:
- `patientId`: Patient identifier
- `PredictionString`: Space-separated values: `class confidence x y width height` (repeated for multiple boxes)

## Quick Start

1. **Install dependencies**:
   ```powershell
   pip install pydicom
   ```

2. **Download data**:
   ```powershell
   kaggle competitions download -c rsna-pneumonia-detection-challenge -p data/detection/raw
   ```

3. **Prepare data** (after creating the script):
   ```powershell
   python scripts/prepare_detection_data.py
   ```

4. **Train model** (after creating the script):
   ```powershell
   python scripts/train_detection.py --config configs/detection_baseline.yaml
   ```

## Model Options

### Faster R-CNN (Recommended for starting)
- Pre-trained on COCO
- Good balance of speed and accuracy
- Built into torchvision

### RetinaNet
- Single-stage detector
- Good for dense objects
- Focal loss handles class imbalance

### YOLO
- Very fast inference
- Good for real-time applications
- May need custom implementation

## Next Steps

1. ✅ Install pydicom
2. ✅ Download competition data
3. ⏳ Create data preparation script
4. ⏳ Create detection model training script
5. ⏳ Implement evaluation metrics (mAP)
6. ⏳ Create submission format script

