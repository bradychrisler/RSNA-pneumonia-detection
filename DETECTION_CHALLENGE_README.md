# RSNA Pneumonia Detection Challenge

This directory contains code for the **RSNA Pneumonia Detection Challenge** - an object detection task to identify and localize pneumonia in chest X-rays.

## Quick Start

### 1. Install Dependencies

```powershell
# Activate environment
.\.venv\Scripts\Activate.ps1

# Install pydicom for DICOM file handling
pip install pydicom

# Or install all requirements
pip install -r requirements.txt
```

### 2. Download Competition Data

```powershell
python scripts/download_detection_data.py
```

This will download the competition dataset to `data/detection/raw/`.

### 3. Prepare Data

```powershell
python scripts/prepare_detection_data.py
```

This will:
- Convert DICOM files to PNG format
- Process bounding box annotations
- Create train/validation splits
- Save processed data to `data/detection/processed/`

### 4. Train Model

(Coming soon - detection model training script)

## Project Structure

```
data/
  detection/
    raw/                    # Original competition data
      stage_2_train_images/ # DICOM files
      stage_2_test_images/
      stage_2_train_labels.csv
      stage_2_detailed_class_info.csv
    processed/              # Processed data ready for training
      train_images/         # Converted PNG images
      train_metadata.csv     # Image paths and annotations
      val_metadata.csv
      test_images/
      annotations.json

scripts/
  download_detection_data.py    # Download competition data
  prepare_detection_data.py     # Convert DICOM and process annotations
  train_detection.py            # Train detection model (to be created)

configs/
  detection_baseline.yaml       # Detection model config (to be created)
```

## Key Differences from Texture Analysis

| Aspect | Texture Analysis | Detection Challenge |
|--------|-----------------|---------------------|
| Task | Classification | Object Detection |
| Input | TIFF tiles | DICOM X-rays |
| Output | Probability | Bounding boxes |
| Models | ResNet, EfficientNet | Faster R-CNN, RetinaNet |
| Metric | AUROC | mAP (mean Average Precision) |

## Data Format

### Training Labels
- `patientId`: Unique identifier
- `x, y, width, height`: Bounding box coordinates
- `Target`: 1 for pneumonia, 0 for no finding

### Submission Format
- `patientId`: Patient identifier
- `PredictionString`: `class confidence x y width height` (space-separated, repeated for multiple boxes)

## Next Steps

1. ✅ Install pydicom
2. ✅ Download competition data
3. ✅ Prepare data (convert DICOM to PNG)
4. ⏳ Create detection model training script
5. ⏳ Implement evaluation metrics (mAP)
6. ⏳ Create submission format script

## Resources

- [Competition Page](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge)
- [Dataset Description](https://www.rsna.org/education/ai-resources-and-training/ai-image-challenge/rsna-pneumonia-detection-challenge)
- [Setup Guide](RSNA_DETECTION_SETUP.md)

