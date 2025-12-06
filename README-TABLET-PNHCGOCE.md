## Pneumonia Opacity Detection – Project Skeleton

- **Goal**: fine-tune a modern medical-imaging model (e.g. `DenseNet121`, `EfficientNet-V2`, `ViT`) to detect pneumonia-related opacities on chest X-rays.
- **Current data drop**: `Pneumonia data/pneumonia-texture-analysis-publicleaderboard-2025-11-24T15_49_25.csv` (RSNA 2018 leaderboard metadata only). No image files are present yet.

### Data Checklist
- Confirm the actual training set (e.g. RSNA Pneumonia Detection Challenge DICOMs) exists or download via the Kaggle CLI: `kaggle competitions download -c rsna-pneumonia-detection-challenge`.
- Organize raw assets as:
  ```
  data/
    raw/
      rsna_png/ or rsna_dicoms/
      annotations/
    interim/
    processed/
  notebooks/
    01_explore_data.ipynb
    02_prepare_dataset.ipynb
  src/
    data/
    models/
    training/
  ```
- Maintain a `metadata.csv` that maps each study/image to labels (`Opacity`, bounding boxes if available, patient IDs for grouped splits).

### Baseline Pipeline Plan
- **Environment**: Python 3.10+, PyTorch ≥ 2.3, `torchvision`, `monai`, `pydicom`, `pandas`, `albumentations`, `scikit-learn`, `wandb`.
- **Pre-processing**:
  - Convert DICOM to 16-bit PNG; preserve pixel spacing, normalize per-image (z-score or min-max), optional CLAHE to enhance contrast.
  - Resize to 512×512 (or 1024×1024 if GPU budget allows); maintain aspect ratio with padding.
  - Split train/val/test at the patient level; optionally reserve 10% for external validation if you can source NIH/CheXpert images.
  - Use metadata-driven sampling to balance positive/negative opacities; consider pseudo-labels for low-confidence boxes.
- **Augmentation**: random horizontal flips, small rotations (±7°), translation, scale jitter, mild Gaussian noise, intensity/CLAHE jitters, optional MixUp/CutMix to regularize.
- **Modeling**:
  - Start with `torchvision.models.densenet121(pretrained=True)`; swap classifier for single-logit head (`BCEWithLogitsLoss` + class weights or focal loss).
  - Experiment with detection (Faster R-CNN + FPN) if bounding boxes are available; otherwise treat as multi-label classification (opacity vs normal).
- **Training Loop**:
  - Use `AdamW`, cosine schedule, grad accumulation if needed; mixed precision (`torch.cuda.amp`) for speed.
  - Track metrics: ROC-AUC, PR-AUC, sensitivity @ fixed FPR, calibration curves, confusion matrix.
  - Log runs with Weights & Biases or TensorBoard; snapshot best checkpoints by validation AUC.
- **Explainability & QA**:
  - Generate Grad-CAM/Score-CAM overlays on validation cases to verify focus on opacities.
  - Summarize error analysis (false positives near ribs/devices, missed subtle opacities) to guide augmentation or labeling fixes.

### Immediate Next Steps
- [ ] Obtain the actual chest X-ray image/annotation set and place under `data/raw/`.
- [ ] Create `notebooks/01_explore_data.ipynb` to profile class balance, DICOM headers, and pixel statistics.
- [ ] Implement `src/data/datamodule.py` (PyTorch Lightning or custom) to handle patient-level splits, transforms, and dataloaders.
- [ ] Stand up a training script (`src/train.py`) with configurable hyperparameters (YAML/argparse) and logging hooks.
- [ ] Define evaluation notebook to compute ROC/PR curves and visualize attention maps before iterating on model variants.

Once the raw images are available, start with the exploration notebook, lock in preprocessing decisions, and then fine-tune the baseline model. Iterate quickly, log every experiment, and add unit tests for data loaders/transforms before scaling up.***

