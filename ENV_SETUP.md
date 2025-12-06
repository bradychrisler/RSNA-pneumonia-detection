# RSNA Pneumonia Texture Analysis – GPU Environment Setup

This document captures the exact steps required to reproduce a GPU-ready PyTorch environment on Windows for the Kaggle RSNA Pneumonia Texture Analysis competition.

---

## 1. Hardware & Driver Verification

1. Open PowerShell and run:
   ```powershell
   nvidia-smi
   ```
2. Expected result on this workstation:
   - GPU: **GeForce GTX 1070** (8 GB)
   - Driver: **580.88**
   - CUDA reported by driver: **13.0**

The 580.88 driver is new enough for PyTorch CUDA wheels (which currently target CUDA 12.x). No action is required unless the command fails or the driver is outdated.

---

## 2. CUDA Toolkit & cuDNN

PyTorch wheels ship with the CUDA runtime, so installing the full CUDA Toolkit is optional. Use the toolkit only if you need nvcc for custom CUDA kernels.

1. **Driver update (if necessary)**  
   - Download the latest Game Ready or Studio Driver from <https://www.nvidia.com/Download/index.aspx>.
   - Choose “Clean Installation” to reset old profiles.

2. **Optional CUDA Toolkit 12.4** (matches current PyTorch wheels)  
   - Installer: <https://developer.nvidia.com/cuda-downloads>.  
   - Components: `CUDA`, `cuDNN`, `Nsight Compute`.  
   - Add `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin` to the `PATH`.

3. Reboot and re-run `nvidia-smi` to confirm the driver + CUDA runtime report correctly.

---

## 3. Python Environment

Goal: Isolate a Python 3.10+ environment dedicated to this project.

### Option A – Conda (recommended for Windows GPU work)
```powershell
winget install -e --id Anaconda.Miniconda3  # or download from docs.conda.io
conda create -y -n rsna-texture python=3.10
conda activate rsna-texture
```

### Option B – `venv`
```powershell
py -3.10 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
```

After activation, upgrade tooling:
```powershell
python -m pip install --upgrade pip setuptools wheel
```

---

## 4. Core Dependencies

1. **PyTorch w/ CUDA 12.4**
   ```powershell
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
   ```

2. **Supporting libraries**
   ```powershell
   pip install -r requirements.txt
   ```

3. Optional performance/monitoring extras:
   ```powershell
   pip install pytorch-lightning wandb tensorboard
   ```

---

## 5. Kaggle CLI & Data Layout

1. **Authenticate Kaggle**
   - Visit <https://www.kaggle.com/settings/account> and create a new API token.
   - Place the downloaded `kaggle.json` at `%USERPROFILE%\.kaggle\kaggle.json`.
   - Secure permissions:
     ```powershell
     icacls $env:USERPROFILE\\.kaggle\\kaggle.json /inheritance:r /grant:r "$($env:USERNAME):(R)"
     ```

2. **Directory structure**
   ```
   data/
     raw/        # zipped/original downloads
     processed/  # converted tensors, numpy dumps, parquet, etc.
   scripts/
     check_cuda.py
   ```

3. **Download competition data**
   ```powershell
   kaggle competitions download -c pneumonia-texture-analysis -p data/raw
   cd data/raw
   tar -xf pneumonia-texture-analysis.zip  # or use PowerShell Expand-Archive
   ```

4. Keep `.tif` files and CSVs in `data/raw`; store derived numpy/torch artifacts in `data/processed`.

---

## 6. GPU Smoke Test

Use the provided script to confirm CUDA works end-to-end inside the environment:
```powershell
python scripts/check_cuda.py
```
The script prints the CUDA availability flag, GPU name, memory statistics, and performs a quick tensor matmul timing test. If it falls back to CPU, revisit sections 2–4.

---

## 7. Workflow Quickstart

1. **Activate environment**
   ```powershell
   conda activate rsna-texture  # or .\.venv\Scripts\Activate.ps1
   ```
2. **Download/prepare data** – use the Kaggle CLI commands above, then keep `train.tif`, `test.tif`, and metadata CSVs under `data/raw`.
3. **Launch experiments**
   ```powershell
   python scripts/check_cuda.py          # sanity check
   jupyter lab notebooks/eda.ipynb      # optional exploratory work
   python train.py --config configs/baseline.yaml  # once model scripts are added
   ```

Document every additional dependency or script under version control to keep the environment reproducible.








